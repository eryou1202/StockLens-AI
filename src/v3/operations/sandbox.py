"""Replay an isolated journal of close-time choices. No references to personal ledgers."""
from contextlib import closing
from decimal import Decimal as D
import json
import os
from pathlib import Path
import sqlite3

from ..api.release import DATA
from .broker import scaled
from .engine import (SMART, PLANS, SCENARIOS, NAMES, FundBook, opening, schedule,
                     target, tape, decision, gross, mills, slipped, charges, lag)
from .watch import detect, changes, deviation


STARTS = dict(A='2020-02-20', B='2022-01-04', C='2024-09-20', D='2026-10-15')


def reset(x):
    t=tape()
    key=x.get('scene','A')
    start=x.get('start') if key=='custom' else STARTS.get(key)
    end=x.get('end') if key=='custom' else t.days[-1]
    if start not in t.market or end not in t.market or start>=end:
        raise ValueError('起止日须为两个有先后顺序的交易日')
    return dict(scene=key,start=start,end=end,date=start,events=[],release=t.rid)


class PracticeBook(FundBook):
    """Check each manual ticket separately with the same settlement/fee ledger."""
    def trade(self,s,delta,bar):
        edit=self.overrides.get(s)
        if not edit or not bar or not bar['tradable'] or not bar['open']:
            return super().trade(s,delta,bar)
        price,fee=edit
        if not mills(bar['low'])<=price<=mills(bar['high']):
            self.blocked['核对价超出当日区间']+=1
            return 0
        # Test actual opening limit before applying a manual price.
        if not bar['reference'] or (delta>0 and mills(bar['open'])>=mills(D(str(bar['reference']))*(1+D(str(bar['limit_pct']))))) or (
                delta<0 and mills(bar['open'])<=mills(D(str(bar['reference']))*(1-D(str(bar['limit_pct']))))):
            return super().trade(s,delta,bar)
        self.checkpoint(bar)
        self.ppm,self.minimum,self.slip=0,fee,0
        got=super().trade(s,delta,dict(bar,open=price/1000))
        if got:
            row=self.trades[-1]
            row.update(open_mills=mills(bar['open']),manual=True,
                       slippage=abs(row['gross']-gross(mills(bar['open']),abs(got))))
        self.checkpoint(bar)
        self.ppm,self.minimum,self.slip=300,500,10
        return got

    def checkpoint(self,bar):
        self.close(self.session_bars)
        self.history.pop()
        self.start=(self.cash,self.units.copy(),sum(self.due.values()),len(self.trades),len(self.actions))
        self.paid=0


def instructions(k,book,bars,w,review,initial,addition,shift):
    _,orders=decision(k,book.nav,book.units,bars,w,review,initial or shift,addition)
    out=[]
    for s,q in sorted(orders.items(),key=lambda item:(item[1]>0,item[0])):
        px=slipped(mills(bars[s]['close']),q)
        amt=gross(px,abs(q))
        out.append(dict(symbol=s,name=NAMES[s],units=q,price=px,fee=charges(amt)['commission'],
                        amount=amt,lag=(1 if q<0 else 2) if shift else lag(k,q)))
    return out


def simulate(state,step='read'):
    t=tape()
    me,base=PracticeBook(200000,t.meta),FundBook(200000,t.meta)
    books=(me,base)
    own,auto={},{}
    me.overrides={}
    k=SMART
    first=t.days.index(state['start'])
    cursor=t.days.index(state['date'])
    last=t.days.index(state['end'])
    stop=min(last,cursor+{'day':1,'week':5,'alert':len(t.days),'red':len(t.days),'review':len(t.days)}.get(step,0))
    # Independent reference high-water mark, only up to the practice cursor.
    archive=t.paths[SMART]
    prior_high=max([20000000,*archive[:first]])
    by_day={}
    for event in state['events']:
        by_day.setdefault(event['date'],[]).append(event)
    levels=[D(1),D(1)]
    peaks=levels.copy()
    worst=[D(0),D(0)]
    curve,blocked=[],[]
    for i in range(first,stop+1):
        d=t.days[i]
        bars=t.market[d]
        before=[b.nav for b in books]
        cash_before=me.cash
        count=len(me.trades)
        me.session_bars=bars
        paid=sum(v for day,v in me.due.items() if day<=d)
        for miss in opening(me,i,d,bars,own,SCENARIOS[0]):
            blocked.append(dict(miss,date=d))
        opening(base,i,d,bars,auto,SCENARIOS[0])
        if not own:
            me.overrides={}
        shift=False
        flow=0
        committed=False
        for e in by_day.get(d,[]):
            if e['op']=='strategy':
                k=e['strategy']
                shift=True
            elif e['op']=='deposit':
                flow+=e['amount']
            else:
                committed=True
                for j in e['jobs']:
                    own.setdefault(i+j['lag'],{})[j['symbol']]=j['units']
                me.overrides=e['edits']
        for j,b in enumerate(books):
            levels[j]*=D(b.nav)/before[j]
            peaks[j]=max(peaks[j],levels[j])
            worst[j]=max(worst[j],1-levels[j]/peaks[j])
            b.nav+=flow
            b.cash+=flow
        expected=cash_before+paid+flow+sum((1 if a['units']<0 else -1)*a['gross']-a['commission']
                                            for a in me.trades[count:])
        if expected!=me.cash or me.cash+me.history[-1]['market']+sum(me.due.values())!=me.nav:
            raise ArithmeticError('演练账未勾稽')
        if i==first or d in t.weights[SMART] or flow:
            _,a=decision(SMART,base.nav,base.units,bars,target(SMART,d)[1],True,i==first,flow if i!=first else 0)
            schedule(auto,SMART,i,a)
        signal,w=target(k,d)
        review=d==signal
        holdings=[dict(symbol=s,name=NAMES[s],units=q,price=me.marks[s],value=gross(me.marks[s],q),
                       frozen=not bars.get(s,{}).get('close')) for s,q in me.units.items()]
        gaps=deviation({h['symbol']:h['value'] for h in holdings},me.nav,w,me.cash) if holdings else {}
        warning=detect(1-levels[0]/peaks[0],changes(t,i,me.units),gaps)
        prior_high=max(prior_high,archive[i])
        reference_dd=D(prior_high-archive[i])/prior_high
        reference_red=reference_dd>=D('.12')
        curve.append(dict(history_red=reference_red,day=d,mine=float(levels[0]-1),smart=float(levels[1]-1),light=warning['level'],
                          strategy=k,flow=flow,trades=len(me.trades)-count))
        if i>cursor and ((step=='alert' and (warning['level']!='green' or reference_red))
                         or (step=='red' and (warning['level']=='red' or reference_red)) or (step=='review' and review)):
            break
    jobs=[] if committed or own else instructions(k,me,bars,w,review,not me.units,
                flow if me.units and not shift else 0,shift)
    def metrics(j,b):
        return dict(net=float(levels[j]-1),mdd=float(worst[j]),fees=sum(x['commission'] for x in b.trades),
                    count=len(b.trades),cash=b.cash,nav=b.nav,receivable=sum(b.due.values()),
                    error=max(r['ledger_error_fen'] for r in b.history))
    return dict(scene=state['scene'],start=state['start'],date=d,finished=i==last,
                strategy=k,signal=signal,review=review,warning=warning,curve=curve,holdings=holdings,
                historical_drawdown=float(reference_dd),historical_red=reference_red,
                orders=jobs,can_fill=bool(jobs) and i+max(j['lag'] for j in jobs)<=last,
                mine=metrics(0,me),smart=metrics(1,base),trades=me.trades,blocked=blocked)


def update(state,x):
    op=x['op']
    if op in ('day','week','alert','review','red'):
        result=simulate(state,op)
    else:
        e=dict(date=state['date'],op=op)
        if op=='strategy' and x.get('strategy') in PLANS:
            e['strategy']=x['strategy']
        elif op=='deposit' and 0<scaled(x['amount'])<=10000000000:
            e['amount']=scaled(x['amount'])
        elif op=='fill':
            plan=simulate(state)
            if not plan['can_fill']:
                raise ValueError('没有可完整推进的指令')
            edits={}
            jobs=plan['orders']
            for s,row in x.get('edits',{}).items():
                px,fee=scaled(row['price'],1000),scaled(row['fee'])
                if not px or s not in {j['symbol'] for j in jobs} or fee>1000000:
                    raise ValueError('请核对价格与佣金')
                edits[s]=(px,fee)
            e.update(jobs=jobs,edits=edits)
            state['date']=tape().days[tape().days.index(e['date'])+max(j['lag'] for j in jobs)]
        else:
            raise ValueError('演练操作或金额无效')
        state['events'].append(e)
        result=simulate(state)
    state['date']=result['date']
    return result


def session(x=None):
    folder=Path(os.getenv('STOCKLENS_SANDBOX_DIR',DATA.parent/'v4_operations'))
    folder.mkdir(exist_ok=True,parents=True)
    with closing(sqlite3.connect(folder/'sandbox.sqlite',timeout=8)) as db,db:
        db.execute('CREATE TABLE IF NOT EXISTS training(id INTEGER PRIMARY KEY, rev INTEGER, state TEXT)')
        db.execute('BEGIN IMMEDIATE')
        rev,raw=db.execute('SELECT rev,state FROM training WHERE id=1').fetchone() or (0,None)
        if x and x.get('rev')!=rev:
            raise ValueError('演练进度已变化，请刷新')
        state=json.loads(raw) if raw else reset({})
        if x and x['op']=='reset':
            state=reset(state if x.get('restart') else x)
        if state['release']!=tape().rid:
            raise ValueError('行情版本变化，请重置剧本')
        result=update(state,x) if x and x['op']!='reset' else simulate(state)
        if x or not raw:
            rev+=1
            db.execute('REPLACE INTO training VALUES(1,?,?)',(rev,json.dumps(state)))
        return dict(result,rev=rev)
