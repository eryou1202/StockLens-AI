"""Manual confirmations only. Revisions are durable, serialized and backed up."""
from datetime import date, timedelta
from functools import lru_cache
import json
import os
import sqlite3
from pathlib import Path
from contextlib import closing
from hashlib import sha256
from math import isfinite

from .engine import (SMART, PLANS, NAMES, target, decision, lag, slipped, tape, charges,
                     afford, gross, mills, LEGACY)
from .broker import record, scaled, stocks, day, parse
from ..etf.sources import SYMBOLS
from ..api.release import DATA
from ..api.market import display_names
from . import premium


@lru_cache(maxsize=1)
def names():
    return {**display_names(),**NAMES}


def price(s,d):
    t=tape()
    if s in t.meta:
        value=t.market[d].get(s,{}).get('close')
    else:
        mapping,quotes=stocks()
        value=quotes[t.days.index(d),mapping[s]]
    return mills(value) if value and isfinite(value) and value>0 else None


def empty():
    return dict(rev=0,strategy=SMART,positions={},cash=0,events=[],imports=[],pending=None,pending_day=None)


def validate_date(d,book):
    if d not in tape().market and not (tape().days[-1]<d<=date.today().isoformat() and date.fromisoformat(d).weekday()<5):
        raise ValueError('请使用有行情的交易日或快照后已实际成交的工作日')
    if book['events'] and d<book['events'][-1]['day']:
        raise ValueError('请按日期顺序追加，早期交割单需从期初账户开始')


def mark(positions,d):
    rows=[]
    for s,h in positions.items():
        px=price(s,d)
        v=gross(px,h['shares']) if px else None
        rows.append(dict(**h,name=names().get(s,s),mark=px,market=v,
                         pnl=v-gross(h['price'],h['shares']) if px else None,etf=s in NAMES))
    return rows


def save_event(b,d,kind,**kw):
    validate_date(d,b)
    b['events'].append(dict(day=d,kind=kind,cash=b['cash'],**kw))


def set_positions(b,d,cash,rows):
    if len({a['symbol'] for a in rows})!=len(rows):
        raise ValueError('重复持仓')
    initial=not b['events']
    if initial and d not in tape().market:
        raise ValueError('请用已发布交易日的期初余额建账')
    if any(s['symbol'] in NAMES and tape().meta[s['symbol']]['list_date']>d for s in rows):
        raise ValueError('期初证券尚未上市')
    b.update(positions={a['symbol']:a for a in rows},cash=cash,pending=None)
    save_event(b,d,'opening' if initial else 'correction',holdings=rows)


def fill(b,a):
    s,d=a['symbol'],a['day']
    validate_date(d,b)
    if not b['events']:
        raise ValueError('先录入期初可用现金与持仓')
    if s in NAMES and d<tape().meta[s]['list_date']:
        raise ValueError('成交日早于上市日')
    if a['ticket'] and any(e.get('ticket')==a['ticket'] and e['day']==d for e in b['events']):
        raise ValueError('该成交编号已入账')
    old=b['positions'].get(s,dict(shares=0,price=0))
    n=a['shares']
    buy=a['side']=='buy'
    fee=sum(a[x] for x in ('fee','tax','transfer','other'))
    if buy:
        cost=a['amount']+fee
        if cost>b['cash']:
            raise ValueError('可用现金不足，禁止借用尚未成交的卖款')
        qty=old['shares']+n
        avg=(old['price']*old['shares']+cost*10+qty//2)//qty
        b['cash']-=cost
    else:
        locked=sum(e['shares'] for e in b['events'] if e['day']==d and e.get('symbol')==s and e.get('side')=='buy')
        if n>old['shares']-locked:
            raise ValueError('可卖份额不足，按 T+1 校验')
        qty=old['shares']-n
        avg=old['price']
        b['cash']+=a['amount']-fee
        if b['cash']<0:
            raise ValueError('费用超过余额')
    if qty:
        b['positions'][s]=dict(symbol=s,shares=qty,price=avg)
    else:
        b['positions'].pop(s,None)
    bar=tape().market.get(d,{}).get(s)
    op=mills(bar['open']) if bar and bar['open'] else None
    if not op and d in tape().market and s not in NAMES:
        from ..api import release
        op=release.panel(tape().rid)[1]['op'][tape().days.index(d),stocks()[0][s]]
        op=mills(op) if isfinite(op) and op>0 else None
    slip=(a['amount']-gross(op,n))*(1 if buy else -1) if op else None
    save_event(b,d,'trade',slippage=slip,after=qty,**{k:v for k,v in a.items() if k!='day'})


def pool_buys(orders,changes,bars):
    """Only pool small buys, never enlarge the original fee-inclusive budget."""
    def cost(s,q):
        amount=gross(slipped(mills(bars[s]['close']),1),q)
        return amount+charges(amount)['commission']
    small={s:q for s,q in orders.items() if q>0 and gross(slipped(mills(bars[s]['close']),1),q)<150000}
    if not small:
        return orders
    result={s:q for s,q in orders.items() if s not in small}
    left=sum(cost(s,q) for s,q in small.items())
    # Bound target overshoot to one small ticket. Unallocatable cash stays put.
    for row in sorted(changes,key=lambda r:(-r['amount'],r['symbol'])):
        s=row['symbol']
        if orders.get(s,0)<=0:
            continue
        prior=result.get(s,0)
        px=slipped(row['price'],1)
        budget=min(left+cost(s,prior),cost(s,row['delta'])+150000)
        n=afford(px,budget)
        if n<=prior or (gross(px,n)<150000 and any(q>0 for q in result.values())):
            continue
        result[s]=n
        left-=cost(s,n)-cost(s,prior)
    return result


def plan(b,deposit=0,*,transition=False,quotes=None,concentrate=True):
    t=tape()
    d=t.days[-1]
    k=b['strategy']
    signal,w=target(k,d)
    holds=mark(b['positions'],d)
    etfs={r['symbol']:r['shares'] for r in holds if r['etf']}
    missing=any(r['market'] is None for r in holds)
    sleeve=b['cash']+sum(r['market'] or 0 for r in holds if r['etf'])
    nav=None if missing else b['cash']+sum(r['market'] for r in holds)
    bars=t.market[d]
    source='发布收盘价'
    # Manual transition is a new mandate. Never pool old sleeves or sell personal stocks.
    if transition and quotes:
        required=set(w)|set(etfs)
        if required and all(quotes['rows'][s]['live'] and quotes['rows'][s]['observed'][:10]>=d for s in required):
            bars={s:dict(close=quotes['rows'][s]['price'],tradable=True) for s in required}
            source='同期盘中参考价'
            sleeve=b['cash']+sum(gross(mills(bars[s]['close']),n) for s,n in etfs.items())
    changes,orders=decision(k,sleeve+deposit,etfs,bars,w,d==signal or transition,not etfs or transition,deposit)
    invalid=False
    if any(r['market'] is None and r['etf'] for r in holds) or (b['events'] and b['events'][-1]['day']>d):
        orders={}
        invalid=True
        why='持仓缺价或流水晚于行情，暂停生成新指令'
    elif transition:
        why='主动换挡按新目标重新建仓，豁免常规小额门槛。仅变更 ETF 仓位。'
    elif deposit:
        why='只使用本次新增资金，按整手欠配额优先补仓。独立入金模式豁免小额调仓门槛。'
    elif not sleeve:
        why='尚无可分配的 ETF 资金，请先核对账户。'
    elif not etfs:
        why='首次建仓，免小额门槛。仅使用可用现金，个股单独核对。'
    elif signal!=d:
        why='尚未到定期复核日，偏差仅用于观察。'
    else:
        why='仅在复核日按整手偏差调仓。'
    pooled=pool_buys(orders,changes,bars)
    def cost_summary(batch):
        amounts=[gross(slipped(mills(bars[s]['close']),1),q) for s,q in batch.items() if q>0]
        return dict(count=len(amounts),fee=sum(charges(v)['commission'] for v in amounts),
                    small=sum(v<150000 for v in amounts))
    comparison=dict(original=cost_summary(orders),pooled=cost_summary(pooled),enabled=concentrate)
    if concentrate:
        orders=pooled
    instructions=[]
    available=b['cash']+deposit
    projected=available
    for s,q in sorted(orders.items(),key=lambda x:(x[1]>0,x[0])):
        px=mills(bars[s]['close'])
        execution=slipped(px,q)
        if transition:
            if q>0:
                q=min(q,afford(execution,projected))
            else:
                q=-((-q)//100*100)
            if not q:
                continue
        amt=gross(execution,abs(q))
        commission=charges(amt)['commission']
        projected+=(amt if q<0 else -amt)-commission
        now=min(q,afford(execution,available)) if q>0 else -q
        if q>0 and now:
            cost=gross(execution,now)
            available-=cost+charges(cost)['commission']
        instructions.append(dict(symbol=s,name=NAMES[s],side='buy' if q>0 else 'sell',shares=abs(q),
            lag=(1 if q<0 else 2) if transition else lag(k,q),price=px,low=slipped(px,-1),high=slipped(px,1),amount=amt,fee=commission,
            slippage=abs(amt-gross(px,abs(q))),affordable=now,
            signal=quotes['rows'][s]['observed'][:10] if source=='同期盘中参考价' else d))
    cal=date.fromisoformat(d)
    end_month=((cal.month-1)//3+1)*3
    quarter=date(cal.year+(end_month==12),end_month%12+1,1)-timedelta(days=1)
    while quarter.weekday()>4:
        quarter-=timedelta(days=1)
    if d>=quarter.isoformat() or (d in t.weights[SMART] and cal.month in (3,6,9,12)):
        next_month=cal.month%12+1
        quarter=date(cal.year+(cal.month==12)+(next_month==10),(next_month+2)%12+1,1)-timedelta(days=1)
    buckets=[]
    for code,name in [('broad','境内宽基'),('dividend','红利'),('overseas','跨境'),('gold','黄金'),('bond_cash','债现')]:
        group=[c for c in changes if SYMBOLS[c['symbol']]==code]
        if group:
            # The band is per individual net order. Never pool sub-threshold orders.
            largest=max(group,key=lambda c:c['amount'])
            buckets.append(dict(name=name,symbol=largest['symbol'],amount=largest['amount'],
                                remaining=largest['remaining'],progress=largest['progress']))
    while quarter.weekday()>4:
        quarter-=timedelta(days=1)
    return dict(holds=holds,nav=nav,etf_nav=sleeve,changes=changes,buckets=buckets,signal=signal,as_of=d,
        source=source,invalid=invalid,comparison=comparison,
        days_to_review=max(0,(quarter-premium.clock().date()).days),
        maximum=max((a['amount'] for a in changes),default=0),calendar_days=(quarter-cal).days,
        quarter=quarter.isoformat(),reason=why,orders=instructions,band=k not in LEGACY,deposit=deposit)


def transition_preview(b,k,quotes,concentrate=True):
    if k not in PLANS or b['strategy']==k:
        raise ValueError('请选择另一档策略')
    a=plan(dict(b,strategy=k),transition=True,quotes=quotes,concentrate=concentrate)
    jobs=premium.protect(a['orders'],quotes)
    result=dict(strategy=k,previous=b['strategy'],orders=jobs,source=a['source'],signal=a['signal'],
                fee=sum(x['fee'] for x in jobs),slippage=sum(x['slippage'] for x in jobs),
                quarter=a['quarter'],reason=a['reason'],invalid=a['invalid'],rev=b['rev'],
                cash=b['cash'],remaining=b['cash']+sum((x['amount'] if x['side']=='sell' else -x['amount'])-x['fee'] for x in jobs))
    result['comparison']=a['comparison']
    result['token']=sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()
    return result


def activate(b,k,quotes,concentrate=True):
    a=plan(dict(b,strategy=k),transition=True,quotes=quotes,concentrate=concentrate)
    if a['invalid']:
        raise ValueError(a['reason'])
    b.update(strategy=k,scheduled=None,pending=a['orders'] or None,pending_day=a['as_of'])


def due(b):
    request=b.get('scheduled')
    if not request:
        return False
    # Only a published quarter-end can activate a booking, never the system clock.
    return any(request['after']<d<=tape().days[-1] for d in tape().weights[SMART])


def apply(b,x,demo):
    concentrate=x.get('concentrate') is not False
    op=x['op']
    last=tape().days[-1]
    d=day(x.get('date') or last)
    if op=='demo':
        if not demo:
            raise ValueError('模拟账户和真实账户隔离')
        rev=b['rev']
        b.clear()
        b.update(empty(),rev=rev)
        b['cash']=20000000
        rows=[]
        for order in plan(b)['orders']:
            qty=order['affordable']
            if not qty:
                continue
            amt=gross(order['high'],qty)
            b['cash']-=amt+charges(amt)['commission']
            rows.append(dict(symbol=order['symbol'],shares=qty,price=order['high']))
        set_positions(b,last,b['cash'],rows)
    elif op=='strategy':
        if x['strategy'] not in PLANS:
            raise ValueError('档位不存在')
        if b['positions'] and b['strategy']!=x['strategy']:
            raise ValueError('已有持仓，请先预演换挡')
        if b['pending']:
            raise ValueError('请先核对已有计划')
        b.update(strategy=x['strategy'],pending=None,scheduled=None)
    elif op=='switch':
        quotes=premium.view()
        k=x['strategy']
        preview=transition_preview(b,k,quotes,concentrate)
        if x['mode']=='defer':
            b['scheduled']=dict(strategy=k,after=last,quarter=preview['quarter'])
        elif x['mode']=='now' and x.get('token')==preview['token']:
            activate(b,k,quotes,concentrate)
        else:
            raise ValueError('报价或计划已变化，请重新预演并确认')
    elif op=='unschedule':
        b['scheduled']=None
    elif op=='snapshot':
        set_positions(b,d,scaled(x['cash']),[record(r) for r in x['rows']])
    elif op=='import':
        preview=parse(x['name'],x['content'])
        digest=sha256(json.dumps(preview['rows'],sort_keys=True).encode()).hexdigest()
        if digest in b['imports']:
            raise ValueError('同一批数据已入账')
        if preview['kind']=='trade':
            for a in preview['rows']:
                fill(b,a)
            b['pending']=None
        else:
            set_positions(b,d,scaled(x['cash']),preview['rows'])
        b['imports'].append(digest)
    elif op=='deposit':
        value=scaled(x['amount'],signed=True)
        if not value or b['cash']+value<0 or (value>0 and d==last and b['pending']):
            raise ValueError('请核对资金变动或先结束待核对的计划')
        orders=plan(b,value,concentrate=concentrate)['orders'] if value>0 and d==last else []
        b['cash']+=value
        if not b['events']:
            set_positions(b,d,b['cash'],[])
        else:
            save_event(b,d,'flow',amount=value)
        b['pending']=orders or None
        b['pending_day']=last
    elif op=='trade':
        fill(b,record(x,True))
        b['pending']=None
    elif op=='complete':
        jobs=b['pending'] if b['pending'] is not None and b.get('pending_day')==last else plan(b,concentrate=concentrate)['orders']
        a=next((j for j in jobs if j['symbol']==x['symbol']),None)
        if not a or (a['side']=='buy' and any(j['side']=='sell' for j in jobs)):
            raise ValueError('请先核对卖出步骤或刷新计划')
        if a['side']=='buy' and premium.guard(a['symbol'],premium.view())['blocked']:
            raise ValueError('溢价超过 2%，直接买入已熔断。已发生的真实成交请另用交割单核对。')
        earliest=date.fromisoformat(a['signal'])
        for _ in range(a['lag']):
            earliest+=timedelta(days=1)
            while earliest.weekday()>=5:
                earliest+=timedelta(days=1)
        trade=record(dict(symbol=a['symbol'],shares=x['shares'],price=x['price'],day=d,fee=x['fee'],side=a['side']),True)
        if d<earliest.isoformat() or (a['side']=='buy' and trade['amount']+trade['fee']>opening_cash(b,d)):
            raise ValueError('未满足交易日间隔或开盘可用现金不足。请核对交割单')
        if trade['shares']>a['shares'] or (trade['shares']%100 and trade['side']=='buy') or not trade['fee_known']:
            raise ValueError('请核实实际成交份额、整手与费用')
        fill(b,trade)
        b['events'][-1].update(signal=a['signal'],lag=a['lag'])
        b['pending']=[j for j in jobs if j!=a]
        b['pending_day']=last
    elif op=='cancel':
        b['pending']=[]
        b['pending_day']=last
    else:
        raise ValueError('未知记账动作')


def opening_cash(b,d):
    proceeds=sum(e['amount']-sum(e[key] for key in ('fee','tax','transfer','other'))
                 for e in b['events'] if e.get('side')=='sell' and e['day']==d)
    return max(0,b['cash']-proceeds)


def reconcile(b):
    cash=0
    units={}
    for e in b['events']:
        if e['kind'] in ('opening','correction'):
            cash=e['cash']
            units={h['symbol']:h['shares'] for h in e['holdings']}
        elif e['kind']=='flow':
            cash+=e['amount']
        else:
            s=e['symbol']
            sign=1 if e['side']=='buy' else -1
            cash-=sign*e['amount']+e['fee']+e['tax']+e['transfer']+e['other']
            units[s]=units.get(s,0)+sign*e['shares']
            if not units[s]:
                del units[s]
        if cash!=e['cash'] or cash<0:
            raise ValueError('流水未勾稽')
    if cash!=b['cash'] or units!={k:h['shares'] for k,h in b['positions'].items()}:
        raise ValueError('期末余额或持仓不符')


def transact(demo=False,x=None):
    root=Path(os.getenv('STOCKLENS_ACCOUNT_DIR',str(DATA.parent/'v4_operations'/'private')))
    root.mkdir(parents=True,exist_ok=True)
    path=root/('demo.sqlite' if demo else 'personal.sqlite')
    with closing(sqlite3.connect(path,timeout=6)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS revisions (rev INTEGER PRIMARY KEY, payload TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP)')
        db.execute('BEGIN IMMEDIATE')
        row=db.execute('SELECT payload FROM revisions ORDER BY rev DESC LIMIT 1').fetchone()
        book=json.loads(row[0]) if row else empty()
        reconcile(book)
        if book.get('pending_day')!=tape().days[-1]:
            book['pending']=None
        matured=due(book)
        if matured and not plan(book)['invalid']:
            activate(book,book['scheduled']['strategy'],None)
        else:
            matured=False
        if x:
            if matured:
                raise ValueError('已到换挡复核日，请先刷新账户')
            if x.get('rev')!=book['rev']:
                raise ValueError('账本已更新，请刷新后重试')
            apply(book,x,demo)
        if x or matured:
            reconcile(book)
            if row:
                with closing(sqlite3.connect(path.with_suffix('.backup.sqlite'))) as backup,backup:
                    backup.execute('CREATE TABLE IF NOT EXISTS last_good (id INTEGER PRIMARY KEY,payload TEXT)')
                    backup.execute('REPLACE INTO last_good VALUES(1,?)',row)
            book['rev']+=1
            db.execute('INSERT INTO revisions(rev,payload) VALUES(?,?)',(book['rev'],json.dumps(book,ensure_ascii=False)))
        return book
