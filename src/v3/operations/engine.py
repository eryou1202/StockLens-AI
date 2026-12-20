"""One closing decision for both the manual desk and daily replay. Money in fen."""
from collections import Counter
from decimal import Decimal
from functools import lru_cache
from types import SimpleNamespace

from ..api import release
from ..api.etf_board import snapshot, spectrum
from ..etf.data import load, NAMES
from ..etf.ledger import FundBook, up, gross, mills, afford, charges
from ..etf.benchmarks import intents

SMART = 'B1_Smart'
PLANS = (SMART, 'B0', 'RP', 'Mix50')
GEAR = 'Regime_3Gear'
SCENARIOS = ('Strict_Baseline','Delay_1D','Friction_Blockage','Complexity_Penalty')
BAND = 1_700_000
LEGACY = ('B0','B1')


@lru_cache(maxsize=1)
def tape():
    r = release.current()
    market, meta = load()
    reg, _, _, previous, diagnostics, *_ = snapshot()
    _, _, recent, _, new, _ = spectrum(r['release_id'])
    for name in ('etf_bars.parquet','etf_meta.json'):
        release.verify(release.DATA/'etf_base'/name, reg['pins']['data/v3_research/etf_base/'+name])
    days = list(market)
    if days != previous['dates'] or days != recent['dates'] or days[-1] != r['as_of']:
        raise ValueError('发布日历不一致')
    weights, paths = {}, {}
    for k in (*PLANS, GEAR, 'B1'):
        key = 'global_base_'+k
        diag, path = (new,recent) if k in (GEAR,'Mix50') else (diagnostics,previous)
        # Only use the frozen close-time target, never archived trades or future weights.
        weights[k] = {e['day']: e['weights'] for e in diag['checks'][key]['log']}
        paths[k] = path['paths'][key]['nav_fen']
    return SimpleNamespace(days=days, meta=meta, market=market, weights=weights, paths=paths,
                           rid=r['release_id'])


def target(k, day):
    timeline = tape().weights[k]
    d = max(d for d in timeline if d <= day)
    return d,timeline[d]


def decision(k, nav, units, bars, w, review, initial=False, deposit=0):
    ctx = SimpleNamespace(nav=nav,units=units,blocked=Counter())
    delta = intents(ctx,bars,w)
    band = 0 if k in LEGACY else BAND
    changes, orders = [], {}
    for s in sorted(set(units)|set(w)):
        b = bars.get(s)
        px = mills(b['close']) if b and b.get('close') else None
        q = delta.get(s,0)
        val = gross(px,abs(q)) if px else 0
        eligible = initial or val >= band or (k in (GEAR,'Mix50') and s not in w and q<0)
        if not px or not b['tradable']:
            why = '缺价或暂停交易'
        elif not q:
            why = '不足一手偏差'
        elif deposit:
            why = '仅补低配' if q>0 else '新增资金不卖出'
        elif not (review or initial):
            why = '未到复核日'
        elif not eligible:
            why = '未达到调仓门槛'
        else:
            orders[s] = q
            why = '初始建仓' if initial else '定期复核触发'
        changes.append(dict(symbol=s,name=NAMES[s],weight=w.get(s,0),held=units.get(s,0),
            amount=val,delta=q,price=px,reason=why,remaining=max(0,band-val),
            progress=min(100,val*100//band) if band else (100 if q else 0)))
    if deposit:
        for a in sorted(changes,key=lambda a:-a['amount']):
            if a['delta']<=0:
                continue
            px = slipped(a['price'],1)
            n = min(a['delta'], afford(px,deposit))
            if not n:
                a['reason']='新增资金不足一手'
                continue
            orders[a['symbol']] = n
            cost = gross(px,n)
            deposit -= cost + charges(cost)['commission']
    return changes,orders


def slipped(px, q):
    return (px*(10010 if q>0 else 9990)+5000)//10000


def lag(k, q):
    return 1 if q<0 or k in LEGACY else 2


def schedule(pending,k,i,orders,delay=0):
    for s,q in orders.items():
        pending.setdefault(i+lag(k,q)+delay,{})[s]=q


def blocked(bar):
    return (not bar or not bar['tradable'] or not bar['open'] or not bar['reference'] or
            Decimal(str(bar['open']))>Decimal(str(bar['reference']))*Decimal('1.015'))


def opening(book,i,d,bars,pending,case):
    book.begin(d,bars)
    for batch in pending.values():
        for s,q in batch.items():
            evt=book.meta[s]['events'].get(d,{})
            if evt.get('type')=='split':
                batch[s]=up(abs(q),evt['ratio'])*(1 if q>0 else -1)
    failed=[]
    for s,q in sorted(pending.pop(i,{}).items(),key=lambda pair:(pair[1]>0,pair[0])):
        bar=bars.get(s)
        if case==SCENARIOS[2] and q>0 and blocked(bar):
            reason='缺价或暂停' if not bar or not bar['tradable'] or not bar['open'] or not bar['reference'] else '高开超过 1.5%'
            got=0
        else:
            previous=book.blocked.copy()
            got=book.trade(s,q,bar)
            reason=next(iter(book.blocked-previous),'现金或整手限制')
        if got!=q:
            failed.append(dict(symbol=s,requested=q,filled=got,reason=reason))
    book.close(bars)
    return failed


def replay(k,case):
    t=tape()
    book=FundBook(200000,t.meta)
    pending, rows, recent = {}, [], []
    follow=None
    delay=int(case==SCENARIOS[1])
    for i,d in enumerate(t.days):
        bars=t.market[d]
        start=book.cash
        n=len(book.trades)
        a=len(book.actions)
        failed=opening(book,i,d,bars,pending,case)
        fills=book.trades[n:]
        penalty=0
        recent=[j for j in recent if i-j<20]
        for fill in fills:
            extra=500+100*len(recent) if case==SCENARIOS[3] else 0
            recent.append(i)
            fill['penalty']=extra
            penalty+=extra
        book.cash-=penalty
        book.nav-=penalty
        cash=start+book.paid+sum((1 if f['units']<0 else -1)*f['gross']-f['commission']-f['penalty'] for f in fills)
        rec=book.history[-1]
        if book.cash<0 or cash!=book.cash or cash+rec['market']+rec['receivable']!=book.nav:
            raise ArithmeticError((k,case,d,'现金或净值勾稽失败'))
        if case==SCENARIOS[0] and book.nav!=t.paths[k][i]:
            raise ArithmeticError((k,d,book.nav,t.paths[k][i]))
        signal,w=target(k,d)
        review=d==signal
        changes,orders=decision(k,book.nav,book.units,bars,w,review,i==0)
        reason='非复核日，沿用目标' if not review else ('达到执行条件' if orders else '未达到调仓条件')
        if review:
            schedule(pending,k,i,orders,delay)
            if k in LEGACY and any(q<0 for q in orders.values()):
                follow=(i+1+delay,{s:w[s] for s,q in orders.items() if q>0})
        elif follow and follow[0]==i:
            sub=follow[1]
            orders={s:q for s,q in intents(book,bars,sub).items() if q>0 and s in sub}
            schedule(pending,k,i,orders,delay)
            reason='旧基准复核卖款后补单'
            follow=None
        rows.append(dict(**{**rec,'cash':cash,'nav':book.nav},signal=signal,reason=reason,
            orders=orders,changes=changes,fills=fills,failed=failed,actions=book.actions[a:],
            marks={s:book.marks[s] for s in book.units},penalty=penalty,
            missing=[s for s in book.units if not bars.get(s,{}).get('close')]))
    return rows
