"""Cash-flow matched comparisons. Only executed trades and confirmed balances are real."""
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from .engine import FundBook, SMART, SCENARIOS, tape, opening, target, schedule, decision
from .account import price, gross
from .audit import current


def rounded(n):
    return int(Decimal(str(n)).quantize(1,ROUND_HALF_UP))


def risk(nav,holds,k):
    r=current()['results'][k][SCENARIOS[0]]
    episodes=[]
    for year,label in [('2018','2018 熊市'),('2020','2020 疫情急跌 · 1–4 月'),
                       ('2022','2022 股债双杀'),('2026','2026 回调 · 截至 12-17')]:
        x=r['pandemic'] if year=='2020' else r['years'][year]
        episodes.append(dict(label=label,mdd=x['mdd'],loss=None if nav is None else -rounded(nav*x['mdd'])))
    shocks=[]
    for label,rate in [('A 股下跌 20%',dict(cn=20)),('美股下跌 25%',dict(us=25)),
                       ('黄金下跌 15%',dict(gold=15)),('股票跌 20% · 国债跌 5%',dict(cn=20,us=20,hk=20,bond=5))]:
        total=0
        for h in holds:
            s=h['symbol']
            bucket=('us' if s in ('513100.SH','513500.SH') else 'hk' if s in ('159920.SZ','513180.SH')
                    else 'gold' if s=='518880.SH' else 'cash' if s=='511880.SH'
                    else 'bond' if s.startswith('511') else 'cn')
            total+=rate.get(bucket,0)*(h['market'] or 0)
        shocks.append(dict(label=label,loss=None if nav is None else -rounded(total/100)))
    shocks.append(dict(label='跨境溢价归零 · 缺 IOPV',loss=None))
    return dict(episodes=episodes,shocks=shocks)


def compare(account):
    t=tape()
    events=defaultdict(list)
    for e in account['events']:
        events[e['day']].append(e)
    if not events:
        return dict(series=[],warning='请先建立期初余额')
    start=min(events)
    factors=[1.,1.,1.]
    rows=[]
    positions={}
    fee=slip=drag=flows=unknown=missing=0
    cash=0
    books=[]
    for i in range(t.days.index(start),len(t.days)):
        d=t.days[i]
        flow=0
        for e in events[d]:
            cash=e['cash']
            if e['kind'] in ('opening','correction'):
                positions={h['symbol']:h['shares'] for h in e['holdings']}
            elif e['kind']=='flow':
                flow+=e['amount']
            elif e['kind']=='trade':
                if e['after']:
                    positions[e['symbol']]=e['after']
                else:
                    positions.pop(e['symbol'],None)
                fee+=sum(e[x] for x in ('fee','transfer','tax','other'))
                slip+=e['slippage'] or 0
                unknown+=int(e['slippage'] is None)
                missing+=int(not e['fee_known'])
        actual=cash
        for s,n in positions.items():
            px=price(s,d)
            if not px:
                return dict(series=rows,warning=f'{d} {s} 缺少核价，比较暂停，不以零代替')
            actual+=gross(px,n)
        if not rows:
            if actual<=0:
                continue
            for _ in range(2):
                book=FundBook(1,t.meta)
                book.nav=book.cash=actual
                books.append((book,{}))
            opening_value=actual
            flow=0
        bars=t.market[d]
        for j,(book,pending) in enumerate(books):
            opening(book,i,d,bars,pending,SCENARIOS[0])
            if book.cash+flow<0:
                return dict(series=rows,warning=f'{d} 影子现金不足以匹配转出，已停止比较')
            book.cash+=flow
            book.nav+=flow
            if not rows or (not j and d in t.weights[SMART]):
                _,orders=decision(SMART,book.nav,book.units,bars,target(SMART,d)[1],True,not rows)
                schedule(pending,SMART,i,orders)
        nav=[actual,*[b.nav for b,_ in books]]
        if rows:
            prev=rows[-1]
            if min(prev['nav'])<=0:
                return dict(series=rows,warning='存在非正净值，比较暂停')
            gains=[(n-flow)/p for n,p in zip(nav,prev['nav'])]
            factors=[a*x for a,x in zip(factors,gains)]
            invested=prev['nav'][1]-prev['smart_cash']
            if invested>0:
                excess=max(0,prev['cash']-prev['nav'][0]*prev['smart_cash']/prev['nav'][1])
                drag+=rounded(excess*(nav[1]-flow-prev['nav'][1])/invested)
        flows+=flow
        rows.append(dict(day=d,nav=nav,cash=cash,smart_cash=books[0][0].cash,flow=flow,returns=[v-1 for v in factors]))
    if not rows:
        return dict(series=[],warning='期初净值为零')
    difference=nav[0]-nav[1]
    # Signed bridge, exposure/selection residual is deliberately not a causal estimate.
    return dict(series=rows,warning='快照之后的流水未计入比较' if max(events)>t.days[-1] else '',
                start=opening_value,flows=flows,change=actual-opening_value-flows,
                fee=fee,slip=slip,unknown=unknown,missing=missing,drag=drag,difference=difference,
                residual=difference+fee+slip+drag,
                corrections=sum(e['kind']=='correction' for e in account['events']))
