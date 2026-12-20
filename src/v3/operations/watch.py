"""Close-time risk overlay. Never changes a replay ledger or triggers a trade."""
from decimal import Decimal as D
from collections import defaultdict
from .engine import tape, target, gross, SMART, GEAR, SCENARIOS
from .audit import current
from ..etf.sources import SYMBOLS

LABELS={'broad':'境内宽基','dividend':'红利','gold':'黄金','overseas':'跨境','bond_cash':'债现'}


def detect(dd, moves, gaps, orders=()):
    red, yellow=[],[]
    if dd is not None:
        if D(str(dd))>=D('.12'):
            red.append(f'组合距高点回撤 {dd:.2%}，达到 12%')
        elif D(str(dd))>=D('.08'):
            yellow.append(f'组合距高点回撤 {dd:.2%}，达到 8%')
    for s,(one,five) in moves.items():
        if one is not None and D(str(one))<=D('-.05'):
            red.append(f'{s} 单日下跌 {-one:.2%}')
        if five is not None and D(str(five))<=D('-.07'):
            yellow.append(f'{s} 近 5 日下跌 {-five:.2%}')
    for bucket,gap in gaps.items():
        if abs(D(str(gap)))>=D('.08'):
            yellow.append(f'{bucket}偏离目标 {100*gap:+.2f} 个百分点'+
                          ('（含可用现金）' if bucket=='债现' else ''))
    for o in orders:
        q=o.get('guard')
        if q and q['state'] in ('red','yellow'):
            (red if q['blocked'] else yellow).append(f"{o['symbol']} 溢价 {q['premium']:.3%}")
    return dict(level='red' if red else 'yellow' if yellow else 'green',reasons=red+yellow,
                drawdown=float(dd) if dd is not None else None)


def changes(t, i, symbols, quotes=None):
    out={}
    for s in symbols:
        def change(n):
            if i<n:
                return None
            a,b=[t.market[t.days[j]].get(s,{}).get('total_return_index') for j in (i-n,i)]
            return D(str(b))/D(str(a))-1 if a and b else None
        one=change(1)
        live=quotes and quotes['rows'][s]
        if live and live['live'] and live['reference']:
            one=D(str(live['price']))/D(str(live['reference']))-1
        out[s]=(one,change(5))
    return out


def deviation(values, nav, weights, cash=0):
    gaps=defaultdict(D)
    if nav>0:
        reserve=max(D(0),1-sum(D(str(w)) for w in weights.values()))
        gaps['债现']=D(cash)/nav-reserve
        for s in sorted(set(values)|set(weights)):
            gaps[LABELS[SYMBOLS[s]]]+=D(values.get(s,0))/nav-D(str(weights.get(s,0)))
    return gaps


def historical(k, rows, i):
    r=rows[i]
    high=max(20000000,max(rows[j]['nav'] for j in range(i+1)))
    dd=D(high-r['nav'])/high
    holdings=r['holdings']
    values={s:gross(r['marks'][s],n) for s,n in holdings.items()}
    gaps=deviation(values,r['nav'],target(k,r['date'])[1],r['cash'])
    result=detect(dd,changes(tape(),i,holdings),gaps)
    continuing=[]
    if i:
        prev=rows[i-1]
        old=deviation({s:gross(prev['marks'][s],n) for s,n in prev['holdings'].items()},
                      prev['nav'],target(k,prev['date'])[1],prev['cash'])
        for bucket,gap in gaps.items():
            if abs(gap)>=D('.08') and abs(old[bucket])>=D('.08') and gap*old[bucket]>0:
                continuing.append(bucket)
    return dict(**result,source='历史账户 · 自建仓以来',notice=('、'.join(continuing)+'偏离延续自上一交易日。' if continuing else '')+
                '历史未提供逐日 IOPV，未纳入溢价。'+
                ('持仓有缺价，回撤沿用冻结估值。' if r['missing'] else ''))


def drawdown(rows):
    high=unit=D(1)
    previous=None
    for row in rows:
        nav=row['nav'][0]
        if previous:
            unit*=D(nav-row['flow'])/previous
            high=max(unit,high)
        previous=nav
    return (high-unit)/high if len(rows)>1 else None


def today(b,plan,mirrors,quotes):
    t=tape()
    k=b['strategy']
    marks={h['symbol']:h['market'] for h in plan['holds'] if h['etf']}
    dd=drawdown(mirrors['series']) if not mirrors['warning'] else None
    notes=[]
    if dd is None:
        notes.append('建账历史不足或核价不完整，暂不判断个人回撤。')
    if mirrors.get('corrections'):
        notes.append('人工余额核对会影响历史回撤。')
    gaps={}
    if marks and all(x is not None for x in marks.values()):
        gaps=deviation(marks,plan['etf_nav'],target(k,plan['as_of'])[1],b['cash'])
    moves=changes(t,len(t.days)-1,marks,quotes)
    if any(x is None for pair in moves.values() for x in pair):
        notes.append('部分涨跌幅不可核。')
    result=detect(dd,moves,gaps,plan['orders'])
    if any(o.get('guard') and o['guard']['state']=='unknown' for o in plan['orders']):
        notes.append('部分买单无法核价，成交前须人工核对。')
    if not marks:
        notes.append('当前没有 ETF 持仓。')
    metrics=current()['results']
    def walk(name):
        return metrics[name][SCENARIOS[0]]['walk']['net']
    return dict(**result,gaps={k:float(v) for k,v in gaps.items()},source='个人账户 · 剔除出入金',notice=''.join(notes),
                historical_mdd=metrics[k][SCENARIOS[0]]['all']['mdd'],
                timing_gap=walk(GEAR)-walk(SMART))
