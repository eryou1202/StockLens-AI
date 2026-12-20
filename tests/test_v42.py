"""Deterministic, isolated account and quote fixtures. No external requests."""
import json
from datetime import datetime, timedelta
from decimal import Decimal
import pytest
from src.v3.operations import api, account as a, premium as p, watch as w, engine as e
from src.v3.operations.audit import current,series


@pytest.fixture(autouse=True)
def local(tmp_path,monkeypatch):
    monkeypatch.setenv('STOCKLENS_ACCOUNT_DIR',str(tmp_path/'books'))
    monkeypatch.setenv('STOCKLENS_QUOTES_DIR',str(tmp_path/'cache'))
    now=datetime(2026,12,18,10,15,20,tzinfo=p.TZ)
    monkeypatch.setattr(p,'clock',lambda:now)
    monkeypatch.setattr(p,'fetch',lambda:pytest.fail('unexpected refresh'))
    return now


def tick(symbol,px,unit,ts=None):
    return dict(f12=symbol[:6],f13=int(symbol.endswith('SH')),f2=px,f441=unit,
                f124=int((ts or p.clock()).timestamp()),f6=21000000,f18=px)


def inject(monkeypatch,*rows):
    raw=json.dumps(dict(rc=0,data=dict(diff=rows))).encode()
    monkeypatch.setattr(p,'fetch',lambda:raw)
    return p.refresh()


def edit(b,op,**args):
    return a.transact(True,dict(op=op,rev=b['rev'],**args))


def test_preview_does_not_book_and_execution_uses_cash():
    b=edit(a.empty(),'demo')
    preview=api.preview_switch('RP',True)
    assert b==a.transact(True) and preview['quarter']=='2026-12-31'
    assert preview['signal']=='2026-09-30' and not a.plan(b)['orders']
    assert {o['lag'] for o in preview['orders']}=={1,2}
    assert all(o['shares']%100==0 and o['fee']>=500 and o['slippage']>=0 for o in preview['orders'])
    c=edit(b,'switch',strategy='RP',mode='now',token=preview['token'])
    assert c['strategy']=='RP' and c['positions']==b['positions'] and c['cash']==b['cash']
    assert c['pending'] and not a.transact()['events']
    with pytest.raises(ValueError,match='卖出步骤'):
        edit(c,'complete',symbol=next(o['symbol'] for o in c['pending'] if o['side']=='buy'))
    assert preview['remaining']>=0
    a.reconcile(c)


def test_booking_deferred_and_rebuilt(monkeypatch):
    b=edit(a.empty(),'demo')
    c=edit(b,'switch',strategy='B0',mode='defer')
    assert c['scheduled']['quarter']=='2026-12-31' and c['strategy']==e.SMART
    assert not a.due(c) and a.transact(True)==c
    monkeypatch.setattr(a,'due',lambda book:bool(book.get('scheduled')))
    updated=a.transact(True)
    assert updated['strategy']=='B0' and not updated['scheduled']
    assert updated['pending'] and updated['rev']==c['rev']+1
    assert a.transact(True)==updated
    assert updated['cash']==c['cash'] and updated['events']==c['events']


def test_real_published_quarter_gate():
    assert not a.due({'scheduled':dict(after='2026-09-30')})
    assert a.due({'scheduled':dict(after='2026-09-29')})


@pytest.mark.parametrize('dd,one,five,gap,expected',[
    (.0799,0,0,0,'green'),(.08,0,0,0,'yellow'),(.12,0,0,0,'red'),
    (0,-.05,0,0,'red'),(0,0,-.07,0,'yellow'),(0,0,0,-.08,'yellow')])
def test_boundaries(dd,one,five,gap,expected):
    assert w.detect(dd,{'ETF':(one,five)},{'股票':gap})['level']==expected


def test_flow_excluded():
    rows=[dict(nav=[20000000],flow=0),dict(nav=[17600000],flow=-2400000)]
    assert w.drawdown(rows)==0
    rows[1]['flow']=0
    assert w.drawdown(rows)==Decimal('.12')


def test_red_real_replay_no_future():
    m=current()
    key='B1_Smart_Strict_Baseline.json.gz'
    rows=series(m['run'],key,m['files'][key])
    for day in ('2026-12-17','2020-03-23'):
        i=m['days'].index(day)
        red=w.historical(e.SMART,rows,i)
        assert red==w.historical(e.SMART,rows[:i+1],i) and red['level']=='red'
    assert red['drawdown']==pytest.approx(.10955078)
    assert any('单日' in x for x in red['reasons'])


@pytest.mark.parametrize('px,expected',[(1.009,'green'),(1.01,'yellow'),(1.02,'yellow'),(1.021,'red'),(0,'unknown')])
def test_decimal_guard(px,expected):
    assert p.classify(px,1)[0]==expected


def test_fuses_switch_deposit_regular_and_cached_completion(monkeypatch):
    b=edit(a.empty(),'snapshot',rows=[],cash=200000)
    q=inject(monkeypatch,tick('510300.SH',4.2,4),tick('510310.SH',4.01,4),
             tick('515080.SH',2.001,2),tick('510880.SH',1.03,1))
    assert p.guard('510300.SH',q)['alternative']['symbol']=='510310.SH'
    assert not p.guard('510880.SH',q)['alternative']
    demo=a.empty()
    a.apply(demo,dict(op='demo'),True)
    deposit=p.protect(a.plan(demo,2000000)['orders'],q)
    for plan in [api.account(True,mirrors=False)['plan'],dict(orders=deposit),
                 api.preview_switch('RP',True)]:
        buy=next(x for x in plan['orders'] if x['symbol']=='510300.SH')
        assert buy['guard']['blocked']
    assert api.account(True,mirrors=False)['warning']['level']=='red'
    with pytest.raises(ValueError,match='熔断'):
        edit(b,'complete',symbol='510300.SH',date='2026-12-21',shares=100,price=4.2,fee=5)
    assert a.transact(True)==b


def test_quote_expiry_cache_fail_closed(local,monkeypatch):
    q=inject(monkeypatch,tick('513500.SH',2.1,2),tick('513650.SH',2,2,local-timedelta(seconds=40)),
             tick('510880.SH',1,None),tick('510300.SH',1,1,local+timedelta(seconds=1)))
    assert p.refresh()['limited']
    assert p.guard('513500.SH',q)['alternative'] is None
    assert q['rows']['510880.SH']['state']=='unknown' and not q['rows']['510300.SH']['live']
    monkeypatch.setattr(p,'clock',lambda:local+timedelta(seconds=91))
    assert p.view()['priced']==0
    monkeypatch.setattr(p,'fetch',lambda:(_ for _ in ()).throw(p.requests.Timeout()))
    assert p.refresh()['priced']==0
    p.location().write_text('broken')
    assert p.view()['active']==0


def test_market_closed(monkeypatch,local):
    monkeypatch.setattr(p,'clock',lambda:local.replace(hour=16))
    q=inject(monkeypatch,tick('510300.SH',4.2,4))
    assert not q['priced'] and q['rows']['510300.SH']['iopv'] is None
    assert q['rows']['510300.SH']['price']==4.2
    assert set(e.NAMES)<=set(p.INDEX)
