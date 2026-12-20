import base64
import io
from datetime import date
from concurrent.futures import ThreadPoolExecutor

import pytest
import asyncio
from fastapi import HTTPException
from src.v3.api.export import get
from src.v3.operations.api import allocation,update
from openpyxl import Workbook
from src.v2.api.app import app
from src.v3.operations import account as a, engine as e, audit
from src.v3.operations.broker import parse
from src.v3.operations.mirrors import compare,risk


@pytest.fixture(autouse=True)
def isolated(tmp_path,monkeypatch):
    monkeypatch.setenv('STOCKLENS_ACCOUNT_DIR',str(tmp_path))


def change(b,op,**x):
    return a.transact(False,dict(op=op,rev=b['rev'],**x))


def csv(text):
    return dict(name='test.csv',content=base64.b64encode(text.encode('gb18030')).decode())


def test_persistence_backup_and_demo(tmp_path):
    b=change(a.transact(),'snapshot',cash=200000,rows=[])
    assert a.transact()==b
    a.transact(True,dict(op='demo',rev=0))
    assert a.transact()==b and a.transact(True)['positions']
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(change,b,'strategy',strategy='RP') for _ in range(2)]
    assert sum(j.exception() is None for j in jobs)==1
    assert (tmp_path/'personal.backup.sqlite').exists()
    with pytest.raises(ValueError):
        change(a.transact(),'demo')


def test_preview_xlsx_and_csv():
    w=Workbook()
    w.active.append(['证券代码','股份余额','成本价'])
    w.active.append([1,200,13.75])
    out=io.BytesIO()
    w.save(out)
    assert parse('a.xlsx',base64.b64encode(out.getvalue()))['rows'][0]['symbol']=='000001.SZ'
    assert parse(**csv('证券代码,股份余额,成本价\n510300,200,3.21'))['rows'][0]['price']==3210
    with pytest.raises(ValueError):
        parse(**csv('代码,成交数量,成交价,方向,成交金额,日期\n510300,100,3,买,311,20250901'))


def test_atomic_import_and_t1():
    b=change(a.empty(),'snapshot',date='2026-12-14',cash=50000,rows=[])
    txt='证券代码,成交数量,成交均价,操作,成交日期,佣金\n510300,200,4.1,买入,20261215,5'
    with pytest.raises(ValueError,match='T\\+1'):
        change(b,'import',**csv(txt+'\n510300,100,4,卖出,20261215,5'))
    assert a.transact()==b
    c=change(b,'import',**csv(txt))
    assert c['cash']==4917500
    with pytest.raises(ValueError):
        change(c,'import',**csv(txt))
    with pytest.raises(ValueError):
        change(c,'trade',day='2026-12-16',symbol='510300',shares=100000,price=4,fee=3,side='buy')


def test_band_and_deposit():
    s='510300.SH'
    bar={s:dict(close=10,tradable=True)}
    def orders(n):
        return e.decision(e.SMART,20000000,{s:n},bar,{s:.2},True)[1]
    assert not orders(2400) and orders(2300)=={s:1700}
    b=a.transact(True,dict(op='demo',rev=0))
    assert not a.plan(b)['orders']
    for n in (500000,2000000):
        jobs=a.plan(b,n)['orders']
        assert jobs and all(q['side']=='buy' and not q['shares']%100 for q in jobs)
        assert sum(q['fee']+q['amount'] for q in jobs)<=n


def test_step_and_confirmation():
    b=change(a.empty(),'snapshot',cash=200000,rows=[])
    o=a.plan(b)['orders'][0]
    with pytest.raises(ValueError):
        change(b,'complete',date='2026-12-17',symbol=o['symbol'],price=1,fee=5,shares=100)
    assert e.lag(e.SMART,100)==2 and e.lag(e.SMART,-100)==1
    assert e.blocked(None) and e.blocked(dict(tradable=True,reference=10,open=10.151))
    assert not e.blocked(dict(tradable=True,reference=10,open=10.15))


def test_flow_and_stress():
    b=change(a.empty(),'snapshot',date='2025-01-02',cash=200000,rows=[])
    b=change(b,'deposit',amount=5000,date='2025-06-03')
    m=compare(b)
    assert m['series'][-1]['returns'][0]==0 and m['flows']==500000
    assert m['residual']-m['fee']-m['slip']-m['drag']==m['difference']
    assert all(x['loss']<0 for x in risk(20500000,[],e.SMART)['episodes'])


def test_confirmed_fill_no_repeat_or_unsettled_credit(monkeypatch):
    class Clock(date):
        @classmethod
        def today(cls):
            return cls(2026,12,21)
    monkeypatch.setattr(a,'date',Clock)
    b=change(a.empty(),'snapshot',cash=200000,rows=[])
    o=a.plan(b)['orders'][0]
    info=dict(date='2026-12-21',symbol=o['symbol'],price='1.22',shares=100,fee=5)
    c=change(b,'complete',**info)
    assert c['cash']==20000000-12700 and c['positions'][o['symbol']]['shares']==100
    assert a.transact()==c
    with pytest.raises(ValueError):
        change(c,'complete',**info)
    c['cash']-=1
    with pytest.raises(ValueError):
        a.reconcile(c)


def test_mirrors_reproduce_strict_and_hold():
    b=change(a.empty(),'snapshot',date='2018-01-02',cash=200000,rows=[])
    m=compare(b)
    assert [v['nav'][1] for v in m['series']]==e.tape().paths[e.SMART]
    assert m['series'][-1]['nav'][2]!=m['series'][-1]['nav'][1]
    assert len(a.plan(b)['buckets'])==5
    assert not a.plan(b)['holds']


@pytest.mark.parametrize('k',[e.SMART,e.GEAR,'B1','B0','RP','Mix50'])
def test_audit(k):
    t=e.tape()
    proof=audit.current()
    for case in e.SCENARIOS:
        rows=e.replay(k,case)
        assert len(rows)==2174
        stats=audit.summarize(rows)
        assert len(stats['years'])==9 and stats['all']['error']==0
        assert stats==proof['results'][k][case]
        if case==e.SCENARIOS[0]:
            assert [x['nav'] for x in rows]==t.paths[k]
        if case==e.SCENARIOS[3]:
            assert stats['all']['penalty']>0


def test_api_and_release():
    url='/api/v3/operations/'
    data=asyncio.run(get(app,url+'account'))[1]
    assert not data['book']['events']
    payload=dict(rev=0,release=data['release'],op='demo')
    assert update(payload,True)['rev']==1
    with pytest.raises(HTTPException):
        update(payload,True)
    assert asyncio.run(get(app,url+'account',dict(demo='true')))[1]['plan']['holds']
    assert asyncio.run(get(app,url+'day',dict(date='2018-01-02',strategy=e.SMART,case=e.SCENARIOS[0])))[1]['orders']
    assert asyncio.run(get(app,url+'day',dict(date='2018-01-01',strategy='..',case='')))[0]==404
    res=allocation(dict(release=data['release'],study='stage3',fee='base',region='global',
            focus=e.SMART,amount=200000,units={}))
    assert res['cash']>=0 and all(x['shares']%100==0 for x in res['rows'])
