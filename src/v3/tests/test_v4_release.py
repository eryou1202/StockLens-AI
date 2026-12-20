import asyncio
import pytest
from src.v2.api.app import app
from src.v3.api.export import get
from src.v3.api import release

def query(path,**kw):
    code,d=asyncio.run(get(app,'/api/v3/'+path,kw))
    assert code==200,(code,d.get('detail'))
    return d

def test_fresh():
    r=query('release/status')
    assert r['clean_snapshot']==release.PIN
    assert r['stock_signal'] is None and r['market_date']==r['stock_backtest']==r['etf_backtest']
    a=query('today',route='B',include_market=1)
    assert a['run_id']==r['release_id'] and not a['cards'] and a['dataset']=='full'
    assert len(a['market']['rows'])==5472
    assert not any(any(x['scores'].values()) for x in a['market']['rows'])
    assert len({x['symbol'] for x in a['market']['rows']})==5472

@pytest.mark.parametrize('url',['ledger','lab','data/status','stocks/000001.SZ','stocks/600519.SH'])
def test_full(url):
    r=query('release/status')
    d=query(url,run_id=r['release_id'])
    assert d['as_of']==r['market_date'] and d['dataset']=='full'
    if 'candles' in d:
        assert len(d['candles'])>2000 and d['candles'][-1]['date']==r['market_date']
        raw=query(url,adjust='raw')
        assert raw['candles'][-1]['close']>0
        if url.endswith('600519.SH'):
            assert d['candles'][-1]['close'] is None and any('未核复权' in w for w in d['warnings'])
        else:
            assert raw['candles'][-1]['close']==pytest.approx(d['candles'][-1]['close'])
        assert raw['candles'][-1]['volume']>0
    if 'comparisons' in d:
        assert len(d['comparisons'])==4 and all(len(q['curve'])==2174 for q in d['comparisons'])
    if 'tier1' in d:
        assert d['tier1'] and d['sources'] and d['stocks']==5472

def test_stale_and_immutable():
    assert asyncio.run(get(app,'/api/v3/release/status',{},'POST'))[0]==405
    assert asyncio.run(get(app,'/api/v3/etf-board',{'release_id':'old'}))[0]==409

@pytest.mark.parametrize('region',['global','ex513500','domestic'])
def test_spectrum(region):
    r=query('release/status')
    for fee in ('base','no_floor','double'):
        d=query('etf-board',study='stage3',release_id=r['release_id'],region=region,fee=fee)
        assert len(d['items'])==7 and len(d['tests'])==5
        assert d['items']['Regime_3Gear']['signal']==r['etf_signal']
        assert all(len(v['yearly'])==9 and len(v['nav'])==2174 for v in d['items'].values())
        assert not d['items']['Bull_Offense']['gate']['pass']
        assert not d['items']['Regime_3Gear']['gate']['pass']
        assert abs(sum(d['gear']['allocation'])-1)<1e-8
        assert d['gear']['day']==r['etf_signal']

def test_lab_history():
    run=query('release/status')['release_id']
    for policy in ('E0','E1','E2'):
        for capital in (100000,200000,300000):
            d=query('release/lab-years',run_id=run,execution=policy,capital=capital)
            assert all(len(year)==9 for year in d['years'].values())
