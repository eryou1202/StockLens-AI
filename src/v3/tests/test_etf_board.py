import asyncio
import pytest
from src.v2.api.app import app
from src.v3.api import etf_board as api
from src.v3.api.export import get

@pytest.mark.parametrize("region",["global","ex513500","domestic"])
@pytest.mark.parametrize("fee",["base","double","no_floor"])
def test_board(region,fee):
    code,data=asyncio.run(get(app, "/api/v3/etf-board",dict(region=region,fee=fee)))
    assert code==200
    assert len(data['items'])==5
    for k,q in data['items'].items():
        assert len(q['nav'])==len(data['dates'])
        assert sorted(q['yearly'])==[str(y) for y in range(2018,2027)]
        assert q['yearly']['2026']['end']==data['as_of']
        if region!='global':
            assert '513500.SH' not in q['weights']
        if region=='domestic':
            assert not any(data['quotes'][s]['cross_border'] for s in q['weights'])
        if k in ('B1','B0','Twin'):
            assert q['gate'] is None
            if region=='global':
                assert q['stats']['all']['net']==data['prior_stats'][k]['all']['net']

def test_readonly():
    assert asyncio.run(get(app,'/api/v3/etf-board',{},'POST'))[0]==405
    assert asyncio.run(get(app,'/api/v3/etf-board',{'fee':'other'}))[0]==422

def test_unavailable(monkeypatch):
    def fail():
        raise ValueError('bad digest')
    monkeypatch.setattr(api,'snapshot',fail)
    assert asyncio.run(get(app,'/api/v3/etf-board'))[0]==503
