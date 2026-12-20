"""No broker, network or persistent account required."""
import json

import asyncio
from types import SimpleNamespace
import pytest

from src.v2.api.app import app
from src.v3.operations import sandbox as s, copilot as ai, watch, account, api

async def request(path,payload):
    out=[]
    async def receive():
        return dict(type='http.request',body=json.dumps(payload).encode())
    async def send(message):
        out.append(message)
    await app(dict(type='http',method='POST' if payload else 'GET',path=path,query_string=b'',
                   asgi={'version':'3.0','spec_version':'2.4'},http_version='1.1',scheme='http',
                   headers=[(b'host',b'testserver'),(b'content-type',b'application/json')]),receive,send)
    text=b''.join(m.get('body',b'') for m in out).decode()
    return SimpleNamespace(text=text,status_code=out[0]['status'],json=lambda:json.loads(text))


client=SimpleNamespace(get=lambda path:asyncio.run(request(path,None)),
                       post=lambda path,json:asyncio.run(request(path,json)))
url='/api/v3/operations/'


@pytest.fixture(autouse=True)
def isolated(tmp_path,monkeypatch):
    for var in ('PRIVATE','QUOTES','ACCOUNT','SANDBOX'):
        monkeypatch.setenv('STOCKLENS_'+var+'_DIR',str(tmp_path/var))
    monkeypatch.setenv('STOCKLENS_ENV_FILE',str(tmp_path/'.env.local'))
    for var in ('API_KEY','MODEL','BASE_URL'):
        monkeypatch.delenv('DEEPSEEK_'+var,raising=False)
    monkeypatch.setattr(ai.requests,'post',lambda *a,**kw:pytest.fail('external request'))


def test_cash():
    g=watch.deviation({'511010.SH':10},100,{'511010.SH':.25,'510300.SH':.7},20)
    assert abs(g['债现'])<1e-9
    assert watch.detect(.12,{},g)['level']=='red'


@pytest.mark.parametrize('amount',[1000,5000,20000])
def test_pool(amount):
    b=account.transact(True,dict(op='demo',rev=0))
    ref=account.plan(b,amount*100,concentrate=False)
    p=account.plan(b,amount*100)
    assert p['comparison']['pooled']['fee']<p['comparison']['original']['fee']
    assert sum(o['amount']+o['fee'] for o in p['orders'])<=amount*100
    assert all(o['shares']%100==0 and o['side']=='buy' for o in p['orders'])
    chosen=account.transact(True,dict(op='deposit',amount=amount,concentrate=False,rev=b['rev']))
    assert chosen['pending']==ref['orders']


@pytest.mark.parametrize('key',s.STARTS)
def test_first_fill_and_prefix(key,tmp_path):
    b=s.session()
    b=s.session(dict(rev=b['rev'],op='reset',scene=key))
    assert b['date']==s.STARTS[key] and len(b['curve'])==1
    a=s.session(dict(rev=b['rev'],op='fill'))
    assert a['curve'][:1]==b['curve'] and a['smart']==a['mine']
    assert a['mine']['count'] and a['mine']['error']==0
    z=s.session(dict(rev=a['rev'],op='week'))
    assert z['curve'][:3]==a['curve'] and len(z['curve'])==8
    assert max(r['day'] for r in z['curve'])==z['date']
    assert not (tmp_path/'ACCOUNT').exists()
    assert z==s.session()
    with pytest.raises(ValueError):
        s.session(dict(rev=a['rev'],op='day'))


def test_manual_and_advance():
    st=s.reset({})
    px=s.tape().market['2020-02-24']['510300.SH']['open']
    r=s.update(st,dict(op='fill',edits={'510300.SH':dict(price=px,fee='6.01')}))
    assert any(t.get('manual') and t['commission']==601 for t in r['trades'])
    q=s.update(st,dict(op='deposit',amount=5000))
    assert q['mine']['net']==r['mine']['net'] and q['smart']['cash']==r['smart']['cash']+500000
    p=s.update(st,dict(op='strategy',strategy='B0'))
    assert p['strategy']=='B0'
    assert s.update(st,dict(op='alert'))['warning']['level']!='green'
    assert s.update(st,dict(op='review'))['review']


def test_custom_day_end():
    a=client.get(url+'sandbox').json()
    for op in ('reset','day','week'):
        a=client.post(url+'sandbox',json=dict(op=op,rev=a['rev'],scene='custom',
            start='2024-09-20',end='2024-09-23')).json()
    assert a['finished'] and len(a['curve'])==2 and a['date']=='2024-09-23'


def mock_reader(monkeypatch,choices):
    class Reply:
        status_code=200
        def json(self):
            return dict(choices=[dict(message=dict(content=json.dumps(dict(choices=choices))))])
    def post(endpoint,**kw):
        assert endpoint=='https://api.deepseek.com/chat/completions'
        assert not kw['allow_redirects'] and 'abc123456' not in json.dumps(kw['json'])
        return Reply()
    monkeypatch.setattr(ai.requests,'post',post)


def test_key_control(monkeypatch,tmp_path):
    mock_reader(monkeypatch,[[0,0]])
    (tmp_path/'.env.local').write_text('DEEPSEEK_API_KEY=env-abcdef0123')
    for op,last in [('status','0123'),('save','3456'),('test','3456'),('clear',''),('restore','0123')]:
        res=client.post(url+'ai/config',json=dict(op=op,key='abc123456'))
        assert res.json()['suffix']==last and 'abc12' not in res.text
        if op=='test':
            assert res.json()['ok']
    monkeypatch.setenv('DEEPSEEK_BASE_URL','https://invalid.invalid')
    assert client.post(url+'ai/config',json=dict(op='test')).status_code==422


@pytest.mark.parametrize('x',[dict(kind='stock',symbol='000001.SZ'),dict(kind='sandbox',rev=1),
    dict(kind='replay',date='2020-03-23',strategy='B1_Smart',case='Delay_1D'),
    dict(kind='ledger',demo=True,rev=1),dict(kind='today',demo=True,rev=1)])
def test_reader(monkeypatch,x):
    account.transact(True,dict(op='demo',rev=0))
    s.session()
    def run():
        return client.post(url+'ai/explain',json=x).json()
    local=run()
    assert local['mode']=='local' and '未配置' in local['notice']
    monkeypatch.setenv('DEEPSEEK_API_KEY','abc123456')
    mock_reader(monkeypatch,[[0,0]])
    assert run()['mode']=='ai'
    mock_reader(monkeypatch,[['伪造收益',0]])
    assert run()['lines']==local['lines']
    def timeout(*a,**kw):
        raise ai.requests.Timeout('abc123456')
    monkeypatch.setattr(ai.requests,'post',timeout)
    assert 'abc123456' not in str(run()) and run()['mode']=='local'


def test_real_archive_deciles():
    scores=ai.deciles(s.tape().rid)
    for n in (1,2,10):
        code=next(k for k,v in scores.items() if v[0]==n)
        assert f'D{n} ·' in ai.stock(code)[0][0]


def test_red_context_is_not_personal_drawdown():
    st=s.reset(dict(scene='D'))
    p=s.update(st,dict(op='red'))
    assert p['date']>st['start'] and p['historical_red'] and p['mine']['mdd']==0
    st['date']='2026-11-25'
    assert round(s.simulate(st)['historical_drawdown'],4)==.1664


def test_delay_only_for_aligned_signals():
    assert '不可核' in ai.delay([{'day':'2020-02-24'}])
    assert '累计晚 1' in ai.delay([dict(day='2020-02-24',signal='2020-02-20',lag=1)])


def test_custom_restart():
    p=s.session()
    p=s.session(dict(rev=p['rev'],op='reset',scene='custom',start='2024-09-20',end='2024-09-23'))
    z=s.session(dict(op='day',rev=p['rev']))
    b=s.session(dict(op='reset',rev=z['rev'],restart=True))
    assert b['date']==p['date'] and b['curve']==p['curve']
