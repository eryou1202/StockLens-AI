import json
import pytest
import requests
from src.v3.operations import chat, copilot, account, sandbox
from src.v3.operations.api import dialogue

SECRET='sk-unit-test-secret'


@pytest.fixture(autouse=True)
def isolate(tmp_path,monkeypatch):
    for k in ('PRIVATE','ACCOUNT','SANDBOX','QUOTES'):
        monkeypatch.setenv('STOCKLENS_'+k+'_DIR',str(tmp_path/k))
    monkeypatch.setenv('STOCKLENS_ENV_FILE',str(tmp_path/'.env.local'))
    monkeypatch.setenv('DEEPSEEK_API_KEY',SECRET)
    for k in ('DEEPSEEK_BASE_URL','DEEPSEEK_MODEL'):
        monkeypatch.delenv(k,raising=False)
    monkeypatch.setattr(requests,'post',lambda *a,**kw:pytest.fail('unexpected network'))


class Response:
    status_code=200
    headers={}
    def __enter__(self):
        return self
    def __exit__(self,*args):
        pass
    def json(self):
        if self.status_code==200:
            return {'choices':[dict(message=dict(content='OK'))]}
        return dict(error=dict(message='vendor message '+SECRET))
    def iter_lines(self,**kw):
        for d in [dict(reasoning_content='推演'),dict(content='依据 '+SECRET[:10]),dict(content=SECRET[10:]+' 核对')]:
            yield b'data: '+json.dumps(dict(choices=[dict(delta=d)])).encode()
        yield b'data: [DONE]'


def query(**kw):
    return dict(messages=[dict(role='user',content='问'),dict(role='assistant',content='答'),
                          dict(role='user',content='继续')],panorama=False,**kw)


@pytest.mark.parametrize('status',[401,402,404,429])
def test_real_codes(monkeypatch,status):
    r=Response()
    r.status_code=status
    monkeypatch.setattr(requests,'post',lambda *a,**kw:r)
    for reply in [copilot.configure(dict(op='test')), json.loads(next(chat.stream(query()))[6:])]:
        assert reply['status']==status and chat.ERRORS[status] in reply['error']
        assert 'vendor message' in reply['error'] and SECRET not in str(reply)


def test_timeout(monkeypatch):
    def timeout(*a,**kw):
        raise requests.Timeout(SECRET)
    monkeypatch.setattr(requests,'post',timeout)
    for reply in [str(copilot.configure(dict(op='test'))),next(chat.stream(query()))]:
        assert '超时' in reply and SECRET not in reply


def test_bom(tmp_path,monkeypatch):
    monkeypatch.delenv('DEEPSEEK_API_KEY')
    (tmp_path/'.env.local').write_text('DEEPSEEK_API_KEY="  '+SECRET+' " \n',encoding='utf-8-sig')
    assert copilot.settings()[0]==SECRET
    path=copilot.private()
    path.parent.mkdir()
    path.write_text(json.dumps(dict(DEEPSEEK_API_KEY=" ' "+SECRET+" ' ",DEEPSEEK_MODEL=' "demo/chat-v1" ')),encoding='utf-8-sig')
    assert copilot.settings()[::2]==(SECRET,'demo/chat-v1')


def test_custom(monkeypatch):
    with pytest.raises(ValueError):
        copilot.configure(dict(op='save',base='https://another.example/v1'))
    copilot.configure(dict(op='save',key=SECRET,base=' https://another.example/v1/ ',model='ds/reasoner'))
    def post(url,**kw):
        assert url=='https://another.example/v1/chat/completions'
        assert kw['json']['model']=='ds/reasoner'
        assert kw['allow_redirects'] is False
        assert 'response_format' not in kw['json']
        return Response()
    monkeypatch.setattr(requests,'post',post)
    assert copilot.configure(dict(op='test'))['ok']


@pytest.mark.parametrize('url',['https://bad:123@host.test/v1','http://example.org','https://host.com?key=abc','file:///private'])
def test_unsafe(url):
    with pytest.raises(ValueError):
        copilot.endpoint(url)


def test_stream(monkeypatch):
    import asyncio
    def post(url,**kw):
        assert kw['stream'] and kw['json']['model']=='deepseek-reasoner'
        assert len(kw['json']['messages'])==4
        return Response()
    monkeypatch.setattr(requests,'post',post)
    async def consume():
        response=dialogue(query(model='deepseek-reasoner'))
        assert response.media_type=='text/event-stream'
        return [json.loads(line[6:]) async for line in response.body_iterator]
    result=asyncio.run(consume())
    assert result[0]['type']=='reasoning' and result[-1]['type']=='done'
    assert SECRET not in ''.join(r.get('text','') for r in result)


def test_read_only(tmp_path,monkeypatch):
    account.transact(True,dict(op='demo',rev=0))
    p=sandbox.session()
    def evidence():
        return {x:x.read_bytes() for x in tmp_path.rglob('*') if x.is_file()}
    before=evidence()
    monkeypatch.setattr(account,'transact',lambda *a:pytest.fail('write path'))
    monkeypatch.setattr(sandbox,'session',lambda *a:pytest.fail('write path'))
    d=chat.context(dict(demo=True,chips=[dict(kind='fund',symbol='513500.SH')]))
    assert len(d['account']['history'])==4 and 'orders' in d['account']
    z=chat.context(dict(sandbox=True,chips=[dict(kind='sandbox',rev=p['rev'])]))
    assert 'account' not in z and '2026-12-17' not in str(z)
    with pytest.raises(ValueError):
        chat.context(dict(sandbox=True,chips=[dict(kind='stock',symbol='000001.SZ')]))
    chat.context({})
    assert before==evidence()
