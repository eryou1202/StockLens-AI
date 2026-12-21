"""Loopback JSON only. No broker connectivity, order transmission or implicit writes."""
from fastapi import APIRouter, HTTPException, Request, Response, Depends
from .account import transact, plan, transition_preview
from . import premium, watch, sandbox, copilot
from .audit import current, series
from .broker import parse, scaled
from .engine import tape, NAMES, PLANS
from .mirrors import risk, compare
from ..api.etf_board import board
from ..etf.ledger import gross, mills, charges


def privacy(request: Request,response: Response):
    response.headers['Cache-Control']='no-store'
    if request.method=='POST' and (request.headers.get('content-type','').split(';')[0]!='application/json'
            or request.headers.get('sec-fetch-site')=='cross-site'):
        raise HTTPException(403,'仅支持本机 JSON 记账')


router=APIRouter(prefix='/api/v3/operations',include_in_schema=False,dependencies=[Depends(privacy)])


@router.get('/sandbox')
def practice():
    return sandbox.session()


@router.post('/sandbox')
def advance(data:dict):
    try:
        return sandbox.session(data)
    except (KeyError,ValueError,TypeError,AttributeError) as exc:
        raise HTTPException(422,'请检查剧本、日期与操作参数，或刷新进度。') from exc


@router.post('/ai/config')
def configure(data:dict):
    try:
        return copilot.configure(data)
    except (OSError,ValueError,TypeError,AttributeError):
        raise HTTPException(422,'请检查密钥、模型、HTTPS 地址或文件权限。更换平台请重新输入对应密钥。') from None


@router.post('/ai/chat')
def dialogue(data:dict):
    from fastapi.responses import StreamingResponse
    from .chat import stream
    return StreamingResponse(stream(data),media_type='text/event-stream',
                             headers={'Cache-Control':'no-store','X-Accel-Buffering':'no'})


@router.post('/ai/explain')
def explain(data:dict):
    try:
        return copilot.explain(data)
    except (OSError,KeyError,TypeError,ValueError,AttributeError):
        raise HTTPException(422,'本地证据不足或版本不一致，请刷新页面。') from None


@router.get('/audit')
def history():
    m=current()
    return dict(**m,names=NAMES)


@router.get('/day')
def lookup(strategy:str,case:str,date:str):
    m=current()
    if strategy not in m['results'] or case not in m['results'][strategy] or date not in m['days']:
        raise HTTPException(404,'不在发布的复盘日历内')
    key=strategy+'_'+case+'.json.gz'
    rows=series(m['run'],key,m['files'][key])
    i=m['days'].index(date)
    return dict(rows[i],warning=watch.historical(strategy,rows,i))


@router.post('/refresh')
def refresh_quotes():
    return premium.refresh()


@router.get('/switch')
def preview_switch(strategy:str,demo:bool=False,concentrate:bool=True):
    try:
        return dict(transition_preview(transact(demo),strategy,premium.view(),concentrate),release=tape().rid)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc


@router.get('/account')
def account(demo:bool=False,deposit:str='0',mirrors:bool=True,concentrate:bool=True):
    try:
        return present(transact(demo),demo,deposit,mirrors,concentrate)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc


def present(b,demo,deposit,mirrors,concentrate):
    try:
        addition=scaled(deposit)
        a=plan(b,addition,concentrate=concentrate)
        if not addition and b['pending'] is not None:
            a['comparison']=None
            a.update(orders=b['pending'],reason='待逐笔核对，请以实际交割单为准。' if b['pending'] else '当前计划已结束。')
        quotes=premium.view()
        a['orders']=premium.protect(a['orders'],quotes)
        if b['pending'] is not None:
            b['pending']=premium.protect(b['pending'],quotes)
        comparison=compare(b)
        return dict(book=b,plan=a,plans=PLANS,demo=demo,quotes=quotes,
            warning=watch.today(b,a,comparison,quotes),
            risk=risk(a['nav'],a['holds'],b['strategy']) if mirrors else None,
            mirrors=comparison if mirrors else None,release=tape().rid)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc


@router.post('/preview')
def preview(data:dict):
    try:
        return parse(data['name'],data['content'])
    except (KeyError,ValueError,TypeError,AttributeError) as exc:
        raise HTTPException(422,str(exc)) from exc


@router.post('/allocation')
def allocation(x:dict):
    try:
        if x['study'] not in ('stage25','stage3') or x['region'] not in ('global','ex513500','domestic') or x['fee'] not in ('base','no_floor','double'):
            raise ValueError('场景不存在')
        data=board(x['region'],x['fee'],x['study'],x['release'])
        budget=scaled(x['amount'])
        item=data['items'][x['focus']]
        floor,slip=data['cost']
        rows=[]
        for s,w in item['weights'].items():
            quote=data['quotes'][s]
            px=mills(quote['close'])
            n=int(w*budget)//gross(px,100)*100 if quote['tradable'] else 0
            rows.append(dict(id=s,w=w,quote=quote,target=int(w*budget+.5),shares=n,
                             current=scaled(x['units'].get(s,0),1)))
        def cost(r):
            px=mills(r['quote']['close'])
            amt=gross((px*(10000+slip)+5000)//10000,r['shares'])
            return amt+charges(amt,minimum=floor)['commission']
        if sum(map(cost,rows))>budget:
            for row in rows:
                while row['shares'] and cost(row)>row['target']:
                    row['shares']-=100
        total=sum(map(cost,rows))
        for row in rows:
            delta=row['shares']-row['current']
            diff=gross(mills(row['quote']['close']),abs(delta))
            row.update(delta=delta,diff=diff if delta>=0 else -diff,
                       skip=bool(any(r['current'] for r in rows) and item['band'] and diff<item['band']*100))
        return dict(rows=rows,cash=budget-total,fees=total-sum(gross(mills(r['quote']['close']),r['shares']) for r in rows))
    except (ValueError,KeyError,TypeError,AttributeError) as exc:
        raise HTTPException(422,str(exc)) from exc


@router.post('/record')
def update(data:dict,demo:bool=False):
    try:
        if data.get('release')!=tape().rid:
            raise HTTPException(409,'请刷新发布版本')
        return dict(rev=transact(demo,data)['rev'])
    except (KeyError,ValueError,TypeError,AttributeError) as exc:
        raise HTTPException(422,str(exc)) from exc
