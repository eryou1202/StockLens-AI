"""Local fact cards. The external reader may select evidence and approved coaching only."""
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import tempfile
from threading import Lock

import numpy as np
import requests

from ..api import release
from . import sandbox
from .engine import tape, SCENARIOS
from .audit import current, series

ROOT=release.DATA.parents[1]
PREFIX='DEEPSEEK_'
KEY=PREFIX+'API_KEY'
LOCK=Lock()
SCORE='98a1fb8cb93e96d37163462d48cde42de579bb01eb746076155467e02c52a915'


def private():
    return Path(os.getenv('STOCKLENS_PRIVATE_DIR',ROOT/'data/v4_operations/private'))/'secrets.json'


def read_config():
    path=private()
    raw=json.loads(path.read_bytes()) if path.exists() else {}
    if not isinstance(raw,dict):
        raise ValueError
    return raw


def settings():
    local=Path(os.getenv('STOCKLENS_ENV_FILE',ROOT/'.env.local'))
    cfg={}
    if local.is_file():
        for line in local.read_text(encoding='utf-8-sig').splitlines():
            key,_,v=line.strip().removeprefix('export ').partition('=')
            if key.strip().startswith(PREFIX):
                cfg[key.strip()]=v.strip().strip('"\'')
    raw=read_config()
    def get(k,default=''):
        return str(os.getenv(k) or cfg.get(k) or raw.get(k) or default).strip()
    key='' if raw.get('disabled') else str(raw.get(KEY) or get(KEY)).strip()
    base=get(PREFIX+'BASE_URL','https://api.deepseek.com').rstrip('/')
    model=get(PREFIX+'MODEL','deepseek-chat')
    if base not in ('https://api.deepseek.com','https://api.deepseek.com/v1') or not re.fullmatch(r'[A-Za-z0-9._-]{1,80}',model):
        raise ValueError
    if key and not re.fullmatch(r'[!-~]{8,512}',key):
        raise ValueError
    return key,base,model


def configure(data):
    op=data.get('op','status')
    with LOCK:
        if op in ('save','clear','restore'):
            raw=read_config()
            if op=='save':
                v=data.get('key')
                if not isinstance(v,str) or not re.fullmatch(r'[!-~]{8,512}',v.strip()):
                    raise ValueError
                raw.update({KEY:v.strip(),'disabled':False})
            else:
                raw.pop(KEY,None)
                raw['disabled']=op=='clear'
            dest=private()
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile('w',dir=dest.parent,encoding='utf8',delete=False) as f:
                json.dump(raw,f)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.replace(f.name,dest)
            finally:
                Path(f.name).unlink(missing_ok=True)
        elif op not in ('status','test'):
            raise ValueError
        key,base,model=settings()
    result=dict(configured=bool(key),suffix=key[-4:],model=model,disabled=bool(read_config().get('disabled')))
    if op=='test' and key:
        result['ok']=bool(select([['连接检查','仅核对接口可用性']],(key,base,model)))
    return result


def select(cards,config):
    key,base,model=config
    system=('你是纪律复盘教练。只依据事实，优先解释风险、实际费用与可核偏差。'
            '选择最多三条最重要且互补的事实索引及对应解释索引，均从零开始。'
            '每行首列是事实，其余列为可选点评。只输出 JSON，例如 {"choices":[[0,0]]}。禁止自由文本、预测和买卖建议。')
    try:
        response=requests.post(base+'/chat/completions',headers={'Authorization':'Bearer '+key},
            json=dict(model=model,messages=[dict(role='system',content=system),
                 dict(role='user',content=json.dumps(cards,ensure_ascii=False))],
                 response_format={'type':'json_object'},max_tokens=512,temperature=0),
            timeout=(3,10),allow_redirects=False)
        if response.status_code!=200:
            return []
        obj=json.loads(response.json()['choices'][0]['message']['content'])
        choices=obj['choices']
        if set(obj)!={'choices'} or type(choices)!=list or not 1<=len(choices)<=3:
            return []
        selected={}
        for i,j in choices:
            if type(i)!=int or type(j)!=int or not 0<=i<len(cards) or not 0<=j<len(cards[i])-1 or i in selected:
                return []
            selected[i]=cards[i][0]+' '+cards[i][j+1]
        return list(selected.values())
    except (requests.RequestException,ValueError,KeyError,IndexError,TypeError,AttributeError):
        return []


@lru_cache(maxsize=2)
def deciles(rid):
    root=release.CLEAN
    meta,_=release.panel(rid)
    path=root/'panel'
    manifest=json.loads((path/'manifest.json').read_bytes())
    mask=np.load(release.verify(path/'mask.npy',manifest['files']['mask.npy']),mmap_mode='r')
    scores=np.load(release.verify(root/'scores.npy',SCORE),mmap_mode='r')
    if mask.shape!=scores.shape or scores.shape!=(len(meta['days']),len(meta['symbols'])):
        raise ValueError
    ids=np.flatnonzero(mask[-1])
    values=scores[-1,ids]
    if not np.isfinite(values).all():
        raise ValueError
    rank=np.argsort(-values,kind='stable')[::-1]
    return {meta['symbols'][ids[i]]:(number,float(values[i])) for number,group in
            enumerate(np.array_split(rank,10),1) for i in group}


def ratio(v):
    return '不可核' if v is None else f'{v:.2%}'


def stock(s):
    t=tape()
    meta,a=release.panel(t.rid)
    j=meta['symbols'].index(s)
    info=release.quotes(t.rid)['rows'][j]
    n,value=deciles(t.rid).get(s,(None,None))
    tag=('无有效分数，无法判定' if not n else f'D{n} · {value:.6f} · '+('命中低分红旗' if n<=2 else '未命中低分红旗'))
    prices=a['close'][-21:,j].astype(float)*a['factor'][-21:,j]
    dd=vol=None
    if info.get('close') and np.isfinite(prices).all() and min(prices)>0:
        dd=float(max(1-prices/np.maximum.accumulate(prices)))
        vol=float(np.std(prices[1:]/prices[:-1]-1,ddof=1))
    adv=info.get('amount20')
    liquidity='不可核' if adv is None else f'{adv/10000:,.1f} 万元'
    return [[f"{t.days[-1]} · {s} 六因子归档 {tag}。",'只用于排雷，不代表未来方向。','最低两组只作复核提醒。'],
            [f'近 20 日最大回撤 {ratio(dd)}，日波动 {ratio(vol)}。','两项一起看，避免只盯近期涨幅。'],
            [f'20 日均成交额 {liquidity}。','成交额不代表可成交深度。']]


def commission(rows):
    amt=sum(r.get('gross',r.get('amount',0)) for r in rows)
    fee=sum(r.get('commission',r.get('fee',0)) for r in rows)
    pct=ratio(fee/amt if amt and all(r.get('fee_known',True) for r in rows) else None)
    return f'{len(rows)} 笔成交，已知佣金 {fee/100:.2f} 元，占成交额 {pct}。'


def delay(rows):
    dates={d:i for i,d in enumerate(tape().days)}
    days=[dates[r['day']]-dates[r['signal']]-r['lag'] for r in rows
          if r.get('signal') in dates and r['day'] in dates and 'lag' in r]
    if not days:
        return '缺少能对齐的信号或交易日，执行延迟不可核。'
    return (f'可核 {len(days)} 笔，晚于计划 {sum(d>0 for d in days)} 笔，'
            f'累计晚 {sum(max(0,d) for d in days)} 个交易日。')


def facts(x):
    kind=x['kind']
    if kind=='stock':
        return stock(x['symbol'])
    if kind=='sandbox':
        p=sandbox.session()
        if x.get('rev')!=p['rev']:
            raise ValueError
        rows=p['curve']
        result=[]
        for part in np.array_split(np.arange(len(rows)),min(len(rows),3)):
            i,j=int(part[0]),int(part[-1])
            def gain(k):
                return (1+rows[j][k])/(1+(rows[i-1][k] if i else 0))-1
            phase=rows[i:j+1]
            result.append([f"{phase[0]['day']} 至 {phase[-1]['day']}，演练 {ratio(gain('mine'))}，纪律线 {ratio(gain('smart'))}，"
                f"成交 {sum(r['trades'] for r in phase)} 笔，换挡 {sum(r['strategy']!=rows[h-1]['strategy'] for h,r in enumerate(phase,i) if h)} 次。",
                '复核换挡与成交先后。','对照空仓和手续费影响，短期差异不能证明择时有效。'])
        return result
    if kind=='replay':
        m=current()
        i=m['days'].index(x['date'])
        k=x['strategy']
        case=x['case']
        if case not in m['results'][k]:
            raise ValueError
        def path(c):
            file=k+'_'+c+'.json.gz'
            return series(m['run'],file,m['files'][file])[:i+1]
        rows=path(case)
        trades=[a for r in rows for a in r['fills']]
        gap=path(SCENARIOS[1])[-1]['nav']-path(SCENARIOS[0])[-1]['nav']
        return [[f"截至 {x['date']}，"+commission(trades),'注意碎单的最低佣金。'],
                [f"累计滑点 {sum(f['slippage'] for f in trades)/100:.2f} 元。",'核对估计成本与实际成交差异。'],
                [f"晚一天相对严格执行的净值差 {gap/100:+.2f} 元。",'仅为同期对照，不能据此预测延迟收益。']]
    if kind not in ('today','ledger') or type(x.get('demo'))!=bool:
        raise ValueError
    from .api import account
    data=account(x['demo'],concentrate=x.get('concentrate') is not False)
    b,p,m=data['book'],data['plan'],data['mirrors']
    if x.get('rev')!=b['rev']:
        raise ValueError
    if kind=='ledger':
        rows=[e for e in b['events'] if e['kind']=='trade']
        diff=m.get('difference')
        gap='不可核' if diff is None or m.get('warning') else f'{diff/100:+.2f} 元'
        return [[commission(rows),'优先复核小单费率。','缺失费用请对照交割单。'],
                [f"已知开盘滑点 {sum(r['slippage'] or 0 for r in rows)/100:.2f} 元，缺参考价 {sum(r['slippage'] is None for r in rows)} 笔。",'留意参考价与成交时点的差异。'],
                [f"相对纪律账户的资产差 {gap}。"+delay(rows),'资产差也受持仓与现金影响。']]
    warning=data['warning']
    light={'yellow':'黄','red':'红','green':'绿'}[warning['level']]
    quotes=data['quotes']
    market=(quotes['observed'] or p['as_of'])[:10]
    gaps='、'.join(f'{k}{v:+.2%}' for k,v in warning['gaps'].items()) or '暂无可核持仓'
    guards=[j['guard'] for j in p['orders'] if j.get('guard')]
    detail='、'.join(q['symbol']+' '+ratio(q['premium'])+(' 已拦截' if q['blocked'] else '') for q in guards)
    return [[f"{light}灯。"+'；'.join(warning['reasons'])+f" 各桶偏离 {gaps}。",'债现包含现金，灯色只作提醒。','先核对风险来源，不自动减仓。'],
            [f"目标 {p['signal']}，行情 {market}，估值 {p['as_of']}，预计复核 {p['quarter']}。",'目标日期与估值日期各自独立。'],
            [f"溢价核对 {detail or '无待买指令'}。预计佣金和滑点合计 {sum(o['fee']+o['slippage'] for o in p['orders'])/100:.2f} 元。",'无法核价时需另查净值。']]


def explain(x):
    cards=facts(x)
    try:
        cfg=settings()
    except (ValueError,OSError):
        cfg=None
    lines=select(cards,cfg) if cfg and cfg[0] else []
    if x['kind']=='sandbox' and len(lines)!=len(cards):
        lines=[]
    return dict(mode='ai' if lines else 'local',notice='' if lines else
                ('未配置 DeepSeek，以下为本地核对。' if cfg and not cfg[0] else '副驾暂不可用，已切换本地核对。'),
                lines=lines or [c[0]+' '+c[1] for c in cards])
