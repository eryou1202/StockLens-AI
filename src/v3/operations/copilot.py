"""Local evidence and configuration. No AI access to transactional code."""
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


def clean(value):
    if not isinstance(value,str):
        raise ValueError
    return value.strip().strip('\ufeff \t\r\n"\'').strip()


def read_config():
    path=private()
    raw=json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else {}
    if not isinstance(raw,dict):
        raise ValueError
    return raw


def endpoint(url):
    from urllib.parse import urlsplit
    base=clean(url).rstrip('/').removesuffix('/chat/completions').rstrip('/')
    u=urlsplit(base)
    if not u.hostname or u.username is not None or u.query or u.fragment or '\\' in base or u.port==0:
        raise ValueError
    if u.scheme!='https' and not (u.scheme=='http' and u.hostname in ('127.0.0.1','::1','localhost')):
        raise ValueError
    if u.hostname.endswith('.invalid') or re.search(r'[\s\x00-\x1f]',base):
        raise ValueError
    return base


def settings(raw=None):
    local=Path(os.getenv('STOCKLENS_ENV_FILE',ROOT/'.env.local'))
    cfg={}
    if local.is_file():
        for line in local.read_text(encoding='utf-8-sig').splitlines():
            k,_,v=line.strip().removeprefix('export ').partition('=')
            if k.strip().startswith(PREFIX):
                cfg[k.strip()]=clean(v)
    raw=read_config() if raw is None else raw
    def get(k,default=''):
        return clean(raw.get(k) or os.getenv(k) or cfg.get(k) or default)
    key='' if raw.get('disabled') else get(KEY)
    base=endpoint(get(PREFIX+'BASE_URL','https://api.deepseek.com'))
    model=get(PREFIX+'MODEL','deepseek-chat')
    if not re.fullmatch(r'[A-Za-z0-9._:/@+-]{1,160}',model):
        raise ValueError
    if key and (not re.fullmatch(r'[!-~]{8,512}',key) or key in base or key in model):
        raise ValueError
    return key,base,model


def configure(data):
    from .chat import probe
    op=data.get('op','status')
    with LOCK:
        raw=read_config()
        if op in ('save','clear','restore'):
            if op=='save':
                key=clean(data.get('key',''))
                if 'base' in data:
                    base=endpoint(data['base'])
                    if not key and base!=settings(raw)[1]:
                        raise ValueError('切换平台须重新输入密钥')
                    raw[PREFIX+'BASE_URL']=base
                if 'model' in data:
                    raw[PREFIX+'MODEL']=clean(data['model'])
                if key:
                    raw.update({KEY:key,'disabled':False})
                if not settings(raw)[0]:
                    raise ValueError
            else:
                raw.pop(KEY,None)
                raw['disabled']=op=='clear'
                if op=='restore':
                    raw.pop(PREFIX+'BASE_URL',None)
                    raw.pop(PREFIX+'MODEL',None)
            settings(raw)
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
        key,base,model=settings(raw)
    result=dict(configured=bool(key),suffix=key[-4:],model=model,base=base,disabled=bool(raw.get('disabled')))
    if op=='test':
        result.update(probe((key,base,model)))
    return result


def readonly(path,sql):
    import sqlite3
    from contextlib import closing
    if not path.exists():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=2)) as db:
        db.execute('PRAGMA query_only=ON')
        return db.execute(sql).fetchone()


def practice():
    root=Path(os.getenv('STOCKLENS_SANDBOX_DIR',release.DATA.parent/'v4_operations'))
    row=readonly(root/'sandbox.sqlite','SELECT rev,state FROM training WHERE id=1')
    if not row:
        raise ValueError
    state=json.loads(row[1])
    if state['release']!=tape().rid:
        raise ValueError
    return dict(sandbox.simulate(state),rev=row[0])


def desk(demo,concentrate=True,deposit='0'):
    from .account import empty,reconcile
    from .api import present
    root=Path(os.getenv('STOCKLENS_ACCOUNT_DIR',release.DATA.parent/'v4_operations/private'))
    row=readonly(root/('demo.sqlite' if demo else 'personal.sqlite'),
                 'SELECT payload FROM revisions ORDER BY rev DESC LIMIT 1')
    b=json.loads(row[0]) if row else empty()
    reconcile(b)
    if b.get('pending_day')!=tape().days[-1]:
        b['pending']=None
    return present(b,demo,deposit,True,concentrate)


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
        p=practice()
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
    data=desk(x['demo'],concentrate=x.get('concentrate') is not False)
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
    from .chat import explain_once
    return explain_once(x)
