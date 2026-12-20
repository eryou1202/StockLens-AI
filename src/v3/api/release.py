"""Verified release pointers. Request parameters never become arbitrary filesystem paths."""
from pathlib import Path
from functools import lru_cache
import hashlib,json,re
import numpy as np
from fastapi import HTTPException
from .market import display_names, summarize

DATA=Path(__file__).resolve().parents[3]/'data/v3_research'
BASE=DATA/'releases'
PIN='7e2c481537b168b466a73887abfeaae996cb09a634dcb82e20f810879650ca95'
CLEAN=DATA/'b_rank_clean_snapshot/20261220_004147_694298'
ARCHIVE=DATA/'pit_meta/runs/20261219_212934_006546'
PREVIOUS=DATA/'stage2_5_etf_opt/20261220_193138_450691'
STAGE3=DATA/'stage3_regime_3gear/20261220_205533_490628'

def sha(p):
    with p.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()

def safe(path):
    if not path.is_relative_to(DATA) or '..' in path.parts:
        raise ValueError('invalid release path')
    part=DATA
    for name in ('',*path.relative_to(DATA).parts):
        part/=name
        if part.is_symlink() or part.is_junction():
            raise ValueError('linked snapshot')
    return path

def verify(path,expected):
    if sha(safe(path))!=expected:
        raise ValueError('invalid fingerprint')
    return path

def current():
    try:
        ptr=json.loads(safe(BASE/'current.json').read_bytes())
        rid=ptr['release_id']
        if not re.fullmatch(r'\d{8}_\d{6}_\d{6}',rid):
            raise ValueError('invalid release')
        return verified(rid,ptr['sha256'])
    except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
        raise HTTPException(503,'统一发布清单不可用或指纹不一致，已拒绝混用快照。') from exc

@lru_cache(maxsize=2)
def verified(rid,digest):
    r=json.loads(verify(BASE/rid/'release.json',digest).read_bytes())
    if (r['release_id']!=rid or r['snapshot']!=PIN or r['archive_id']!=ARCHIVE.name
            or r['status']!='research_tier1' or r['as_of']!=r['stock_backtest']):
        raise ValueError('invalid release metadata')
    for k in ['panel','certificate','audit','pit','industry','st','financials']:
        verify(DATA/r[k]['path'],r[k]['sha256'])
    for study,key in zip([PREVIOUS,STAGE3],r['etf'],strict=True):
        verify(study/'manifest.json',key['sha256'])
    return r

def status():
    r=current()
    return dict(release_id=r['release_id'],market_date=r['as_of'],stock_signal=r['stock_signal'],
        etf_signal=r['etf_signal'],stock_backtest=r['stock_backtest'],etf_backtest=r['etf_backtest'],
        clean_snapshot=r['snapshot'],qualification=r['status'],blockers=r['final_blockers'],
        covered=r['coverage'],stocks=r['stocks'],sessions=r['sessions'],
        portfolio=dict(storage='local_sqlite',legacy=r['ledger'],api='/api/v3/operations/account'),
        pit_sha256=r['pit']['sha256'],certificate_sha256=r['certificate']['sha256'],
        financial_end=r['financial_end'],financial_symbols=r['financial_symbols'],
        archive_id=r['archive_id'],archive_status=r['archive_status'],archive_snapshot=r['archive_snapshot'],
        etf_runs=[PREVIOUS.name,STAGE3.name])

@lru_cache(maxsize=1)
def panel(rid):
    r=current()
    if rid!=r['release_id']:
        raise HTTPException(409,'发布已变更，请刷新')
    try:
        p=CLEAN/'panel'
        manifest=json.loads(safe(p/'manifest.json').read_bytes())
        def verified_panel(name):
            return verify(p/name,manifest['files'][name])
        meta=json.loads(verified_panel('market.json').read_bytes())
        a={k:np.load(verified_panel(k+'.npy'),mmap_mode='r') for k in ['close','op','high','low','amount','factor','halt']}
        for k in ('volumes','archive'):
            path=verify(BASE/rid/(k+'.npy'),r['files'][k+'.npy'])
            a[k]=np.load(path,mmap_mode='r')
        return meta,a
    except (ValueError,OSError,KeyError) as exc:
        raise HTTPException(503,'行情证据不完整') from exc

def number(x,digits=4):
    return round(float(x),digits) if np.isfinite(x) else None

@lru_cache(maxsize=1)
def quotes(rid):
    meta,a=panel(rid)
    rows=[]
    names=display_names()
    # No substitutes for a missing current price or a broken adjustment chain.
    for j,s in enumerate(meta['symbols']):
        info={}
        c=a['close'][-21:,j]
        f=a['factor'][-21:,j]
        if np.isfinite(c[-1]) and c[-1]>0 and not a['halt'][-1,j]:
            info['close']=number(c[-1],2)
            amounts=a['amount'][-20:,j]
            info['amount20']=number(amounts.mean(dtype=float),2)
            for n in (5,20):
                if np.all(f[-n-1:]>0) and np.all(c[-n-1:]>0):
                    prices=c[-n-1:]*f[-n-1:]/f[-1]
                    info[f'change{n}']=number(prices[-1]/prices[0]-1,6)
                    if n==20:
                        high=a['high'][-20:,j]*f[-20:]/f[-1]
                        low=a['low'][-20:,j]*f[-20:]/f[-1]
                        tr=np.maximum(high,prices[:-1])-np.minimum(low,prices[:-1])
                        info['atr_pct']=number(tr.mean()/prices[-1],6)
        rows.append(dict(symbol=s,name=names.get(s),scores=dict.fromkeys('ABCD'),**info))
    return dict(rows=rows,states=dict.fromkeys('ABCD','inactive'))

def today(run,route,include_market):
    return dict(**run.header(),market=quotes(run.release['release_id']) if include_market else None,
        route=route,state='inactive',cards=[],budget=None,
        weather=dict(light='YELLOW',ceiling=0,message='暂无已发布的股票天气或仓位信号，状态占位不代表行情判断。'),
        briefing=dict(mode='unavailable',text='旧股票路线已归档，暂无有效股票推荐。',sources=[]))

def stock(run,symbol,adjust):
    meta,a=panel(run.release['release_id'])
    try:
        j=meta['symbols'].index(symbol)
    except ValueError:
        raise HTTPException(404,'全量快照无此证券') from None
    ids=np.flatnonzero(np.isfinite(a['close'][:,j]) & (a['close'][:,j]>0))
    if not len(ids):
        raise HTTPException(404,'该证券在本区间没有可核行情')
    anchor=a['factor'][ids[-1],j]
    events=[]
    for i,entries in meta['actions'].items():
        e=entries.get(symbol)
        if e and (e['dividend'] or e['bonus']):
            events.append(dict(date=meta['days'][int(i)],cash_per_share=e['dividend'],bonus_per_share=e['bonus'],
                               verified=bool(a['factor'][int(i),j]>0 and not e.get('unverified',False))))
    marked={e['date'] for e in events}
    bars=[]
    history=[]
    for i in ids:
        d=meta['days'][i]
        ratio=1 if adjust=='raw' else (float(a['factor'][i,j])/anchor if anchor>0 else np.nan)
        ohlc={k:number(float(a['op' if k=='open' else k][i,j])*ratio) if ratio>0 else None
              for k in ('open','high','low','close')}
        bars.append(dict(date=d,volume=number(a['volumes'][j,i]),amount=number(a['amount'][i,j],2),
                         event=d in marked,**ohlc))
        history.append(dict(date=d,scores={r:number(v,8) for r,v in zip('ABCD',a['archive'][j,i])}))
    head=run.header()
    if bars[-1]['date']!=run.day:
        head['warnings']=[*head['warnings'],'末根行情 '+bars[-1]['date']+'，不能作为当天可交易价格。']
    if adjust=='qfq' and any(q['close'] is None for q in bars):
        head['warnings']=[*head['warnings'],'未核复权区间留空，可切原价查看。']
    return dict(**head,symbol=symbol,name=display_names().get(symbol),adjust=adjust,
                candles=bars,history=history,events=sorted(events,key=lambda x:x['date']))
