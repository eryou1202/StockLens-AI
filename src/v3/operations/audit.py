"""Versioned daily files. No locks or writes in the research archives."""
import gzip
import json
import hashlib
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import os
import re
import tempfile

from .engine import tape, replay, SCENARIOS
from ..api.release import DATA

ROOT=DATA.parent/'v4_operations'/'replays'


def stats(rows,base):
    peak=base
    dd=0
    for x in rows:
        peak=max(peak,x['nav'])
        dd=max(dd,(peak-x['nav'])/peak)
    fills=[f for x in rows for f in x['fills']]
    return dict(start=rows[0]['date'],end=rows[-1]['date'],net=rows[-1]['nav']/base-1,mdd=dd,
        fills=len(fills),blocked=sum(len(x['failed']) for x in rows),
        penalty=sum(x['penalty'] for x in rows),fees=sum(f['commission']+f['slippage'] for f in fills),
        error=max(x['ledger_error_fen'] for x in rows))


def summarize(rows):
    def period(lo,hi):
        i=next(j for j,x in enumerate(rows) if x['date']>=lo)
        return stats([x for x in rows[i:] if x['date']<=hi],rows[i-1]['nav'] if i else 20000000)
    years=sorted({x['date'][:4] for x in rows})
    return dict(years={y:period(y,y+'-12-31') for y in years},walk=period('2022','2025-12-31'),
        all=period('2018','2026-12-31'),pandemic=period('2020-01','2020-04-30'))


def encode(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()


def build():
    t=tape()
    name=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder=ROOT/name
    folder.mkdir(parents=True)
    manifest=dict(release=t.rid,run=name,days=t.days,results={},files={},
        rule='20 万元，万三最低 5 元，每侧 10 bp。高开相对当日除权参考价严格超过 1.5% 跳过。复杂度每笔 5 元另加近 20 交易日内每笔先前成交 1 元，含当日先前成交。')
    report=['# V4.1 逐日执行复盘','',manifest['rule'],'',
            '严格组逐日与冻结净值逐分比较。延迟组延后一次开盘，阻滞组不当天追单。B0、B1 保留原季初与卖后补单，其他组季末定量、下一交易日卖、再下一交易日买。2026 至 12 月 17 日。','']
    for k in t.paths:
        result=manifest['results'][k]={}
        for case in SCENARIOS:
            rows=replay(k,case)
            result[case]=summarize(rows)
            file=k+'_'+case+'.json.gz'
            raw=gzip.compress(encode(rows),compresslevel=3,mtime=0)
            (folder/file).write_bytes(raw)
            manifest['files'][file]=hashlib.sha256(raw).hexdigest()
        report.extend(['## '+k,'','每格为净收益 / 最大回撤 · 成交笔数 · 滑点佣金与惩罚合计元。','',
                       '|期间|'+'|'.join(result)+'|','|---|'+'---:|'*len(result)])
        for period in ['walk','all',*result[SCENARIOS[0]]['years']]:
            metrics=[r[period] if period in r else r['years'][period] for r in result.values()]
            report.append('|'+period+'|'+'|'.join(f"{a['net']:.2%} / {a['mdd']:.2%} · {a['fills']} · {(a['fees']+a['penalty'])/100:.2f}" for a in metrics)+'|')
        report.append('')
        print(k,'0 fen',flush=True)
    (folder/'acceptance.md').write_text('\n'.join(report),encoding='utf8')
    data=encode(manifest)
    (folder/'summary.json').write_bytes(data)
    with tempfile.NamedTemporaryFile(dir=ROOT,delete=False) as temp:
        temp.write(encode(dict(run=name,sha=hashlib.sha256(data).hexdigest())))
    os.replace(temp.name,ROOT/'current.json')
    print(folder)


def current():
    ptr=json.loads((ROOT/'current.json').read_bytes())
    if not re.fullmatch(r'\d{8}_\d{6}_\d{6}', ptr['run']):
        raise ValueError('复盘指针错误')
    raw=(ROOT/ptr['run']/'summary.json').read_bytes()
    m=json.loads(raw)
    if hashlib.sha256(raw).hexdigest()!=ptr['sha'] or m['run']!=ptr['run'] or m['release']!=tape().rid:
        raise ValueError('复盘批次不匹配')
    return m


@lru_cache(maxsize=3)
def series(run,name,sha):
    raw=(ROOT/run/name).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha:
        raise ValueError('复盘凭证错误')
    return json.loads(gzip.decompress(raw))
