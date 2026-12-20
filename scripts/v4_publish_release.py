"""Publish a read-only V4 release. No collector connection, no model execution."""
from pathlib import Path
from datetime import datetime
import hashlib,json,sys
import numpy as np
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/v3_research'
sys.path.insert(0,str(ROOT))
from src.v3.api.release import CLEAN,ARCHIVE,PREVIOUS,STAGE3,BASE,PIN,sha
P=CLEAN/'panel'

def read(p):
    return json.loads(p.read_bytes())

def need(expr,what):
    if not expr:
        raise ValueError(what)

def publish():
    release=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder=BASE/release
    folder.mkdir(parents=True,exist_ok=False)
    print('Preparing',release,flush=True)
    cert=read(CLEAN/'qualification/full.json')
    manifest=read(P/'manifest.json')
    need(PIN==manifest['snapshot']==cert['snapshot_sha256']==hashlib.sha256(json.dumps(cert['inputs'],sort_keys=True,allow_nan=False).encode()).hexdigest(),'certificate')
    need(not cert['research_blockers'] and cert['status']=='research_tier1','Tier1')
    need(sha(CLEAN/'qualification/full.json')==manifest['certificate'],'certificate hash')
    need(sha(P/'manifest.json')==read(CLEAN/'summary.json')['panel'],'panel manifest')
    required=['close','op','high','low','factor','amount','halt']
    for name in [k+'.npy' for k in required]+['market.json']:
        need(sha(P/name)==manifest['files'][name],name)
    market=read(P/'market.json')
    days=market['days']
    syms=market['symbols']
    n=len(syms)
    shape=(len(days),n)
    need(len(set(days))==len(days) and len(set(syms))==n,'non-unique keys')
    parent=DATA/'b_rank_clean_snapshot'/read(CLEAN/'lineage.json')['source']/'full'
    audit=parent/'harvest_audit.json'
    need(sha(audit)==cert['inputs']['audit'],'audit')
    need(sha(DATA/'pit_meta/pit_manifest.json')==cert['inputs']['pit_meta']['manifest_sha256'],'PIT')
    fin=DATA/'pit_financials/financials_audit.json'
    lab=read(ARCHIVE/'tournament.json')
    need(lab['quality']['last']==days[-1] and lab['quality']['dataset']=='full','lab')
    need(sha(ARCHIVE/'scores.parquet')==lab['checks']['scores']['sha256'],'old research scores')
    for study in [PREVIOUS,STAGE3]:
        for k,h in read(study/'manifest.json').items():
            need(sha(study/k)==h,k)
        need(read(study/'summary.json')['last']==days[-1],'ETF end')
    need(read(STAGE3/'registration.json')['inputs']['snapshot']==PIN,'breadth snapshot')
    print('Verified',shape,flush=True)
    # Index original archived score histories separately. They are never current recommendations.
    symbol={k:j for j,k in enumerate(syms)}
    dates={k:j for j,k in enumerate(days)}
    scores=np.full((n,len(days),4),np.nan,dtype='f4')
    f=pq.ParquetFile(ARCHIVE/'scores.parquet')
    seen=set()
    for i in range(f.num_row_groups):
        table=f.read_row_group(i,columns=['date','symbol','route','score'])
        d=table['date'][0].as_py()
        route=table['route'][0].as_py()
        need((d,route) not in seen and len(table)==n and table['date'][-1].as_py()==d and table['route'][-1].as_py()==route,'score layout')
        seen.add((d,route))
        if i==0:
            import pyarrow as pa
            order=pa.array(syms)
        need(table['symbol'].combine_chunks().equals(order),'score symbols')
        scores[:,dates[d],'ABCD'.index(route)]=table['score'].to_numpy()
    need(len(seen)==len(days)*4,'score dates')
    np.save(folder/'archive.npy',scores)
    del scores
    close=np.load(P/'close.npy',mmap_mode='r')
    volumes=np.full((n,len(days)),np.nan)
    for ix,path in enumerate((parent/'canonical').glob('*.parquet')):
        if not path.stem.isdigit():
            continue
        tab=pq.ParquetFile(path).read(columns=['symbol','date','close','volume'],use_threads=False)
        if not len(tab):
            continue
        j=symbol.get(tab['symbol'][0].as_py())
        if j is None:
            continue
        need(tab['symbol'][-1].as_py()==syms[j],'volume symbol')
        ids=np.array([dates.get(d,-1) for d in tab['date'].to_pylist()])
        v=tab['volume'].to_numpy()
        ok=(ids>=0)&(v>=0)&np.isclose(close[ids,j],tab['close'].to_numpy(),atol=.00001)
        volumes[j,ids[ok]]=v[ok]
        if ix%10000==0:
            print('volume',ix,flush=True)
    np.save(folder/'volumes.npy',volumes)
    source=read(audit)
    checks={name:sha(folder/name) for name in ['archive.npy','volumes.npy']}
    def pin(p):
        return {'path':p.relative_to(DATA).as_posix(),'sha256':sha(p)}
    meta=dict(release_id=release,as_of=days[-1],stocks=n,sessions=len(days),first=days[0],status=cert['status'],
        snapshot=PIN,coverage=cert['coverage']['total'],final_blockers=cert['final_blockers'],
        volume_count=int(np.isfinite(volumes).sum()),files=checks,
        panel=pin(P/'manifest.json'),certificate=pin(CLEAN/'qualification/full.json'),audit=pin(audit),
        sources=source['sources'],pit=pin(DATA/'pit_meta/pit_manifest.json'),industry=pin(DATA/'pit_meta/industry_audit.json'),
        st=pin(DATA/'pit_meta/st_audit.json'),financials=pin(fin),financial_end=read(fin)['end'],
        financial_symbols=read(fin)['source_symbols'],ledger={'storage':'browser_local','key':'sl3.private.v1'},
        archive_id=ARCHIVE.name,archive_snapshot=lab['quality']['snapshot_sha256'],archive_status=lab['quality']['run_status'],
        lab_files={file.name:sha(file) for file in [ARCHIVE/'tournament.json',*ARCHIVE.glob('5_*.json')]},
        etf=[pin(study/'manifest.json') for study in [PREVIOUS,STAGE3]],etf_signal=read(STAGE3/'diagnostics.json')['checks']['global_base_Regime_3Gear']['log'][-1]['day'],
        stock_signal=None,stock_backtest=lab['quality']['last'],etf_backtest=read(STAGE3/'summary.json')['last'])
    file=folder/'release.json'
    file.write_text(json.dumps(meta,ensure_ascii=False,indent=2),'utf8')
    staging=folder/'pointer.json'
    staging.write_text(json.dumps(dict(release_id=release,sha256=sha(file))),'utf8')
    staging.replace(BASE/'current.json')
    print('Published',release,meta['volume_count'])

if __name__=='__main__':
    publish()
