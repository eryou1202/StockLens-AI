"""Full price identities plus source-by-source re-derivation, no old snapshot writes."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from collections import defaultdict
import json,sqlite3,sys
import numpy as np
import pyarrow as pa
from ..exam import certify as c,data
from ..b_cost_ablation.variants import bind
from .build import guard,OUTPUT,PARENT,read,save,digest,CERT,REG,BASE


def fingerprint(x):
    return c.digest(json.dumps(x,sort_keys=True,allow_nan=False).encode())


def inputs(path):
    guard()
    base=read(path/"parent.json")
    for src,sha in ((PARENT/"state.sqlite",base["state"]),(path/"full/state.sqlite",base["state"]),
                    (CERT,base["cert"]),(PARENT/"harvest_audit.json",base["audit"]),
                    (path/"qualification/reference.json",base["reference"]),(path/"registration.json",REG)):
        if digest(src)!=sha:
            raise ValueError(src)
    db=sqlite3.connect((path/"full/state.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True)
    db.row_factory=sqlite3.Row
    tasks=[dict(r) for r in db.execute("select * from tasks order by id")]
    shards=[dict(r) for r in db.execute("select * from shards where status='ok' order by task,source")]
    db.close()
    ref=c.reference("full")
    old=read(CERT)["inputs"]
    if fingerprint([tasks,shards])!=old["manifest"] or fingerprint(ref)!=old["reference"]:
        raise ValueError("上游清单不一致")
    return tasks,shards,ref


def normalize(path):
    pa.set_cpu_count(1)
    p=bind(data.load,BASE=path)("full")
    work=path/"derived"
    work.mkdir()
    for name,v in vars(p).items():
        if isinstance(v,np.ndarray):
            np.save(work/(name+".npy"),v)
    if p.sector:
        raise ValueError("静态行业不得参与")
    save(work/"market.json",dict(symbols=p.symbols,days=p.days,quality=p.quality,
        actions={int(t):{s:asdict(e) for s,e in es.items()} for t,es in p.actions.items()},
        index={s:v.tolist() for s,v in p.index.items()},index_open={s:v.tolist() for s,v in p.index_open.items()}))
    return {f.name:digest(f) for f in work.iterdir()}


def verify(path):
    tasks,shards,ref=inputs(path)
    if "cdr.html " not in ref["master_source"]:
        raise ValueError("母表不一致")
    absent=[]
    with ThreadPoolExecutor(1) as executor:
        market=executor.submit(normalize,path)
        counts,raw=c.verify_sources(path/"full",tasks,shards,["689009.SH"],absent,raw_root=PARENT)
        if raw!=read(CERT)["inputs"]["raw"]:
            raise ValueError("原件变化")
        print("底层原件逐一重放一致",flush=True)
        files=market.result()
    save(path/"verified.json",dict(counts=counts,raw=raw,unpriced=absent,files=files,
                                  audit=digest(path/"full/harvest_audit.json")))
    print("已核验派生行情",flush=True)


def load(path):
    v=read(path/"verified.json")
    work=path/"derived"
    if digest(path/"full/harvest_audit.json")!=v["audit"]:
        raise ValueError("审计变化")
    p=data.Market.__new__(data.Market)
    meta=read(work/"market.json")
    p.days=meta["days"]
    p.symbols=meta["symbols"]
    p.quality=meta["quality"]
    p.sector={}
    p.ids={s:j for j,s in enumerate(p.symbols)}
    p.actions=defaultdict(dict,{int(t):{s:data.Action(**e) for s,e in record.items()} for t,record in meta["actions"].items()})
    for k in ("index","index_open"):
        setattr(p,k,{s:np.array(x) for s,x in meta[k].items()})
    for name,h in v["files"].items():
        if digest(work/name)!=h:
            raise ValueError(name)
        if name.endswith(".npy"):
            setattr(p,name[:-4],np.load(work/name,mmap_mode="c"))
    return p


if __name__=="__main__":
    verify(OUTPUT/sys.argv[1])
