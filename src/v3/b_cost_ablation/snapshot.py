"""Verify the current certificate with production checks before staging the experiment."""
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from types import SimpleNamespace

import numpy as np

from ..exam import certify
from ..exam.data import BASE, Market, Action, load
from ..exam.pit import Sectors
from ..routes.panel import Panel

PIN="049485a2c765d8cf91b4bec106a441ad4550026f183fc08b74bf73de69d49dad"
PIT=BASE/"pit_meta"
ROOT=BASE/"b_cost_ablation"
CACHE=ROOT/"verified_panel"
CERT=PIT/"qualification/full.json"
ARCHIVE=PIT/"runs/20261219_212934_006546"
FIELDS="close op high low ref lower upper amount halt exit_only st unlimited adv factor".split()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path,obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,default=lambda v:v.item(),separators=(",",":"))


def identity(cert):
    if cert["snapshot_sha256"]!=PIN or cert["status"]!="research_tier1" or cert["research_blockers"]:
        raise ValueError("数据凭证或快照不符")


def prepare():
    import pyarrow as pa
    pa.set_cpu_count(1)
    identity(read(CERT))
    print("载入并逐件重放原始证据",flush=True)
    p=load("full")
    cert=certify.consume(p,pit_meta_dir=PIT)
    identity(cert)
    print("认证通过，构建原版 Panel",flush=True)
    a=Panel(p)
    CACHE.mkdir(parents=True,exist_ok=False)
    for key in FIELDS:
        np.save(CACHE/(key+".npy"),getattr(p,key))
    for key in ("mask","atr","ret","sell","mat","valid","raw"):
        np.save(CACHE/(key+".npy"),getattr(a,key))
    np.save(CACHE/"x.npy",a.x[:,:,:6])
    meta=dict(days=p.days,symbols=p.symbols,sector=p.sector.periods,terminal=p.terminal_evidence,
              actions={int(t):{s:asdict(e) for s,e in es.items()} for t,es in p.actions.items()},
              index=p.index["000300.SH"].tolist(),opening=p.index_open["000300.SH"].tolist())
    save(CACHE/"market.json",meta)
    save(CACHE/"manifest.json",dict(snapshot=PIN,certificate=digest(CERT),
         files={v.name:digest(v) for v in CACHE.iterdir()}))
    print("已固化实验输入",flush=True)


def restore():
    m=read(CACHE/"manifest.json")
    identity(read(CERT))
    if m["snapshot"]!=PIN or m["certificate"]!=digest(CERT):
        raise ValueError("凭证变化")
    for k,h in m["files"].items():
        if digest(CACHE/k)!=h:
            raise ValueError(k)
    meta=read(CACHE/"market.json")
    p=Market.__new__(Market)
    p.days=meta["days"]
    p.symbols=meta["symbols"]
    p.ids={s:i for i,s in enumerate(p.symbols)}
    p.index={"000300.SH":np.array(meta["index"])}
    p.index_open={"000300.SH":np.array(meta["opening"])}
    p.terminal_evidence=meta["terminal"]
    p.sector=Sectors({s:list(map(tuple,v)) for s,v in meta["sector"].items()},len(p.days))
    p.actions=defaultdict(dict,{int(t):{s:Action(**e) for s,e in es.items()} for t,es in meta["actions"].items()})
    a=Panel.__new__(Panel)
    a.p=p
    a.sector_start=p.sector.first
    # Only the native and fixed branches are used. Fixed allocation's dict literal also reads weather.
    a.weather=np.zeros(len(p.days))
    for k in m["files"]:
        if k.endswith(".npy"):
            setattr(p if k[:-4] in FIELDS else a,k[:-4],np.load(CACHE/k,mmap_mode="r"))
    return a


if __name__=="__main__":
    prepare()
