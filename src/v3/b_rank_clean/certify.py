"""Certify a derived full run using the unchanged production gate."""
import sys
from dataclasses import asdict
import numpy as np
from ..exam import certify as c,pit
from ..halt_evidence import load as halts,reconcile_events
from ..holding_evidence import check,_install_verified
from ..b_cost_ablation import snapshot as ss
from ..b_cost_ablation.variants import bind
from .verify import load,inputs,fingerprint
from .build import BASE,PARENT,OUTPUT,CERT,read,save,digest
from .evidence import repair,custody,notices,replay_prefix


def certify(source,dest=None):
    path=source
    followup=dest is not None
    dest=dest or source
    tasks,shards,ref=inputs(path)
    p=load(path)
    v=read(path/"verified.json")
    parent=read(CERT)["inputs"]
    check(v["raw"]==parent["raw"],"原价证据")
    scoped,excluded=c.separate_non_equity(p,ref,tasks)
    check(list(excluded)==["689009.SH"],"CDR")
    pit.attach(p,BASE/"pit_meta")
    hits,hashes=halts(PARENT,ref)
    check(p.quality["pit_meta"]==parent["pit_meta"] and hashes==parent["suspension_sources"],"PIT")
    scope=c.apply_scope(p,ref,hits)
    old=_install_verified(PARENT,p,ref,v["raw"])
    for s,d in old["halts"]:
        hits.setdefault((s,d),"holding_evidence/"+s[:6]+"_stop+resume")
    scope["halted_without_bar"]+=old["additional_halts"]
    docs=notices(path,followup)
    action=repair(p,tasks,shards,followup)
    stops,frozen=custody(p,ref)
    for r in stops:
        for d in r["days"]:
            hits.setdefault((r["symbol"],d),r["document"])
        scope["halted_without_bar"]+=r["added"]
    proof=dict(documents=docs,actions=action,halts=stops,terminal=frozen,inherited=old)
    prefix=replay_prefix(p,tasks,shards,v["unpriced"])
    check(not prefix["changed_rows"] and not prefix["changed_shards"],"截断变化")
    cov=c.coverage(p,ref,scoped)
    counts=v["counts"].copy()
    cov.update(lifecycle_review=scope,out_of_scope_cdr=excluded,
               event_review=reconcile_events(counts,v["unpriced"],ref,hits))
    indices={s:bool(all(np.all(np.isfinite(v)&(v>0)) for v in (p.index[s],p.index_open[s]))) for s in c.INDICES}
    agreement=counts["agree"]/counts["overlap"] if counts.get("overlap") else None
    observed=np.isfinite(p.close)
    bad=int((observed&~(np.isfinite(p.factor)&(p.factor>0))).sum())
    missing=int((observed&~(p.unlimited|(np.isfinite(p.lower)&np.isfinite(p.upper)
                                        &(p.lower>0)&(p.upper>p.lower)))).sum())
    period=bool([ref["start"],ref["end"]]==read(path/"full/harvest_audit.json")["shard_range"]
                and ref["start"]<=p.days[0]<=p.days[-1]<=ref["end"])
    key=dict(prices_events=p.quality["hash"],audit=v["audit"],raw=v["raw"],
             manifest=fingerprint([tasks,shards]),reference=fingerprint(ref),pit_meta=p.quality["pit_meta"],
             suspension_sources=hashes,holding_evidence=fingerprint(proof),verification=digest(path/"verified.json"),
             domain={k:c.digest(getattr(p,k).tobytes()) for k in ("factor","ref","halt","st","exit_only")},
             actions=fingerprint({int(t):{s:asdict(a) for s,a in z.items()} for t,z in p.actions.items()}))
    result=dict(schema=1,dataset="full",inputs=key,snapshot_sha256=fingerprint(key),coverage=cov,
                indices=indices,source_counts=counts,raw_agreement=agreement,quarantined_factor_rows=bad,
                missing_limit_rows=missing,holdings="逐日逐路径另核，原分片核验计数不回写",
                **c.classify("full",cov,indices,counts,agreement,bad,missing,period))
    print(result["status"],result["snapshot_sha256"],result["research_blockers"],flush=True)
    check(result["status"]=="research_tier1" and not result["research_blockers"],"认证")
    save(dest/"evidence.json",proof)
    save(dest/"prefix.json",prefix)
    save(dest/"qualification/full.json",result)
    return p,result


def stage(path,source=None):
    p,result=certify(path) if source is None else certify(source,path)
    cache=path/"panel"
    a=ss.Panel(p)
    cache.mkdir()
    for key in ss.FIELDS:
        np.save(cache/(key+".npy"),getattr(p,key))
    for key in ("mask","atr","ret","sell","mat","valid","raw"):
        np.save(cache/(key+".npy"),getattr(a,key))
    np.save(cache/"x.npy",a.x[:,:,:6])
    save(cache/"market.json",dict(days=p.days,symbols=p.symbols,sector=p.sector.periods,terminal=p.terminal_evidence,
         actions={int(t):{s:asdict(e) for s,e in es.items()} for t,es in p.actions.items()},
         index=p.index["000300.SH"].tolist(),opening=p.index_open["000300.SH"].tolist()))
    save(cache/"manifest.json",dict(snapshot=result["snapshot_sha256"],certificate=digest(path/"qualification/full.json"),
         files={v.name:digest(v) for v in cache.iterdir()}))


def restore(path):
    cert=path/"qualification/full.json"
    pin=read(cert)["snapshot_sha256"]
    check(pin==fingerprint(read(cert)["inputs"]) and pin==read(path/"panel/manifest.json")["snapshot"],"身份")
    return bind(ss.restore,CERT=cert,PIN=pin,CACHE=path/"panel",identity=bind(ss.identity,PIN=pin))()


if __name__=="__main__":
    stage(OUTPUT/sys.argv[1])
