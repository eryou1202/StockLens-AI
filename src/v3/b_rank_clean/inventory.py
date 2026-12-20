"""Review every suspect event. A pattern is never sufficient to release a factor."""
import sys
from collections import Counter
import numpy as np
from .build import OUTPUT,read,save
from .verify import inputs
from .evidence import sources,raw


def inventory(dest):
    root=OUTPUT/read(dest/"lineage.json")["source"]
    tasks,shards,_=inputs(root)
    stock,by_id=sources(tasks,shards)
    audit=read(root/"full/harvest_audit.json")
    proof=read(dest/"evidence.json")
    resolved={(s,r["day"]):r["document"] for s,z in proof["actions"].items() for r in z["proofs"]}
    meta=read(root/"derived/market.json")
    dates={d:t for t,d in enumerate(meta["days"])}
    ids={s:j for j,s in enumerate(meta["symbols"])}
    close=np.load(root/"derived/close.npy",mmap_mode="r")
    base=np.load(root/"derived/ref.npy",mmap_mode="r")
    cases=[]
    for s,d,ex,agree in audit["check_events"]:
        t,j=dates[d],ids[s]
        r=meta["actions"].get(str(t),{}).get(s,{})
        task=next(q for q in stock[s] if q["start"]<=d<=q["end"])["id"]
        tbl=raw(task,by_id)
        z={r["date"]:r["divisor"] for r in tbl.get("sina_factor",[])}
        prev=np.flatnonzero(np.isfinite(close[:t,j]))
        day=meta["days"][prev[-1]] if prev.size else None
        older=[k for k in z if day and k<=day]
        price=float(close[prev[-1],j]) if prev.size else None
        orig=float(base[t,j]) if np.isfinite(base[t,j]) else None
        step=price*z[d]/z[max(older)] if older and d in z else None
        # A smaller aggregate distribution would raise the reference price.
        # Even a perfect directional fit does not establish the payable amount.
        tag="other_or_no_step"
        if step is not None and orig and price:
            tag="higher_reference" if orig+.01001<step<price else "other_step"
        doc=resolved.get((s,d))
        status="verified_notice" if doc else "inherited" if s in proof["inherited"]["events"] else "pending"
        cases.append(dict(symbol=s,date=d,task=task,source_sha={r["source"]:r["sha"] for r in by_id[task]},
            ex_check=ex,agreement=agree,holder=r,close_before=price,reference_before=orig,
            independent=step,pattern=tag,document=doc,status=status))
    if sum(x["ex_check"] is False for x in cases)!=read(root/"verified.json")["counts"]["ex_review"]:
        raise ArithmeticError("原审计件数不符")
    failed=[x for x in cases if x["ex_check"] is False]
    save(dest/"event_inventory.json",dict(cases=cases,review=len(failed),
        patterns=Counter(x["pattern"] for x in failed),status=Counter(x["status"] for x in cases),
        review_status=Counter(x["status"] for x in failed),
        bonus=sum(bool(x["holder"].get("bonus")) for x in failed),
        bonus_30_80=sum(.3<=x["holder"].get("bonus",0)<=.8 for x in failed)))


if __name__=="__main__":
    inventory(OUTPUT/sys.argv[1])
