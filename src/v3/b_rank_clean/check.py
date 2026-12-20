"""Compare complete main paths and endpoint controls with uninstrumented rotation."""
import sys
from collections import defaultdict,Counter
import numpy as np
from ..b_rank_validation.rotation import schedule,run_path
from .build import OUTPUT,OLD,read,save,digest
from .certify import restore
from .verify import inputs


def check(dest):
    root=OUTPUT/read(dest/"lineage.json")["source"]
    inputs(root)
    if digest(dest/"registration.json")!=digest(OLD/"registration.json"):
        raise ValueError("registration")
    a=restore(dest)
    p=a.p
    scores=np.load(dest/"scores.npy",mmap_mode="r")
    fitted=[(int(np.flatnonzero(np.isfinite(scores).any(axis=1))[0])+1,len(p.days)-1)]
    common=[(p.days.index(s),p.days.index(e)) for s,e in read(dest/"registration.json")["common"]]
    summary=read(dest/"summary.json")
    if digest(dest/"scores.npy")!=summary["fitted_scores"]:
        raise ValueError("scores")
    cross={}
    trace=defaultdict(list)
    truth=read(dest/"prefix.json")["examples"]
    failures=defaultdict(Counter)
    for key,data in summary["cells"].items():
        arm,scope=key.split("_")
        plans=schedule(a,scores,common if scope=="common" else fitted,arm)
        quotes={}
        nav={}
        record=read(dest/(key+".json"))
        checks=[]
        for orig in [record["main"],record["paths"][0],record["paths"][-1]]:
            row,opened=run_path(p,plans,orig["seed"],quotes,nav)
            if orig["seed"] is None:
                main=opened
            else:
                row["gap"]=float(np.mean(abs(opened-main)))
            # JSON converts tuples to lists.
            row["holding_details"]=list(map(list,row["holding_details"]))
            if row!={k:v for k,v in orig.items() if k!="trace"}:
                raise ArithmeticError(key)
            checks.append(orig["seed"])
        cross[key]=checks
        for row in [record["main"]]+record["paths"]:
            if row["ledger_error_fen"]:
                raise ArithmeticError("分账")
            for d,s,error in row["holding_details"]:
                trace[s].append(d)
                failures[s][error]+=1
    old=read(OLD/"previous_controls.json")["symbols"]
    scope=sorted(set(old)|set(trace)|{"002143.SZ","600998.SH"})
    names={}
    for s in scope:
        days=sorted(set(trace[s]))
        names[s]=dict(first=days[:1],last=days[-1:],days=len(days),errors=failures[s])
        if s in truth:
            start=old[s]["start"]
            end=old[s]["last"]
            k=p.ids[s]
            times=[t for t,d in enumerate(p.days) if start<=d<=end and p.close[t,k]>0]
            if not times or not np.all(p.factor[times,k]>0):
                raise ArithmeticError(s+"年初")
            names[s].update(old_interval=[start,end],old_interval_proven=len(times))
    save(dest/"validation.json",dict(uninstrumented=cross,affected=names,
        parent=digest(root/"parent.json"),summary=digest(dest/"summary.json"),
        terminal=p.terminal_evidence,book_error_fen=0))


if __name__=="__main__":
    check(OUTPUT/sys.argv[1])
