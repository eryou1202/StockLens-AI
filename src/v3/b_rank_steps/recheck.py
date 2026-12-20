"""Replay the two endpoint seeds and main in each cell, without sharing quotes."""
from collections import Counter
import json,sys
import numpy as np
from .protocol import OLD,read,save,folder
from .schedule import schedule,periods
from .engine import run
from .proof import load


def verify(path):
    a=load(path)
    p=a.p
    dates={d:i for i,d in enumerate(p.days)}
    scores=np.load(OLD/"scores.npy",mmap_mode="r")
    rows={}
    for key in read(path/"summary.json")["cells"]:
        if key.startswith("S1avg"):continue
        result=read(path/(key+".json"))
        arm,scope=key.split("_")
        plans=[(lo,hi,schedule(a,scores,arm,lo,hi)) for lo,hi in periods(p,scores,scope)]
        nav={}
        gaps=Counter()
        for ref in (result["main"],result["paths"][0],result["paths"][-1]):
            seed=ref["seed"]
            r,x,parts=run(p,plans,arm.startswith("S1"),seed,{},nav,trace=seed is None)
            if seed is None:
                main=x
                for tr in r["trades"]:
                    if tr["side"]!="buy":continue
                    t=dates[tr["day"]]
                    if tr["born"]!=t:raise ArithmeticError(tr)
                    if tr["status"]=="gap":
                        q=p.quote(t,tr["symbol"])
                        price=(q.op*10010+5000)//10000
                        gaps["day_limit" if price>round(q.ref*1.04) else "original_ceiling_only"]+=1
            else:
                if abs(np.abs(x-main).mean()-ref["gap"])>1e-12:raise ArithmeticError(key)
            for k,v in r.items():
                if k not in ("daily","trades","holding_details") and v!=ref[k]:
                    raise ValueError((key,k))
            if list(map(list,r["holding_details"]))!=ref["holding_details"]:raise ValueError(key)
            if seed is None and (r["daily"]!=ref["daily"] or r["trades"]!=ref["trades"]):
                raise ValueError(key+"流水")
        rows[key]=dict(replayed=[None,310000,310199],gap=gaps)
    save(path/"clock_check.json",rows)


if __name__=="__main__":
    verify(folder(sys.argv[1]))
