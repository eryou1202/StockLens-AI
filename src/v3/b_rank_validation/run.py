"""One invocation, eight cells. Preserves failed random paths and every rejection."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import sys
import numpy as np
from .protocol import folder,read,save,digest
from .rotation import schedule,run_path
from ..exam.placebo import SEEDS
from ..b_cost_ablation.snapshot import restore
from ..b_cost_ablation.evaluation import holm


def setup(name):
    global path,a,scores
    path=folder(name)
    summary=read(path/"signal_attribution.json")
    if summary["registration"]!=digest(path/"registration.json") or summary["score_hash"]!=digest(path/"scores.npy"):
        raise ValueError("信号审计异常")
    scores=np.load(path/"scores.npy",mmap_mode="r")
    a=restore()


def job(key):
    arm,scope=key.split("_")
    p=a.p
    periods=[(int(np.flatnonzero(np.isfinite(scores).any(axis=1))[0])+1,len(p.days)-1)]
    if scope=="common":
        periods=[(p.days.index(lo),p.days.index(hi)) for lo,hi in read(path/"registration.json")["common"]]
    plans=schedule(a,scores,periods,arm)
    quotes={}
    nav={}
    main,exposure=run_path(p,plans,quotes=quotes,real_nav=nav)
    print(key,main["fills"],main["holding_errors"],flush=True)
    trials=[]
    for seed in SEEDS:
        row,opened=run_path(p,plans,seed,quotes,nav)
        row["gap"]=float(np.mean(abs(opened-exposure)))
        trials.append(row)
        if seed%50==49:
            print(key,seed-SEEDS[0]+1,flush=True)
    dist=np.array([r["net"] for r in trials])
    rate=sum(r["exact"] for r in trials)/max(1,sum(r["planned"] for r in trials))
    gap=float(np.mean([r["gap"] for r in trials]))
    bad=sum(bool(r["holding_errors"]) for r in trials)
    good_ge=sum(not r["holding_errors"] and r["net"]>=main["net"] for r in trials)
    reasons=[]
    for condition,msg in ((rate<.95,"匹配不足"),(gap>.05,"敞口偏离"),(bad>0,"随机核价"),(main["holding_errors"],"主账核价")):
        if condition:
            reasons.append(msg)
    audit=dict(seeds=len(trials),matched=rate,exposure_gap=gap,median=np.median(dist),
               percentile=np.mean(dist<main["net"]),difference=main["net"]-np.median(dist),
               p=(1+int((dist>=main["net"]).sum()))/201,valid=not reasons,reasons=reasons,
               p_bounds_random_only=[(1+good_ge)/201,(1+good_ge+bad)/201],bad_paths=bad,
               ledger_error_fen=max(r["ledger_error_fen"] for r in trials),
               book_days=sum(r["checks"]["book_days"] for r in trials),
               affected=Counter(s for r in trials for d,s,e in r["holding_details"]))
    save(path/(key+".json"),dict(main=main,control=audit,paths=trials))
    return key,dict(main=main,control=audit)


def run(name):
    dest=folder(name)
    # Launch long staggered cells first. Results are always presented in registered order.
    with ProcessPoolExecutor(4,initializer=setup,initargs=(name,)) as pool:
        cells=dict(pool.map(job,[r+"_"+s for r in ("R2","R1","R4","R3") for s in ("fitted","common")]))
    for scope in ("fitted","common"):
        family={k:v["control"]["p"] for k,v in cells.items() if k.endswith(scope)}
        for k,v in holm(family).items():
            cells[k]["control"]["holm_p"]=v
    save(dest/"placebo_audit.json",dict(previous=read(dest/"previous_controls.json"),
        cells={k:r["control"] for k,r in cells.items()}))
    save(dest/"summary.json",dict(protocol=read(dest/"registration.json"),signal=digest(dest/"signal_attribution.json"),
        cells=cells,code={p.name:digest(p) for p in __import__("pathlib").Path(__file__).parent.glob("*.py")}))


if __name__=="__main__":
    run(sys.argv[1])
