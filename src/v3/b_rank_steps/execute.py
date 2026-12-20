"""Complete paired trials. Worker-local quote caches never enter membership."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from .protocol import OLD,SEEDS,ARMS,folder,save,read,digest
from .schedule import periods,schedule
from .engine import run,KEYS
from .proof import load,evidence


def setup(path):
    global a,scores,root
    a=load(path)
    scores=np.load(OLD/"scores.npy",mmap_mode="r")
    root=path


def cell(key):
    arm,scope=key.split("_")
    scripts=[(lo,hi,schedule(a,scores,arm,lo,hi)) for lo,hi in periods(a.p,scores,scope)]
    cache={}
    weights={}
    def replay(seed):
        return run(a.p,scripts,arm.startswith("S1"),seed,cache,weights,seed is None)
    main,x,parts=replay(None)
    print(key,"主账",main["holding_errors"],flush=True)
    paths=[]
    for seed in SEEDS:
        trial,y,terms=replay(seed)
        delta=x-y
        contrib=((terms-parts)*np.sign(delta)[:,None]).mean(axis=0)
        gap=np.abs(delta).mean()
        if abs(contrib.sum()-gap)>1e-10:raise ArithmeticError("敞口归因")
        trial.update(gap=gap,contributions=dict(zip(KEYS,contrib)))
        paths.append(trial)
        if seed%50==49:print(key,len(paths),flush=True)
    save(root/(key+".json"),dict(evidence=digest(root/"evidence.json"),main=main,paths=paths))


def execute(path):
    for k,v in read(path/"evidence.json")["documents"].items():
        if evidence(path/"disclosures",k)!=v:raise ValueError(k)
    keys=[arm+"_"+scope for scope in ("fitted","common") for arm in ["S2","S3",*ARMS[:4]]]
    with ProcessPoolExecutor(5,initializer=setup,initargs=(path,)) as pool:
        list(pool.map(cell,[k for k in keys if not (path/(k+".json")).exists()]))


if __name__=="__main__":
    execute(folder(sys.argv[1]))
