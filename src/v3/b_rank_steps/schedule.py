"""T-close assignment only. Delayed releases never cause a replacement draw."""
from collections import defaultdict
import random,sys
import numpy as np
from ..b_rank_validation.rotation import CrossSection,replace_names,board,quintile
from ..b_rank_clean.certify import restore
from .protocol import OLD,folder,read,save,ARMS,SEEDS


def periods(p,scores,scope):
    if scope=="common":
        return [(p.days.index(s),p.days.index(e)) for s,e in read(OLD/"registration.json")["common"]]
    return [(np.flatnonzero(np.isfinite(scores).any(axis=1))[0].item()+1,len(p.days)-1)]


def schedule(a,scores,arm,lo,hi):
    single=arm.startswith("S1")
    offset=int(arm[3:]) if single else 0
    slots=[[] for _ in range(1 if single else 4)]
    plans={}
    for i,t in enumerate(range(lo+offset,hi+1,20 if single else 5)):
        k=i%len(slots)
        exclude={s for l,ns in enumerate(slots) if l!=k for s in ns}
        u=t-1
        p=a.p
        ids=np.flatnonzero(a.mask[u])
        z=scores[u,ids]
        if not np.isfinite(z).all():
            raise ValueError(p.days[u])
        q=quintile(p.adv[u,ids])
        keep=[j for j,idx in enumerate(ids) if (arm!="S3" or q[j]>0) and p.symbols[idx] not in exclude]
        chosen=sorted(keep,key=lambda j:-z[j])[:6 if single else 2]
        def group(j):
            s=p.symbols[ids[j]]
            return board(s),int(q[j]),p.sector.get((u,s)) or None
        layer={p.symbols[ids[j]]:group(j) for j in chosen}
        pools={g:[] for g in layer.values()}
        for j in keep:
            s=p.symbols[ids[j]]
            if s not in layer and (g:=group(j)) in pools:
                pools[g].append(s)
        slots[k]=list(layer)
        plans[t]=(k,CrossSection(u,list(layer),layer,pools))
    return plans


def assignments(plans,rng):
    sleeves={}
    for t,(k,plan) in plans.items():
        prev=sleeves.pop(k,{})
        occupied={s for group in sleeves.values() for s in group.values()}
        if rng is None:
            result={s:s for s in plan.picks}
        else:
            pools={g:[s for s in pool if s not in occupied] for g,pool in plan.pools.items()}
            trial=CrossSection(plan.t,plan.picks,plan.layer,pools)
            result=replace_names(trial,prev,rng)
        names=[result[s] for s in plan.picks if s in result]
        if occupied.intersection(names) or len(names)!=len(set(names)):
            raise ArithmeticError("重复目标")
        sleeves[k]=result
        yield t,k,names,list(prev.values()),sum(plan.layer[s][2] is not None for s in result)


def review(path):
    # Evidence discovery only; never passed to the allocation routine.
    a=restore(OLD)
    p=a.p
    scores=np.load(OLD/"scores.npy",mmap_mode="r")
    request=set()
    trace=defaultdict(list)
    for scope in ["fitted","common"]:
        for arm in ARMS:
            scripts=[(hi,schedule(a,scores,arm,lo,hi)) for lo,hi in periods(p,scores,scope)]
            for seed in [None,*SEEDS]:
                rng=random.Random(seed) if seed is not None else None
                for hi,plans in scripts:
                    for t,k,names,old,exact in assignments(plans,rng):
                        for s in names:
                            request.add((t,min(t+21,hi),s))
        print(scope,len(request),flush=True)
    for t,last,s in sorted(request):
        j=p.ids[s]
        for u in range(t+1,last+1):
            if p.halt[u,j]:
                continue
            if not p.close[u,j]>0 or not p.factor[u,j]>0:
                trace[s].append(p.days[u])
                break
    cases=read(OLD/"event_inventory.json")["cases"]
    lines=set((path/"actions.txt").read_text("utf8").splitlines())
    extra=set()
    for r in cases:
        s,d=r["symbol"],r["date"]
        if s in trace and d in trace[s] and r["status"]=="pending":
            extra.add(f"{s[:6]} {d} {d}")
    (path/"actions_extra.txt").write_text("\n".join(sorted(extra-lines)),encoding="utf8")
    save(path/"proof_requests.json",{s:sorted(set(v)) for s,v in trace.items()})
    print(len(extra-lines),len(trace))


if __name__=="__main__":
    review(folder(sys.argv[1]))
