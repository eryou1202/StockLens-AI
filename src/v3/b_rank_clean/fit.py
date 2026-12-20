"""Chronological B re-fit and independent score, mask and label replay."""
import sys
import numpy as np
from ..b_cost_ablation.variants import bind,train
from ..b_rank_validation import signals
from .build import read,digest,save,OUTPUT,REG,guard
from .certify import restore


def fit(path):
    guard()
    prefix=read(path/"prefix.json")
    if prefix["changed_rows"] or prefix["changed_shards"] or digest(path/"registration.json")!=REG:
        raise ValueError("前缀或预注册不一致")
    a=restore(path)
    ic=[]
    def observe(t,score,sig):
        ids=np.flatnonzero(a.valid[t])
        if len(ids)<3 or a.mat[t]>=len(a.p.days):
            return
        y=a.raw[t,ids,1]
        if np.ptp(y)==0 or np.ptp(score[ids])==0:
            return
        picks=[a.p.ids[s] for s,r in sig.ranks.items() if r<=6 and a.valid[t,a.p.ids[s]]]
        ic.append(dict(signal=a.p.days[t],session=a.p.days[t+1],exit_last=a.p.days[a.mat[t]],
            names=len(ids),ic=signals.ic(score[ids],y),observable_picks=len(picks)))
    if not (path/"net.json").exists():
        stream=train(a,False,observe)
        save(path/"net_ic.json",ic)
        save(path/"net.json",{k:vars(v) for k,v in stream.items()})
        print("净标签重新拟合",len(stream),len(ic),flush=True)
        del stream
    bind(signals.analyze,restore=lambda:a,CACHE=path,frozen=bind(signals.frozen,CACHE=path))(path)


if __name__=="__main__":
    fit(OUTPUT/sys.argv[1])
