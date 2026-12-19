"""Use exactly the original 200 matched substitute seeds and broker-free ledger."""
from collections import Counter
import numpy as np

from ..exam import certify,placebo,tournament
from .evaluation import windows, verify
from .variants import replay


def pools_for(a,tape):
    # Preserve strata order and allowable drift. Other industries/boards and distant
    # bands cannot be used by simulate, even for a substitute carried from yesterday.
    result={}
    for t,_,_,orders,_ in tape:
        names={o.symbol for o in orders if o.qty>=0}
        if not names:
            continue
        keys,groups=placebo.strata(a,t-1)
        required={(b,q+k,g) for s in names if s in keys for b,q,g in [keys[s]] for k in (-1,0,1)}
        selected={key:groups[key] for key in required if key in groups}
        result[t]=({s:key for key,values in selected.items() for s in values},selected)
    return result


def summarize(paths,actual):
    dist=np.array([r["net"] for r in paths])
    planned=sum(r["planned_fen"] for r in paths)
    matched=sum(r["matched_fen"] for r in paths)
    ratio=matched/max(1,planned)
    gap=np.mean([r["exposure_gap"] for r in paths])
    bad=sum(bool(r["errors"]) for r in paths)
    valid=ratio>=.95 and gap<=.05 and bad==0
    status="无买入意图，无法检验" if not planned else "设计诊断" if valid else "匹配、敞口或核价不合格"
    lo,mid,hi=np.quantile(dist,[.05,.5,.95])
    return dict(status=status,valid=valid,observed=actual,random_median=mid,p05=lo,p95=hi,
                difference=actual-mid,percentile=np.mean(dist<actual),
                p=(1+int(np.sum(dist>=actual)))/(1+len(dist)),seeds=len(paths),
                match_rate=ratio,exact_rate=sum(r["exact_fen"] for r in paths)/max(1,planned),
                industry_ratio=sum(r["industry_fen"] for r in paths)/max(1,matched),
                exposure_gap=gap,errors=bad,ledger_error_fen=0)


def diagnose(a,stream,arm,rule,scope):
    """One seed per path. Reset slots, holdings and cash at each common segment."""
    paths={seed:dict(seed=seed,net=0.,errors=Counter(),gap_sum=0.,days=0,planned_fen=0,matched_fen=0,
                     exact_fen=0,industry_fen=0,mappings=[]) for seed in placebo.SEEDS}
    actual=0.
    detail=set()
    for lo,hi in windows(a,stream)[scope]:
        tape=[]
        observed=replay(a,stream,rule,200000,lo,hi,arm=arm,tape=tape)
        verify(a.p,observed)
        actual=(1+actual)*(1+placebo.net(observed))-1
        pools=pools_for(a,tape)
        quotes={}
        for seed,row in paths.items():
            book,m=placebo.simulate(a,tape,200000,.20,seed,pools,quotes)
            row["days"]+=tournament.reconcile(book)
            if any(r["delta"] for r in book.daily):
                raise ArithmeticError("随机账不平")
            row["errors"].update(certify.holding_errors(a.p,book,detail))
            row["gap_sum"]+=sum(abs(x["open_exposure"]-y["open_exposure"])
                                for x,y in zip(book.daily,observed.daily,strict=True))
            row["net"]=(1+row["net"])*(1+placebo.net(book))-1
            row["mappings"].append(m["mapping_sha256"])
            for k in ("planned_fen","matched_fen","exact_fen","industry_fen"):
                row[k]+=m[k]
    for row in paths.values():
        row["exposure_gap"]=row.pop("gap_sum")/row["days"]
    records=list(paths.values())
    return dict(summary=summarize(records,actual),paths=records,holding_details=sorted(detail))
