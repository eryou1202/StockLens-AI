"""Pre-registered inference, independent daily cash checks and failure inventory."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
from ..b_cost_ablation.evaluation import holm
from .protocol import ARMS,SEEDS,PIN,SCORE,folder,save,read,digest,OLD
from .engine import KEYS

METRICS=("net","drawdown","open_exposure","exposure_sd","low_fraction","floor_rate",
         "buy_floor_rate","sale_exposure","buy_exposure")


def eligibility(match,gap,main_errors,bad):
    return [label for label,flag in (("匹配不足",match<.95),("敞口偏差",gap>.05),
             ("主账核验",main_errors),("随机核验",bad)) if flag]


def inference(main,controls,reasons):
    trials=np.asarray(controls)
    if trials.shape!=(200,) or not np.isfinite(trials).all():
        raise ValueError("缺失种子")
    hits=int(np.sum(trials>=main))
    p=(1+hits)/201
    return dict(valid=not reasons,reasons=reasons,ge=hits,median=float(np.median(trials)),
                difference=float(main-np.median(trials)),raw_p=p,p=None if reasons else p)


def summarize(rows):
    if [r["seed"] for r in rows]!=list(SEEDS):
        raise ValueError("种子变化")
    mean=lambda field:np.mean([x[field] for x in rows])
    matched=sum(x["exact"] for x in rows)/sum(x["planned"] for x in rows)
    errors=sum(bool(x["holding_errors"]) for x in rows)
    parts={k:np.mean([x["contributions"][k] for x in rows]) for k in KEYS}
    if abs(sum(parts.values())-mean("gap"))>1e-10:
        raise ArithmeticError("拆解")
    return dict(matched=matched,gap=mean("gap"),bad_paths=errors,contributions=parts,
        random_open=mean("open_exposure"),random_floor=mean("floor_rate"),
        random_orders=sum((Counter(x["orders"]) for x in rows),Counter()))


def verify_main(main,clock):
    for r in main["daily"]:
        if r["purchases"]>r["start_cash"]+r["income"] or r["delta"] or r["cash"]<0:
            raise ArithmeticError("借支")
        if r["purchases"] and r["auction"]!="buy":
            raise ArithmeticError("提前买")
        if r["auction"]=="sell":
            if clock.index(r["date"])-clock.index(r["signal"])!=1:
                raise ArithmeticError("时点")
    for i,r in enumerate(main["daily"]):
        if r["auction"]=="buy" and (i==0 or main["daily"][i-1]["auction"]!="sell" or
                clock.index(r["date"])!=clock.index(main["daily"][i-1]["date"])+1):
            raise ArithmeticError("买卖时钟")


def aggregate(path):
    evidence=read(path/"evidence.json")
    eh=digest(path/"evidence.json")
    if evidence["registration"]!=digest(path/"registration.json"):
        raise ValueError("凭证变化")
    for k,h in evidence["documents"].items():
        if digest(path/"disclosures"/(k+".pdf"))!=h["sha"]:
            raise ValueError(k)
    for s,h in evidence["prices"].items():
        if digest(path/"disclosures"/(s+".js"))!=h["sha"]:
            raise ValueError(s)
    for k in ("ref","halt","factor"):
        if digest(path/(k+".npy"))!=evidence[k]:raise ValueError(k)
    old=read(OLD/"summary.json")["cells"]
    clock=read(OLD/"panel/market.json")["days"]
    cells={}
    raw={}
    issues=defaultdict(list)
    records=Counter()
    files={}
    for scope in ("fitted","common"):
        for arm in ARMS:
            key=arm+"_"+scope
            q=path/(key+".json")
            files[q.name]=digest(q)
            cell=read(q)
            if cell["evidence"]!=eh:raise ValueError(key)
            m=cell["main"]
            verify_main(m,clock)
            rows=cell["paths"]
            for r in [m,*rows]:
                if r["ledger_error_fen"] or r["checks"]["book_days"]!=r["sessions"]:
                    raise ArithmeticError(key)
                records["random_bad" if r["seed"] else "main_bad"]+=int(bool(r["holding_errors"]))
                records["ledger_days"]+=r["sessions"]
                records["seeds" if r["seed"] else "main"]+=1
                for day,s,reason in r["holding_details"]:
                    issues[s].append(dict(day=day,reason=reason,cell=key,seed=r["seed"]))
            c=summarize(rows)
            bad=eligibility(c["matched"],c["gap"],m["holding_errors"],c["bad_paths"])
            raw[key]=np.array([r["net"] for r in rows])
            c.update(inference(m["net"],raw[key],bad))
            cells[key]=dict(main={k:v for k,v in m.items() if k not in ("trades","daily")},
                            control=c)
        keys=[k+"_"+scope for k in ARMS[:4]]
        average=lambda k:float(np.mean([cells[u]["main"][k] for u in keys]))
        main={k:average(k) for k in METRICS}
        bounds={k:[min(cells[u]["main"][k] for u in keys),max(cells[u]["main"][k] for u in keys)] for k in METRICS}
        mean_key="S1avg_"+scope
        raw[mean_key]=np.mean([raw[k] for k in keys],axis=0)
        control=inference(main["net"],raw[mean_key],[k for k in keys if not cells[k]["control"]["valid"]])
        for field in ("matched","gap","random_open"):
            control[field]=np.mean([cells[k]["control"][field] for k in keys])
        control["bad_paths"]=sum(cells[k]["control"]["bad_paths"] for k in keys)
        control["contributions"]={field:np.mean([cells[k]["control"]["contributions"][field] for k in keys]) for field in KEYS}
        cells[mean_key]=dict(main=main,ranges=bounds,control=control)
        family={k:z["control"] for k,z in cells.items() if k.endswith(scope)}
        adjusted=holm({k:c["p"] if c["valid"] else 1. for k,c in family.items()})
        for k,c in family.items():
            c["holm_p"]=adjusted[k] if c["valid"] else None
    if records["main"]!=12 or records["seeds"]!=2400:raise ValueError("缺运行")
    save(path/"validation.json",dict(verified=records,holding_details=issues,ledger_error_fen=0,
          verified_files=files,evidence=eh,registration=evidence["registration"],scores=SCORE,snapshot=PIN,
          code={f.name:digest(f) for f in Path(__file__).parent.glob("*.py")}))
    save(path/"placebo_audit.json",dict(cells={k:v["control"] for k,v in cells.items()},
          seeds=list(SEEDS),paired_returns={k:v.tolist() for k,v in raw.items()},issues=issues,
          holm="每区间6个独立运行口径与S1配对均值共7个假设，无效项按1占位，正式p留空"))
    save(path/"summary.json",dict(snapshot=PIN,scores=SCORE,registration=evidence["registration"],
        evidence=eh,validation=digest(path/"validation.json"),cells=cells,
        historical={k:dict(open_exposure=v["main"]["open_exposure"],gap=v["control"]["exposure_gap"],
                            floor_rate=v["main"]["floor_rate"]) for k,v in old.items()}))


if __name__=="__main__":
    aggregate(folder(sys.argv[1]))
