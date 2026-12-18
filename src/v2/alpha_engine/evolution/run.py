"""Versioned walk-forward research. Does not invoke the sealed lockbox command."""
from pathlib import Path
import json
from statistics import mean
import joblib
import numpy as np
import pandas as pd

from ..features import load
from ..labels import labels
from ..pipeline import frozen, digest, ROOT, CUTOFF
from ..backtest import ic_series, ic_report
from ...data_hub.parquet_store import save_json, atomic, now
from .learning import MEMORIES, fit, predict, scores, promote, importance, explain
from .simulation import ranks, simulate, lights, baskets, brakes, metrics, RULES, POLICY
from .factors import panel_features, FILE

DIR=ROOT/"models/evolution"
REPORT=ROOT/"reports/three_line_backtest.json"
STATE=DIR/"registry.json"
LIVE=ROOT/"signals/evolution.json"


def read(path):
    return json.loads(path.read_text("utf8"))


def signature():
    return {f.name:digest(f) for f in sorted(Path(__file__).parent.glob("*.py"))}


def build(x, y, positions, t):
    return {key:fit(x,y,positions,t,key) for key in ("window","decay","fast")}


def rank_ic(a,y):
    return pd.DataFrame({k:ic_series(a[k],y) for k in a.columns}).dropna()


def prepare():
    if (DIR/"policy.json").exists():
        raise FileExistsError("DEV policy already registered")
    p=load(CUTOFF)
    base,x,_=panel_features(p)
    pos=p.days.get_indexer(x.index.get_level_values(0))
    y=labels(p).target.reindex(x.index)
    t=len(p.days)-30
    bank=build(x,y.to_numpy(),pos,t)
    valid=(pos>=t)&(pos<t+20)
    components=predict(bank,x.iloc[valid])
    cv=rank_ic(scores(components),y.iloc[valid])
    champion=promote("window",cv)
    manifest=dict(created=now(),cutoff=CUTOFF,code=signature(),policy=POLICY,
                  validation=cv.mean().to_dict(),initial=champion,
                  components=rank_ic(components[champion],y.iloc[valid]).mean().to_dict(),
                  gate="20 mature days, n>=10, positive IC and improvement >0.01",
                  input_industry=digest(FILE))
    print(manifest["validation"],manifest["components"],champion,flush=True)
    save_json(DIR/"policy.json",manifest)


def rollback():
    state=read(STATE)
    current=state["active"]
    candidates=[v for v in state["versions"] if v["date"]<current]
    if not candidates:raise ValueError("no older snapshot")
    state["active"]=candidates[-1]["date"]
    state["pinned"]=True
    save_json(STATE,state)
    return state["active"]


def artifact(row):
    f=DIR/(row["date"]+".joblib")
    if digest(f)!=row["model"]:raise RuntimeError("snapshot mismatch")
    return joblib.load(f)


def latest(p,x,history,signals,day):
    state=read(STATE)
    active=next(v for v in history if v["date"]==state["active"])
    bank=artifact(active)
    last=x.xs(day,level=0,drop_level=False)
    total=scores(predict(bank,last))[active["role"]]
    groups=baskets(total,last)
    top=total.nlargest(50)
    keys=set(top.index)
    for kind in groups:
        keys.update((day,s) for s in groups[kind][day])
    selected=total.loc[sorted(keys)].sort_values(ascending=False)
    ranks_all=total.rank(method="first",ascending=False)
    picks=[dict(symbol=key[1],rank=int(ranks_all.loc[key]),score=float(value),**attr)
           for (key,value),attr in zip(selected.items(),explain(bank,active["role"],last.loc[selected.index]))]
    save_json(LIVE,dict(date=day,model=active["model"],role=active["role"],eligible=len(last),
             candidates=picks,groups={k:v[day] for k,v in groups.items()},
             feature_importance=importance(bank,active["role"])))


def run(end):
    policy=read(DIR/"policy.json")
    if policy["code"]!=signature() or policy["input_industry"]!=digest(FILE):
        raise RuntimeError("policy or sector history changed")
    old,_=frozen(ROOT)
    p=load(end)
    begin=p.days.get_loc(CUTOFF)+1
    if begin>=len(p.days): raise ValueError("no evaluation sessions")
    print("feature panel",len(p.days),flush=True)
    base,x,industry=panel_features(p)
    pos=p.days.get_indexer(x.index.get_level_values(0))
    y=labels(p).reindex(x.index)
    champion=policy["initial"]
    versions=[]
    outputs=[]
    state=read(STATE) if STATE.exists() else {}
    old_versions={v["date"]:v for v in state.get("versions",[])}
    for t in range(begin-1,len(p.days),20):
        day=p.days[t]
        stats={}
        if outputs:
            previous=pd.concat(outputs)
            m=p.days.get_indexer(previous.index.get_level_values(0))<=t-10
            valid=previous.loc[m,list(MEMORIES)]
            ic=rank_ic(valid,y.target.reindex(valid.index))
            challenger=promote(champion,ic)
            stats=ic.tail(20).mean().to_dict()
            champion=challenger
        file=DIR/(day+".joblib")
        if day in old_versions:
            row=old_versions[day]
            bank=artifact(row)
            champion=row["role"]
        else:
            bank=build(x,y.target.to_numpy(),pos,t)
            atomic(file,lambda temp:joblib.dump(bank,temp,compress=2))
            row=dict(model=digest(file),date=day,frozen_at=now(),role=champion,
                     train_last=bank["decay"]["train_end"],maturity_limit=p.days[t-10],
                     gate_ic=stats,rows={k:v["n"] for k,v in bank.items()})
        versions.append(row)
        print(day,champion,row["train_last"],flush=True)
        mask=(pos>=t)&(pos<t+20)
        z=x.iloc[mask]
        values=scores(predict(bank,z))
        if not outputs: control=bank
        values["static"]=scores(predict(control,z))[policy["initial"]]
        values["rolling"]=values[champion]
        values["fixed"]=old.predict(base.loc[z.index])
        outputs.append(values)
    del base
    all_scores=pd.concat(outputs)
    results={}
    regimes=lights(p,begin-1)
    ic={}
    for name in all_scores:
        a=all_scores[name]
        results[name]=simulate(p,begin,ranks(a))
        inside=a[a.index.get_level_values(0)>CUTOFF]
        ic[name]=ic_report(inside,y.reindex(inside.index))
    selection=results["rolling"]
    initial=float(p.bench.iloc[begin-1])
    selection["initial_bench"]=initial
    flags=brakes(selection)
    signals=baskets(all_scores["rolling"],
                    x.reindex(all_scores.index))
    operation=simulate(p,begin,signals,regimes,flags)
    daily=[dict(date=CUTOFF,benchmark=1.,selection=1.,operation=1.)]
    for a,b in zip(selection["daily"],operation["daily"],strict=True):
        daily.append(dict(date=a["date"],benchmark=a["bench"]/initial,selection=a["nav"]/RULES.capital,
                          operation=b["nav"]/RULES.capital,mode=b["mode"]))
    report=dict(start=p.days[begin],end=p.days[-1],sessions=len(daily)-1,daily=daily,
                operation_status="ready",benchmark=metrics([v["benchmark"] for v in daily]),
                selection=selection["kpi"],operation=operation["kpi"],
                comparison=dict(status="ready",fixed=results["fixed"]["kpi"],rolling=selection["kpi"]),
                memory={k:v["kpi"] for k,v in results.items()},ic=ic,strategies=operation["states"],
                health=selection["novice"],warning_days=sorted(flags),versions=versions,
                industry_coverage=float(industry.ne("未披露").mean()),
                note="已有历史区间上的顺序回放，非新增盲测。仅用已成熟标签，按20日节奏更新。")
    save_json(STATE,dict(versions=versions,active=state["active"] if state.get("pinned") else versions[-1]["date"],
                         pinned=state.get("pinned",False)))
    latest(p,x,versions,signals,p.days[-1])
    save_json(REPORT,report)
    save_json(ROOT/"reports/operation_ledger.json",operation)
    print(report["operation"],flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1]=="dev":prepare()
    elif sys.argv[1]=="rollback":
        rollback()
        run(read(REPORT)["end"])
    elif sys.argv[1]=="replay":run(read(ROOT/"app_state/daily_bundle.json")["date"])
    else:raise ValueError("dev | replay | rollback")

