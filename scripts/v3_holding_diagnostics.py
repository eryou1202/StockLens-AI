"""Read-only attribution of the two archived runs. Never writes inside a run."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import json
import sys
import hashlib

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.v3.exam.data import BASE, Market, Action
from src.v3.exam.pit import attach
from src.v3.routes import diffusion
from src.v3.routes.models import Signal
from src.v3.routes.panel import Panel
from src.v3.backtest.execution import replay,week_end

OUT=BASE/"holding_review"
OLD=OUT/"original"
FIRST=BASE/"pit_meta/runs/20261219_205416_239470"
SECOND=BASE/"pit_meta/runs/20261219_212934_006546"


def read(p):
    return json.loads(p.read_bytes())


def write(name,rows):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp,cols,restval=0)
        w.writeheader()
        w.writerows(rows)


def archived():
    # The local cache accelerates multiple diagnostics only. Production certify
    # always replays raw shards and never reads this cache.
    if not OLD.exists():
        from src.v3.exam import certify
        from src.v3.exam.data import load
        from src.v3.halt_evidence import load as load_halts
        p=load("full")
        original=read(FIRST/"qualification.json")
        ref=certify.reference("full")
        assert original==read(SECOND/"qualification.json")
        assert p.quality["hash"]==original["inputs"]["prices_events"]
        certify.separate_non_equity(p,ref,[])
        assert attach(p,BASE/"pit_meta")==original["inputs"]["pit_meta"]
        hits,hashes=load_halts(BASE/"full",ref)
        assert hashes==original["inputs"]["suspension_sources"]
        assert certify.apply_scope(p,ref,hits)==original["coverage"]["lifecycle_review"]
        return p
    assert file_hashes()==read(OUT/"cache_sha256.json")
    meta=read(OLD/"market.json")
    p=Market.__new__(Market)
    p.days=meta["days"]
    p.symbols=meta["symbols"]
    p.ids={s:i for i,s in enumerate(p.symbols)}
    p.quality=meta["quality"]
    p.actions=defaultdict(dict,{int(t):{s:Action(**v) for s,v in es.items()} for t,es in meta["actions"].items()})
    for name in ("index","index_open"):
        setattr(p,name,{s:np.asarray(v) for s,v in meta[name].items()})
    for path in OLD.glob("*.npy"):
        setattr(p,path.stem,np.load(path,mmap_mode="c"))
    original=read(FIRST/"qualification.json")
    if original!=read(SECOND/"qualification.json") or original["inputs"]["prices_events"]!=p.quality["hash"]:
        raise ValueError("snapshot mismatch")
    p.st.fill(-1)  # the original raw ST field has no observations
    info=attach(p,BASE/"pit_meta")
    if info["manifest_sha256"]!=original["inputs"]["pit_meta"]["manifest_sha256"]:
        raise ValueError("changed PIT")
    return p


def file_hashes():
    return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in OLD.iterdir()}


def streams(p):
    raw=(FIRST/"predictions.json").read_bytes()
    for folder in (FIRST,SECOND):
        if hashlib.sha256(raw).hexdigest()!=read(folder/"tournament.json")["checks"]["predictions_sha256"]:
            raise ValueError("prediction fingerprint mismatch")
    bydate={d:i for i,d in enumerate(p.days)}
    result=defaultdict(dict)
    for v in json.loads(raw):
        t=bydate[v.pop("date")]
        result[v["route"]][t]=Signal(**v)
    return result


def funnel():
    p=archived()
    print("载入原始特征",flush=True)
    a=Panel(p)
    rows=[]
    for t,d in enumerate(p.days):
        pool=np.isfinite(p.close[t]*p.factor[t])&~p.halt[t]&(p.amount[t]>0)
        st=pool&(p.st[t]==0)&~p.exit_only[t]
        liquid=st&(p.adv[t]>=5e7)
        ids=np.flatnonzero(a.mask[t])
        sec=diffusion.groups(p,t,ids)
        known=sum(len(v) for v in sec.values())
        ok=len(ids)>=3 and known>=.95*len(ids)
        rows.append(dict(date=d,price=int(pool.sum()),st_ok=int(st.sum()),liquid=int(liquid.sum()),
             investable=len(ids),known=known,industry=known if ok else 0,sector10=sum(len(x) for x in sec.values() if len(x)>=10) if ok else 0))
    def sink(route,t,edge,selected):
        # Observe the actual factors at generate_d's public score sink. No recomputed model.
        ctx=sys._getframe(1).f_locals
        items=list(ctx["factors"].values())
        vals=np.array([[float(v[k]) for k in ("decay","leader","breadth","relative","crowding")] for v in items])
        x=rows[t]
        x["graph"]=len(items)
        e=edge[list(ctx["factors"])]
        x["fitted"]=int(ctx["model"] is not None)
        x["gross_positive"]=int((ctx["estimate"]>0).sum())
        x["edge_any"]=int((e>0).sum())
        keep=np.ones(len(e),bool)
        for key,condition in zip(("not_decaying","leader","breadth","relative","uncrowded","net_edge"),
                                  (vals[:,0]==0,vals[:,1]>.015,vals[:,2]>=.45,vals[:,3]<.75,vals[:,4]<.20,e>0)):
            keep &= condition
            x[key]=int(keep.sum())
        x["before_cost"]=int(((vals[:,0]==0)&(vals[:,1]>.015)&(vals[:,2]>=.45)&
            (vals[:,3]<.75)&(vals[:,4]<.2)&(ctx["estimate"]-.03*vals[:,4]>0)).sum())
        if x["net_edge"]!=len(selected):
            raise AssertionError("gate mismatch")
        if t%200==0:
            print(p.days[t],x["net_edge"],flush=True)
    generated,meta=diffusion.generate_d(a,sink)
    print(meta,flush=True)
    saved=streams(p)["D"]
    assert set(generated)==set(saved)
    for t,v in generated.items():
        assert v.ranks==saved[t].ranks and v.state==saved[t].state
        rows[t]["ranks"]=len(v.ranks)
        rows[t]["first6"]=min(6,len(v.ranks))
    write("D_signals.csv",rows)
    print("D matches all archived ranks and states",flush=True)


def execution_panel(p):
    # Recreate the execution subset of Panel without refitting or changing forecasts.
    from types import SimpleNamespace
    from src.v3.routes.panel import rolling,shift
    c=p.close*p.factor
    p.adv=rolling(np.where(p.halt,0,p.amount),20)
    mask=np.isfinite(c)&~p.halt&(p.amount>0)&(p.st==0)&~p.exit_only&(p.adv>=5e7)&np.isfinite(shift(c,60))
    tr=np.maximum(p.high-p.low,np.maximum(abs(p.high-p.ref),abs(p.low-p.ref)))
    return SimpleNamespace(p=p,mask=mask,sector_start=p.sector.first,ret=c/shift(c,1)-1,
                           atr=rolling(tr*p.factor,20,min_count=12)/p.factor)


def attribution():
    from src.v3.backtest.execution import Planner
    p=archived()
    a=execution_panel(p)
    streams_=streams(p)
    b=[]
    for t,d in enumerate(p.days):
        sig=streams_["B"].get(t)
        mu=max(sig.utility.values()) if sig else None
        if sig and not np.isfinite(mu):
            raise ValueError(d)
        b.append(dict(date=d,mu=mu,regime=("no_signal" if not sig else "cold" if not sig.long else
                      "nonpositive" if mu<=0 else "below_cost" if mu<=.0031 else "above_cost")))
    for label in ("5_B_E2_200000","4_B_native_200000","3_B_E2_200000"):
        old=read(FIRST/(label+".json"))
        for t,row in enumerate(old["daily"]):
            b[t][label+"_target"]=row["target"]
            b[t][label+"_fills"]=0
        for order in old["orders"]:
            if order["status"]=="filled":
                b[p.days.index(order["day"])][label+"_fills"]+=1
    write("B_attribution.csv",b)
    rows=[Counter(date=d) for d in p.days]
    def watch(frame,event,val):
        if frame.f_code is not Planner.decide.__code__:
            return
        ctx=frame.f_locals
        row=rows[ctx["t"]]
        if event=="call":
            w=ctx["weights"]
            keep=[s for s,v in w.items() if v>0]
            row["positive_weight"]=len(keep)
            row["weekly"]=len(keep)*int(week_end(p.days,ctx["t"]))
        elif event=="line":
            stage={193:"slot",208:"planned",185:"backup",222:"after_names",
                   227:"after_mask",245:"after_budget",251:"after_lot"}.get(frame.f_lineno)
            if stage:
                row[stage]+=1
            if frame.f_lineno==244:
                row["too_small"]+=1
                for key in ("liquid","room","normal","capacity","stock_room"):
                    if ctx["top"]==ctx[key]:
                        row["bind_"+key]+=1
                        break
        elif event=="return":
            row["buy_orders"]=sum(o.qty>=0 for o in val)
        return watch
    prior=sys.gettrace()
    sys.settrace(watch)
    try:
        book=replay(a,streams_["D"],"E2",200000,0,len(p.days)-1)
    finally:
        sys.settrace(prior)
    old=read(FIRST/"5_D_E2_200000.json")
    assert book.trades==old["orders"] and all(x["nav"]==y["nav"] for x,y in zip(book.daily,old["daily"],strict=True))
    for order in book.trades:
        if order["side"]=="buy":
            rows[p.days.index(order["day"])-1]["buy_"+order["status"]]+=1
    write("D_execution.csv",rows)
    print("D orders and NAV matched",flush=True)


def validate(*,before=False,first=False):
    """Frozen signal validation. No model fit, bootstrap, placebo, or new ranking."""
    from src.v3.exam import certify,tournament as tour
    from src.v3.holding_evidence import install
    p=archived()
    old=read(SECOND/"qualification.json")
    ref=read(BASE/"qualification/reference.json")
    forecasts=streams(p)
    if not before:
        evidence=install(BASE/"full",p,ref,old["inputs"]["raw"])
        cert=read(BASE/"pit_meta/qualification/full.json")
        assert cert["inputs"]==dict(old["inputs"],holding_evidence=evidence)
        assert cert["status"] in ("research_tier1","final_certified")
    else:
        cert=old
    a=Panel(p) if first else execution_panel(p)
    details=set()
    problems=Counter()
    counts=Counter()
    def check(book):
        counts["days"]+=tour.reconcile(book)
        counts["books"]+=1
        problems.update(certify.holding_errors(p,book,details))
        for row in book.daily:
            for s in row["holdings"]:
                if (row["date"],s) in original_cases:
                    counts[s]+=1
    original=read((FIRST if first else SECOND)/"tournament.json")["checks"]
    original_cases={(d,s) for d,s,_ in original["holding_evidence"]}
    def verify(stream,e,c,lo,hi,**kwargs):
        book=replay(a,stream,e,c,lo,hi,**kwargs)
        check(book)
    for r,stream in forecasts.items():
        if first:
            def pair(e,c,allocation,**kw):
                for slip in (10,20):
                    verify(stream,e,c,0,len(p.days)-1,allocation=allocation,slip=slip,**kw)
            pair("E0",200000,"fixed")
            tour.exit_pairs(a,stream,0,len(p.days)-1,200000,check=check)
            for policy in tour.POLICIES:
                for capital in tour.CAPITALS:
                    pair(policy,capital,"fixed",initial=True)
            baseline=replay(a,stream,"E0",200000,0,len(p.days)-1,allocation="fixed")
            check(baseline)
            flags=tour.brake_days(baseline,p)
            for budget in ("fixed","weather","brake","native"):
                pair("E1",200000,budget,brakes=flags)
        for e in tour.POLICIES:
            for c in tour.CAPITALS:
                for paper,(lo,hi) in tour.windows(p).items():
                    verify(stream,e,c,lo,hi)
                    verify(stream,e,c,lo,hi,slip=20)
                    if paper=="history":
                        if not first:
                            verify(stream,e,c,lo,hi,cap=.25)
                        if c==200000:
                            verify(stream,e,c,lo,hi,strict=True)
                            verify(stream,e,c,lo,hi,zero=True)
        print(r,counts,problems,sorted(details)[:2],flush=True)
    study=tour.research(a,forecasts,dict(results={}),.2,check)
    study["eligible"]=bool(cert["status"] in ("research_tier1","final_certified") and
                           not problems and study["segments"] and len(study["included"])>=2)
    for seg in study["segments"]:
        del seg["metrics"]
    result=dict(snapshot=cert["snapshot_sha256"],scope=("实验1–5" if first else "实验5")+"冻结预测回放，不含重新训练、安慰剂或新排名",
                counts=counts,holding_errors=problems,evidence=sorted(details),research=study)
    if before:
        assert dict(problems)==original["holding_errors"] and sorted(details)==list(map(tuple,original["holding_evidence"]))
    name=("first_" if first else "")+("before.json" if before else "replay.json")
    (OUT/name).write_text(json.dumps(result,ensure_ascii=False,indent=2),"utf8")
    print(counts,problems,study["eligible"],flush=True)


def aggregate():
    import pandas as pd
    d=pd.read_csv(OUT/"D_signals.csv").merge(pd.read_csv(OUT/"D_execution.csv"),on="date",validate="one_to_one")
    daily=read(FIRST/"5_D_E2_200000.json")["daily"]
    assert list(d.date)==[r["date"] for r in daily]
    records=[]
    stages=["price","st_ok","liquid","investable","known","industry","sector10","graph","not_decaying",
            "leader","breadth","relative","uncrowded","before_cost","net_edge","ranks","first6",
            "positive_weight","weekly","slot","planned","with_backup","after_names","after_mask",
            "after_budget","after_lot","buy_orders","buy_filled"]
    d["with_backup"]=d.planned+d.backup
    for period,df in [("all",d),*d.groupby(d.date.str[:4])]:
        prior=None
        for stage in stages:
            v=df[stage]
            entry=dict(period=period,stage=stage,days=int((v>0).sum()),candidates=int(v.sum()))
            if prior is not None:
                entry.update(days_removed=int(((prior>0)&(v==0)).sum()),
                    candidates_removed=int((prior-v).clip(lower=0).sum()),
                    days_added=int(((prior==0)&(v>0)).sum()),added=int((v-prior).clip(lower=0).sum()))
            records.append(entry)
            prior=v
    write("D_funnel.csv",records)
    # Allocate the actual idle 'other' balance by the first failing stage of
    # the previous close. Backup-only sessions are not weekly rejections.
    attribution=defaultdict(Counter)
    for t,row in enumerate(daily):
        prev=d.iloc[t-1] if t else None
        key="first" if not t else next((k for k in ("investable","industry","uncrowded","before_cost",
            "net_edge","positive_weight","weekly","buy_orders","buy_filled") if not prev[k] and
            not (k=="weekly" and prev.backup)),"bought")
        attribution[key]["days"]+=1
        attribution[key]["flat"]+=int(row["market"]==0)
        attribution[key]["contribution_pct"]+=100*row["idle_fen"]["other"]/row["open_nav"]/len(daily)
    official=read(SECOND/"tournament.json")["results"]["5_D_E2_200000"]["history"]["idle_mean"]["other"]
    assert abs(sum(v["contribution_pct"] for v in attribution.values())-100*official)<1e-9
    write("D_cash.csv",[dict(stage=k,**v) for k,v in attribution.items()])
    b=pd.read_csv(OUT/"B_attribution.csv")
    years=[]
    for y,g in b.groupby(b.date.str[:4]):
        fitted=g[~g.regime.isin(["cold","no_signal"])]
        years.append(dict(year=y,**Counter(g.regime),max_fitted_pct=fitted.mu.max()*100,
                          **{k:int(g[k].sum()) for k in b.columns if k.endswith("_fills")}))
    write("B_years.csv",years)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["funnel","attribution","aggregate","before","after","first","first-before"])
    mode=parser.parse_args().mode
    if mode in ("before","after","first","first-before"):
        validate(before=mode.endswith("before"),first=mode.startswith("first"))
    else:
        {"funnel":funnel,"attribution":attribution,"aggregate":aggregate}[mode]()
