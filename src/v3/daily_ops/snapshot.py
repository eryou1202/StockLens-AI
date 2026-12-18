"""Sealed pilot -> historical close. The next date comes only from the reference calendar."""
from bisect import bisect_right
import json

import numpy as np
import pyarrow.parquet as pq

from ..exam import pit
from ..exam.data import load
from ..exam.pit_sources import REFERENCE, sha
from ..routes.models import generate, Signal
from ..routes.panel import Panel
from .contracts import PORTFOLIO, validate


def validate_book(state,as_of,capital,days,symbols):
    validate(PORTFOLIO,state)
    if state["capital_tier"]!=capital or state["as_of_date"]!=as_of:
        raise ValueError("账本日期或资金档位与指令不一致")
    if as_of not in days:
        raise ValueError("基准日必须是交易日")
    if round(state["cash"],2)!=state["cash"]:
        raise ValueError("现金请精确到分")
    seen=set()
    for h in state["holdings"]:
        s=h["symbol"]
        if s not in symbols or s in seen:
            raise ValueError(s+" 不在样本或重复，请按股票合并并使用最近买入日")
        if h["buy_date"]>as_of or h["buy_date"] not in days:
            raise ValueError(s+" 买入日越界或非交易日")
        if h.get("stop_price",0)>=h.get("take_price",float("inf")):
            raise ValueError(s+" 止损价须低于止盈价")
        seen.add(s)


def dated_names(root,day,symbols):
    # Never use a contemporary registry or infer historical names from later changes.
    names={}
    latest={}
    for row in pq.ParquetFile(root/"st_events.parquet").read(
            columns=["symbol","day","announced","source_effective","name","kind","priority"]).to_pylist():
        s=row["symbol"]
        if s not in symbols or not row["name"] or max(row["day"],row["announced"])>day:
            continue
        # A delayed classification report may contain stale abbreviations.
        if row["kind"]=="snapshot_seed":
            from ..exam.pit_build import period_end
            stamp=period_end(row["announced"])
        else:
            stamp=row["source_effective"]
        key=stamp,row["priority"]
        if key>latest.get(s,("",0)):
            latest[s]=key
            names[s]=row["name"]
    return names


def prefix(market,as_of):
    if as_of not in market.days:
        raise ValueError("基准日不在封存的 pilot 交易日内")
    # No suffix arrays, events or precomputed scores enter feature generation.
    p=market.truncate(market.days.index(as_of)+1)
    p.quality={}
    return p


def forecast(p,route):
    a=Panel(p,strict=True)
    t=len(p.days)-1
    scores={}
    def collect(key,i,values,defense=None,**kwargs):
        if i==t and route==key:
            for j in np.flatnonzero(a.mask[t]&np.isfinite(values)):
                scores[p.symbols[j]]=dict(score=float(values[j]))
                if defense is not None:
                    scores[p.symbols[j]]["defense_score"]=float(defense[j])
    streams,_=generate(a,pilot=True,routes=(route,),sink=collect)
    stream=streams[route]
    sig=stream.get(t,Signal({},{},{},(0.,0.,1.),0.,False,False,route=route,state="cold"))
    return a,stream,sig,scores


def snapshot(state,route,as_of,capital,meta):
    root=pit.directory(meta)
    raw=REFERENCE.read_bytes()
    calendar=json.loads(raw)["sessions"]
    p=prefix(load("pilot"),as_of)
    validate_book(state,as_of,capital,calendar,p.ids)
    idx=bisect_right(calendar,as_of)
    if idx>=len(calendar) or p.days!=calendar[bisect_right(calendar,p.days[0])-1:idx]:
        raise ValueError("独立交易日历不完整或与样本不符")
    info=pit.attach(p,root)
    if info["reference_sha256"]!=sha(raw):
        raise ValueError("证券母表已变更")
    names=dated_names(root,as_of,p.ids)
    a,stream,sig,scores=forecast(p,route)
    return a,stream,sig,scores,calendar,names,info
