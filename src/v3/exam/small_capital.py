"""An optional diagnostic with no tournament or API discovery marker."""
from collections import Counter
import json

from .data import load
from .tournament import reconcile,run_folder,write
from ..backtest.execution import replay
from ..backtest.swap import SwapGate
from ..routes.models import generate
from ..routes.panel import Panel


def measure(book):
    sessions=reconcile(book)
    return dict(sessions=sessions,ledger_error_fen=max(abs(r["delta"]) for r in book.daily),
                turnover=sum(r["turnover"] for r in book.daily)/sessions,
                commission_fen=book.commissions)


def experiment(dataset,routes,multiple):
    if dataset!="pilot":
        raise ValueError("小资金隔离实验只接受 pilot")
    p=load("pilot")
    a=Panel(p)
    streams,_=generate(a,pilot=True,routes=routes)
    result={"dataset":"pilot","policy":"E2","multiple":multiple,"hash":p.quality["hash"],
            "groups":{}}
    for r,stream in streams.items():
        for capital in (15000,50000):
            gate=SwapGate(stream,multiple)
            args=(a,stream,"E2",capital,0,len(p.days)-1)
            off=measure(replay(*args))
            on=measure(replay(*args,swap_gate=gate))
            summary=dict(off=off,on=on,turnover_delta=on["turnover"]-off["turnover"],
                         commission_delta_fen=on["commission_fen"]-off["commission_fen"],
                         decisions=dict(Counter(row["reason"] for row in gate.log)),
                         available=any(s.ranks for s in stream.values()))
            print(r,capital,json.dumps(summary,ensure_ascii=False))
            result["groups"][f"{r}_{capital}"]=summary
    folder=run_folder()
    write(folder,"swap_cost_gate.json",result)
    print(folder/"swap_cost_gate.json")
    return result
