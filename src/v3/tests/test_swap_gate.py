from types import SimpleNamespace

import numpy as np
import pytest

from src.v3.backtest.execution import Planner
from src.v3.backtest.ledger import Ledger,Order,Quote
from src.v3.backtest.swap import SwapGate,estimate
from src.v3.exam.tournament import reconcile
from src.v3.routes.models import Signal


def test_friction_minimums_and_slippage():
    q=estimate("2024-03-01",1000,100,1000,110000)
    assert q["buy_qty"]==100
    assert q["sell_fees"]==551 and q["buy_fees"]==501
    assert q["slippage"]==200 and q["cost"]==1252
    assert estimate("2022-01-01",1000,100,1000,110000)["cost"]>q["cost"]
    assert estimate("2024-03-01",1000,100,1000,100000) is None
    assert estimate("2024-03-01",1000,100,1000,110000,star=True) is None
    for multiple in (0,-1,float("nan"),float("inf")):
        with pytest.raises(ValueError):
            SwapGate({},multiple)


def example(gate,edge=0.,stop=False,policy="E2"):
    s,r="600001.SH","600002.SH"
    b=Ledger(50000)
    days=["2024-03-07","2024-03-08","2024-03-11"]
    prices={v:Quote(1000,1000,1000) for v in (s,r)}
    b.step(0,days[0],prices,[Order(s,700,"start",800000)])
    b.step(1,days[1],prices,[])
    if stop:
        b.positions[s].stop=1100
    p=SimpleNamespace(days=days,symbols=[s,r],ids={s:0,r:1},sector={},
                      adv=np.ones((3,2))*1e8,close=np.ones((3,2))*10)
    panel=SimpleNamespace(p=p,mask=np.ones((3,2),bool),atr=np.ones((3,2)))
    sig=Signal({r:1},{r:.01},{r:"B"},(1,0,0),0,True,False)
    if gate:
        gate.advantage=lambda *args:edge
    planner=Planner(policy,gate)
    planner.weak[s]=1
    planner.deferred[r]=0
    orders=planner.decide(panel,1,sig,b,{r:.20},.70)
    b.step(2,days[2],prices,orders)
    assert reconcile(b)==3 and all(x["delta"]==0 for x in b.daily)
    return b


def test_gate_off_reject_accept_and_multiple():
    off=example(None)
    low=example(SwapGate({}),.001)
    high=example(SwapGate({}),.10)
    strict=example(SwapGate({},100),.10)
    assert "600001.SH" not in off.positions and "600001.SH" in low.positions
    assert low.trades==strict.trades and off.trades==high.trades
    assert low.commissions<off.commissions
    assert example(SwapGate({}),None).trades==low.trades


def test_stop_and_other_execution_not_gated():
    gate=SwapGate({})
    assert example(gate,stop=True).trades==example(None,stop=True).trades
    assert example(gate,policy="E1").trades==example(None,policy="E1").trades
    assert not gate.log


def test_unmatured_data_do_not_change_estimate():
    sig=Signal({"new":1},{},{"new":"B"},(1,0,0),0,True,False)
    a=SimpleNamespace(p=SimpleNamespace(symbols=["old","new"]),matured=lambda t:np.arange(10),
                      valid=np.ones((15,2),bool),raw=np.zeros((15,2,2)))
    a.raw[:,1,1]=.06
    def result():
        return SwapGate(dict.fromkeys(range(15),sig)).advantage(a,14,sig,"old","new","B")
    assert result()==pytest.approx(.02)
    a.raw[10:]*=-100
    assert result()==pytest.approx(.02)
