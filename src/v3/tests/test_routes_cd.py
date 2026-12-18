"""Only the local pilot is used. Synthetic group IDs never leave these tests."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from src.v3.backtest.execution import replay
from src.v3.exam.data import load
from src.v3.exam.tournament import reconcile
from src.v3.routes.competing import generate_c,paths
from src.v3.routes.diffusion import generate_d,neighbors,residuals
from src.v3.routes.models import generate,truncation_check
from src.v3.routes.panel import Panel,eligible


@pytest.fixture(scope="module")
def panel():
    return Panel(load("pilot"))


@pytest.fixture(scope="module")
def grouped(panel):
    p=copy.copy(panel.p)
    # Deliberately synthetic partitions on the pilot prices, not historical industries.
    p.sector={(t,s):str(i//40) for t in range(len(p.days)) for i,s in enumerate(p.symbols)}
    return Panel(p)


def test_first_hit_close_only_maturity_and_blocked_sale(panel):
    # Perturb a small slice of the pilot in memory. Lows/highs must not decide ordering.
    p=copy.copy(panel.p.truncate(100))
    p.close=p.close[:,:3].copy()
    p.op=p.op[:,:3].copy()
    p.factor=p.factor[:,:3].copy()
    p.ref=p.ref[:,:3].copy()
    p.halt=p.halt[:,:3].copy()
    p.actions={}
    p.factor[:]=1
    p.op[:]=p.close[:]=p.ref[:]=10
    p.halt[:]=False
    p.close[62,0]=13
    p.close[64,0]=7
    p.close[61,1]=8
    p.close[63,1]=14
    sell=np.ones_like(p.close,bool)
    sell[63:65,0]=False
    a=SimpleNamespace(p=p,atr=np.ones_like(p.close),buy=np.ones_like(sell),sell=sell,
                     mask=np.ones_like(sell),mat=np.arange(100)+21)
    y=paths(a)
    assert list(y.cause[60])==[1,2,0]
    assert list(y.age[60])==[2,1,20]
    assert y.exit_day[60,0]==65 and y.locked[60,0]==2
    assert y.maturity[60]==81 and not eligible(60,y.maturity[60],86)
    assert eligible(60,y.maturity[60],87)
    assert np.all(y.cause[-21:]==-1)
    sell[63:89,0]=False
    assert paths(a).maturity[60]==89


def test_c_probabilities_calibration_and_cold_start(panel):
    c,stats=generate_c(panel)
    assert stats["prior_days"] and stats["fitted_days"]
    assert 0<=stats["brier"]<=2
    for fit in stats["fits"]:
        assert fit["maturity"]+5<panel.p.days.index(fit["day"])
    for t,s in c.items():
        for symbol,d in s.details.items():
            assert d["up"]+d["down"]+d["timeout"]==pytest.approx(1)
            assert 0<=min(d["up"],d["down"],d["timeout"])
            assert d["stop"]<panel.p.close[t,panel.p.ids[symbol]]<d["take"]
            assert np.isfinite(d["expected"])
    for capital in (100000,200000,300000):
        for policy in ("E0","E1","E2"):
            book=replay(panel,c,policy,capital,0,len(panel.p.days)-1)
            assert book.bought and reconcile(book)==len(panel.p.days)
            assert all(o["qty"]%100==0 and o["commission"]>=500 for o in book.trades
                       if o["status"]=="filled" and o["side"]=="buy")


def test_missing_industry_preserves_cash(panel):
    stream,stats=generate_d(panel)
    assert not stats["event_days"] and not stats["industry_neutral"]
    assert all(s.state=="missing_industry" and s.mix==(0,0,1) for s in stream.values())
    b=replay(panel,stream,"E2",200000,0,len(panel.p.days)-1)
    assert not b.trades and b.cash==20_000_000 and reconcile(b)==len(panel.p.days)


def test_real_code_path_with_controlled_groups(grouped):
    d,stats=generate_d(grouped)
    assert stats["event_days"]>0 and stats["fitted_days"]>0
    for t,sig in d.items():
        for symbol,v in sig.details.items():
            assert symbol not in v["neighbors"] and 1<=len(v["neighbors"])<=5
            assert all(grouped.p.sector[t,s]==v["industry"] for s in v["neighbors"])
    for e in ("E0","E1","E2"):
        b=replay(grouped,d,e,200000,0,len(grouped.p.days)-1)
        assert b.bought and reconcile(b)==len(grouped.p.days)
    res=residuals(grouped)
    links=neighbors(res,100,np.arange(40))
    res[100:]=1000
    after=neighbors(res,100,np.arange(40))
    assert links.keys()==after.keys()
    for j,(js,w) in links.items():
        assert j not in js and w.sum()==pytest.approx(1)
        np.testing.assert_array_equal(js,after[j][0])
        np.testing.assert_array_equal(w,after[j][1])


def test_cd_cutoff_and_future_poison(grouped):
    streams,_=generate(grouped,True,routes=("C","D"))
    assert truncation_check(grouped,streams,True,"learn")["passed"]
    t=175
    poison=copy.copy(grouped.p)
    poison.close=poison.close.copy()
    poison.close[t:]*=1.4
    poison.sector={k:v for k,v in poison.sector.items() if k[0]<t}
    other,_=generate(Panel(poison),True,routes=("C","D"))
    for route in streams:
        assert all(other[route][i]==v for i,v in streams[route].items() if i<t)
