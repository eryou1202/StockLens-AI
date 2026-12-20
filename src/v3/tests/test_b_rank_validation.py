"""Isolated deterministic controls. No full data or network needed."""
import random
import numpy as np
import pytest
from src.v3.tests.test_tournament import synthetic
from src.v3.routes.panel import Panel
from src.v3.b_rank_validation.signals import quintile,top,within,residual,labels
from src.v3.b_rank_validation.rotation import schedule,run_path,select,replace_names,rebalance
from src.v3.backtest.ledger import Ledger
from src.v3.b_rank_validation.protocol import RULES


def sample():
    p=synthetic()
    p.st.fill(0)
    for t in range(len(p.days)):
        for s in p.symbols:
            p.sector[t,s]="M"
    a=Panel(p)
    scores=np.broadcast_to(np.arange(12,dtype=float)[::-1]-8,a.mask.shape).copy()
    a.mask[60:]=True
    return a,scores


def test_close_only_and_no_replacement():
    a,s=sample()
    x=select(a,s,60,"R1")
    a.p.halt[61]=True
    a.p.op[61]=0.
    assert x==select(a,s,60,"R1")
    swapped=replace_names(x,{},random.Random(8))
    assert not set(swapped.values())&set(x.picks)
    assert len(set(swapped.values()))==len(swapped)
    assert swapped==replace_names(x,swapped,random.Random(55))


def test_symmetric_eligibility_and_cash_slots():
    a,s=sample()
    for r in ("R1","R2","R3","R4"):
        x=select(a,s,60,r)
        selected=set(x.picks)|{v for pool in x.pools.values() for v in pool}
        ids={a.p.ids[name] for name in selected}
        if r=="R3":
            assert len(x.picks)==3 and all(s[60,i]>0 for i in ids)
        if r=="R4":
            assert all(quintile(a.p.adv[60])[i]>0 for i in ids)
        if r in ("R1","R2"):
            assert len(x.picks)==6 and any(s[60,a.p.ids[name]]<=0 for name in x.picks)


def test_rejections_keep_denominator():
    x=np.arange(10.,0.,-1)
    result=top(x,np.array([np.nan]+[.1]*9),6)
    assert result["intended"]==6 and result["observed"]==5
    assert result["cash_spread"]==pytest.approx(-.1/6)


def test_matched_20d_ledger_clock():
    a,s=sample()
    y=labels(a)
    for t in [63,72,89]:
        j=np.flatnonzero(a.valid[t])
        assert len(j) and np.array_equal(y(t,j,20,183),a.raw[t,j,1])
        assert y(t,j,20,t+20) is None


def test_demeaned_ranks_and_group_spread():
    g=np.repeat([0,1],10)
    x=np.arange(20.)
    y=np.r_[x[:10][::-1],x[10:][::-1]]
    assert residual(x,y,g,g,g)[0]==pytest.approx(-1)
    assert within(x,y,g)==pytest.approx(-4.5)


@pytest.mark.parametrize("arm",list(RULES["arms"]))
def test_calendar_cash_and_reproducibility(arm):
    a,s=sample()
    plans=schedule(a,s,[(61,135)],arm)
    buckets=plans[0][2]
    assert len(buckets)==(4 if arm=="R2" else 1)
    for k,dates in enumerate(buckets):
        assert list(dates)==list(range(61+5*k,136,20))
    nav={}
    b,_=run_path(a.p,plans,quotes={},real_nav=nav)
    assert b["ledger_error_fen"]==0 and not b["holding_errors"]
    assert nav[61,0]==round(20000000*.85/6/len(buckets))
    first,_=run_path(a.p,plans,seed=310012,quotes={},real_nav=nav)
    second,_=run_path(a.p,plans,seed=310012,quotes={},real_nav=nav)
    assert first==second and not first["holding_errors"]
