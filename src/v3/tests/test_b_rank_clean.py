"""Strict causal replays, holder-vs-price terms, immutable execution controls."""
from collections import Counter
import json
import numpy as np
import pytest
from src.v3.audit import merge,carry
from src.v3.b_rank_clean.evidence import REVIEW,EXTRA
from src.v3.holding_evidence import step_reference
from src.v3.b_rank_clean.experiment import decomposition
from src.v3.b_rank_validation.rotation import schedule,run_path
from src.v3.tests.test_b_rank_validation import sample

SYMBOL="600001.SH"


def price(d):
    return dict(date=d,open=10.,high=10.,low=10.,close=10.,volume=100.)


def event(d):
    return dict(date=d,event=json.dumps(dict(category=1,fenhong=1.,songzhuangu=3.)))


def test_unpriced_effect_starts_at_effective_date_only():
    z={"sohu":[price(x) for x in ["2022-01-04","2022-05-06","2022-08-04"]],
       "xdxr":[event("2022-07-01")]}
    rows,_=merge(SYMBOL,z,Counter())
    assert [r["event_factor"] for r in rows]==[1.,1.,None]
    prev,_=merge(SYMBOL,z,Counter(),legacy=True)
    assert [r["event_factor"] for r in prev]==[None]*3
    for r in rows:
        part={k:[x for x in series if x["date"]<=r["date"]] for k,series in z.items()}
        assert merge(SYMBOL,part,Counter())[0][-1]==r


def test_trailing_action_blocks_next_year_not_last_mark():
    rows,events=merge(SYMBOL,{"sohu":[price("2021-12-29")],"xdxr":[event("2021-12-30")]},Counter())
    anchor=carry(rows,events)
    assert rows[-1]["event_factor"]==1 and anchor["event_factor"] is None
    assert merge(SYMBOL,{"sohu":[price("2022-01-04")],"xdxr":[]},Counter(),anchor)[0][0]["event_factor"] is None


def test_failed_action_cannot_recover_or_retroactively_invalidate():
    z={"sohu":[price(d) for d in ["2022-01-04","2022-02-07","2022-04-07"]],
       "xdxr":[event("2022-02-07")],
       "sina_factor":[dict(date="2022-01-04",divisor=2.),dict(date="2022-02-07",divisor=1.9)]}
    rows,_=merge(SYMBOL,z,Counter())
    assert not rows[1]["ex_check"]
    assert [r["event_factor"] for r in rows]==[1.,None,None]


def test_differentiated_dividend_requires_exact_step():
    assert step_reference(20.15,.51,0,20.15,19.64)==pytest.approx(19.64)
    with pytest.raises(ValueError):
        step_reference(20.15,.526,0,20.15,19.64)
    assert len({tuple(x.split()[:2]) for x in (REVIEW+"\n"+EXTRA).splitlines()})==33


@pytest.mark.parametrize("arm",["R1","R2","R3","R4"])
def test_observation_does_not_change_execution(arm):
    a,s=sample()
    plans=schedule(a,s,[(61,135),(140,165)],arm)
    ref=[]
    nav={}
    for seed in (None,310001):
        control,x=run_path(a.p,plans,seed,{},nav)
        traced,y=decomposition(a.p,plans,run_path,ref)(a.p,plans,seed,{},nav)
        info=traced.pop("trace")
        assert control==traced and np.array_equal(x,y)
        if seed is not None:
            assert sum(info["mae_contributions"].values())==pytest.approx(abs(ref[0]-x).mean())
