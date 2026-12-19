"""Regression tests for documentary proofs and the native cash optimum."""
from types import SimpleNamespace
from copy import deepcopy
import pytest
import numpy as np

from src.v3.exam.data import Market,Action
from src.v3.exam.certify import holding_errors
from src.v3.holding_evidence import step_reference, verified_files, NOTICES
from src.v3.routes.models import optimal


def fixture():
    p=Market(["2026-03-27","2026-03-30","2026-03-31","2026-04-01"],["X"])
    p.factor[0,0]=1
    p.close[0,0]=12
    p.halt[1,0]=True
    p.actions[2]["X"]=Action(delist=True)
    p.terminal_evidence={"X":(0,2,1200)}
    action=dict(symbol="X",dividend=0,bonus=0,delist=True)
    rows=[dict(date=d,holdings={"X":[100,1200]},frozen=120000,delta=0,
               actions=[action] if t==2 else []) for t,d in enumerate(p.days)]
    return p,SimpleNamespace(last=3,daily=rows,trades=[],zero=False)


def test_frozen_requires_exact_notice_and_continuity():
    p,b=fixture()
    assert not holding_errors(p,b)
    del p.terminal_evidence
    assert holding_errors(p,b)=={"unpriced":2}


@pytest.mark.parametrize("fault",["gap","quantity","mark","action","redemption","unfrozen","fill","late","break"])
def test_unwitnessed_terminal_positions_block(fault):
    p,b=fixture()
    if fault=="gap":
        p.halt[1,0]=False
    if fault=="quantity":
        b.daily[3]["holdings"]["X"][0]=200
    if fault=="mark":
        b.daily[3]["holdings"]["X"][1]=1201
    if fault=="action":
        b.daily[2]["actions"]=[]
    if fault=="redemption":
        b.daily[2]["actions"][0]["recovery"]=1
    if fault=="unfrozen":
        b.daily[3]["frozen"]=0
    if fault=="fill":
        b.trades=[dict(status="filled",symbol="X",day=p.days[2])]
    if fault=="late":
        b.daily=b.daily[1:]
    if fault=="break":
        b.daily[3]["holdings"]={}
    assert holding_errors(p,b)


def test_zero_stress_has_no_recovery():
    p,b=fixture()
    b.zero=True
    b.daily[2]["actions"][0].update(liquidated=True,recovery=0)
    for row in b.daily[2:]:
        row["holdings"]={}
    assert not holding_errors(p,b)
    b.daily[2]["actions"][0]["recovery"]=1
    assert holding_errors(p,b)["terminal_custody"]


def test_verified_stop_never_permits_a_fill():
    p,b=fixture()
    b.trades=[dict(status="filled",symbol="X",day=p.days[1])]
    assert holding_errors(p,b)["invalid_fill"]==1


def test_holder_distribution_is_not_ex_reference():
    a,b=1.4106647887664,1.0029824870684
    assert step_reference(43.44,.2490049,.3984079,a,b)==pytest.approx(30.885834598)
    with pytest.raises(ValueError):
        step_reference(43.44,.25,.4,a,b)
    assert step_reference(4.13,.006,0,1.0065748382472,1.0051125019205)==pytest.approx(4.124)
    with pytest.raises(ValueError):
        step_reference(4.13,.006,0,1.,1.)


def test_corrupted_notice_fails_closed(tmp_path):
    (tmp_path/next(iter(NOTICES))).write_bytes(b"wrong")
    with pytest.raises(ValueError):
        verified_files(tmp_path)


def test_empty_is_not_an_absorbing_state():
    cov=np.eye(2)*.01
    empty=optimal(np.array([-.01,.002895]),cov,np.zeros(2))
    assert not empty.any()
    assert optimal(np.array([.0032,.002895]),cov,empty)[0]>0
