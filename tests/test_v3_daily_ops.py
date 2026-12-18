"""Deterministic dry-run checks. No feeds or trade execution."""
from types import SimpleNamespace
import json

import jsonschema
import numpy as np
import pytest

from src.v3.daily_ops import report
from src.v3.daily_ops.contracts import PLAN,PORTFOLIO,validate
from src.v3.daily_ops.engine import decide
from src.v3.daily_ops.rules import buy_size,charges,sellable
from src.v3.daily_ops.snapshot import forecast,prefix,validate_book
from src.v3.exam.data import Market,load
from src.v3.routes.models import Signal

S="600001.SH"
OLD="000001.SZ"
DATES=["2024-12-25","2024-12-26","2024-12-27","2024-12-30"]
DAY=DATES[2]


def setup_case(cash=15000,held=False):
    p=Market(DATES[:3],[S,OLD])
    p.close[:]=p.ref[:]=10
    p.st[:]=0
    p.amount[:]=1e8
    p.exit_only=np.zeros_like(p.halt)
    p.adv=p.amount.copy()
    a=SimpleNamespace(p=p,mask=np.ones_like(p.halt),atr=np.ones_like(p.op)*.25,
          ret=np.zeros_like(p.op),x=np.ones((3,2,12)),weather=[.3]*3,sector_start=3,
          matured=lambda _:np.array([],int))
    sig=Signal({S:1},{S:.04},{S:"B"},(.7,0.,.3),0.,False,False,route="C",
               state="prior",details={S:dict(risk=.05)})
    state=dict(as_of_date=DAY,cash=cash,capital_tier=15000,holdings=[],
               risk_preferences=dict(max_exposure=.7,max_position=.2,stop_loss=.07,take_profit=.15))
    if held:
        state["holdings"].append(dict(symbol=OLD,shares=100,avg_cost=12,buy_date=DAY))
    return state,a,sig


def run(case,rule="E1",gate=False,previous=None):
    state,a,sig=case
    return decide(state,rule,gate,a,{1:previous or sig,2:sig},sig,{S:dict(score=.04)},
                  DATES,{S:"测试甲",OLD:"测试乙"},dict(reference_sha256="ref",manifest_sha256="pit"))


def test_lot_and_fees():
    assert buy_size(S,1000,100500,DAY)==0
    assert buy_size(S,1000,100501,DAY)==100
    assert buy_size("688001.SH",1000,150000,DAY)==0
    assert buy_size("688001.SH",1000,250000,DAY)==200
    px,flow,item=charges(DAY,1000,100,"SELL")
    assert px==9.99 and flow==993.49
    assert item==dict(commission=5.,stamp_tax=.5,transfer=.01,slippage=1.,
                      total_friction=6.51,round_trip_friction=12.52)


def test_t1_same_session_locked_and_weekend_release():
    assert sellable(500,2,2,S)==(0,"T1")
    assert sellable(500,2,3,S)==(500,None)
    assert sellable(135,1,2,S)==(100,None)
    v=run(setup_case(100,True))
    assert v["next_trade_date"]=="2024-12-30"
    assert [c["action"] for c in v["beginner_guide"]]==["SELL"]
    assert v["pro_diagnostics"]["reserved_cash"]==0


@pytest.mark.parametrize("field,value,code",[("st",1,"ST"),("st",-1,"unknown"),("halt",True,"halt"),
          ("close",11,"limit_up"),("close",9,"limit_down"),("exit_only",True,"delisting")])
def test_buy_guards_even_with_positive_signal(field,value,code):
    case=setup_case()
    getattr(case[1].p,field)[2,0]=value
    v=run(case)
    assert v["beginner_guide"]==[]
    assert code in {r["code"] for r in v["pro_diagnostics"]["blocked"]}


@pytest.mark.parametrize("st",[-1,1])
def test_warning_does_not_lock_exit(st):
    case=setup_case(500,True)
    case[1].p.st[2,1]=st
    assert run(case)["beginner_guide"][0]["action"]=="SELL"
    case[1].p.halt[2,1]=True
    assert run(case)["beginner_guide"][0]["action"]=="HOLD"


def test_cash_and_risk_brakes():
    for cash in (0,5,100):
        assert run(setup_case(cash))["beginner_guide"]==[]
    case=setup_case()
    case[1].weather[2]=0
    assert run(case)["action_summary"]=="CASH_DEFENSE"
    case[1].weather[2]=.6
    case[2].ranks.clear()
    assert not run(case)["beginner_guide"]


def test_swap_gate_cannot_override_stop_or_invent_edge():
    case=setup_case(49000,True)
    v=run(case,"E2",True)
    assert v["beginner_guide"][0]["action"]=="SELL"
    h=case[0]["holdings"][0]
    h.update(buy_date=DATES[0],avg_cost=10)
    # Previous day is not a weekly review. Supply a previous Friday.
    case[1].p.days[1]="2024-12-20"
    case[1].p.days[0]="2024-12-19"
    h["buy_date"]="2024-12-19"
    result=decide(case[0],"E2",True,case[1],{1:case[2]},case[2],{S:dict(score=.04)},
                  case[1].p.days+[DATES[-1]],{},dict(reference_sha256="ref",manifest_sha256="pit"))
    assert result["pro_diagnostics"]["swap_checks"][0]["allowed"] is False
    assert not any(c["action"]=="SELL" for c in result["beginner_guide"])


def test_contract_replay_and_prices():
    for schema in (PORTFOLIO,PLAN):
        jsonschema.Draft202012Validator.check_schema(schema)
    case=setup_case()
    validate(PORTFOLIO,case[0])
    v=run(case)
    assert v==run(setup_case())
    assert v["action_summary"]=="BUY"
    c=v["beginner_guide"][0]
    assert c["card_id"]==v["pro_diagnostics"]["top10"][0]["card_id"]
    assert c["stop_price"]<c["limit_range"]["low"]<=c["estimated_price"]<=c["limit_range"]["high"]<c["take_price"]
    assert 0<-c["estimated_cash_change"]<=c["required_cash"]<=3000
    assert "不构成投资建议" in report.markdown(v)
    c["shares"]=99
    with pytest.raises(jsonschema.ValidationError):
        validate(PLAN,v)
    v=run(setup_case())
    del v["pro_diagnostics"]["blocked"]
    with pytest.raises(jsonschema.ValidationError):
        validate(PLAN,v)


def test_book_mismatches_fail_closed():
    state=setup_case(5000,True)[0]
    def check():
        validate_book(state,DAY,15000,DATES,[S,OLD])
    check()
    state["holdings"][0]["buy_date"]=DATES[-1]
    with pytest.raises(ValueError):
        check()
    state["holdings"][0]["buy_date"]=DAY
    state["holdings"]*=2
    with pytest.raises(ValueError):
        check()
    state["cash"]=-1
    with pytest.raises(jsonschema.ValidationError):
        check()


def test_no_future_suffix_changes_signals():
    m=load("pilot")
    m.st[:]=0
    day=m.days[125]
    def get():
        p=prefix(m,day)
        a,_,sig,scores=forecast(p,"B")
        assert scores and p.days[-1]==day
        assert (a.mat[a.matured(125)]+5<125).all()
        return sig,scores,a.weather[-1],a.x[-1].tobytes()
    initial=get()
    m.close[126:]=999999
    m.index["000300.SH"][126:]=1
    m.st[126:]=1
    m.halt[126:]=True
    assert get()==initial


def test_paths_reject_outside_directory():
    with pytest.raises(ValueError):
        report.local("data/v3_research/other/in.json")
    with pytest.raises(ValueError):
        report.local(report.ROOT/".."/"in.json")
