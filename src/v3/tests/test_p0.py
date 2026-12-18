"""Offline controls for eligibility, timing, matched substitutes and invariants."""
from types import SimpleNamespace
import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from src.v3.backtest.execution import attribute, replay
from src.v3.backtest.ledger import Ledger, Order, Quote
from src.v3.exam import certify, exp0, grading, placebo
from src.v3.exam.data import load
from src.v3.exam.scores import Scores
from src.v3.exam.tournament import cap_metrics, reconcile
from src.v3.routes.models import generate, truncation_check
from src.v3.routes.panel import Panel


@pytest.fixture(scope="module")
def panel():
    return Panel(load("pilot"))


def test_independent_denominators(panel):
    p=panel.p
    ref=dict(sessions=p.days+["2025-01-02"],securities=[
        dict(symbol="111111.SZ",list_date="2024-01-01",delist_date="2024-12-31")])
    c=certify.coverage(p,ref,[])
    assert c["missing_tasks"][0]["days"]==242 and c["delisted"]["rate"]==0
    assert c["total"]["due"]==242 and not c["calendar_match"]
    assert c["extra_symbols"]==[]


def test_qualifications_and_no_pilot_upgrade():
    group={"due":100,"st_known":100,"rate":1.}
    cov=dict(independent=True,calendar_match=True,total=group,missing_tasks=[],extra_symbols=[],
             outside_lifecycle=0,years={"2024":group},year_board={"2024/SH":group},delisted={})
    def tier(ds="full",rate=1):
        return certify.classify(ds,cov,dict.fromkeys(certify.INDICES,True),{},rate,0,0,True)["status"]
    assert tier()=="final_certified"
    assert tier("pilot")=="engineering_smoke"
    group["st_known"]=0
    assert tier()=="research_tier1"
    assert tier(rate=.989)=="engineering_smoke"
    cov["missing_tasks"]=["missing"]
    assert tier()=="engineering_smoke"


def test_credential_cannot_be_promoted_or_reused(tmp_path,monkeypatch):
    monkeypatch.setattr(certify,"BASE",tmp_path)
    p=SimpleNamespace(quality=dict(dataset="pilot"))
    cert=dict(status="engineering_smoke",snapshot_sha256="a")
    monkeypatch.setattr(certify,"inspect",lambda _:cert.copy())
    certify.consume(p,issue=True)
    certify.consume(p)
    cert["snapshot_sha256"]="b"
    with pytest.raises(ValueError):
        certify.consume(p)
    cert["snapshot_sha256"]="a"
    file=tmp_path/"qualification/pilot.json"
    file.write_text(json.dumps(dict(cert,status="final_certified")))
    with pytest.raises(ValueError):
        certify.consume(p)


def test_common_period_not_final_grade():
    def stream(days):
        return {i:SimpleNamespace(long=True,state="fitted") for i in days}
    live,segments=grading.maturity_windows(dict(A=stream([4,5,7]),B=stream(range(9)),D={}),9)
    assert live==["A","B"] and segments==[[5,6],[8,8]]
    assert grading.aggregate({"history":{"failures":[]}})["failures"]
    paper=dict(score=99,failures=[],sessions=30,cash=0,low=0,exposure=.9)
    assert grading.aggregate(dict(history=paper,A=dict(paper,failures=["cold"]),B=paper,
                                  C=paper,D=paper,E=paper))["failures"]


def test_frozen_curve_and_tamper(tmp_path):
    result=exp0.audit()
    assert result["max_error_fen"]==0 and result["sessions"]==83 and result["wins"]==5
    assert "不可复核" in result["evidence"]["tickets"]
    (tmp_path/"three_line_backtest.json").write_text("{}")
    with pytest.raises(ValueError,match="哈希"):
        exp0.audit(tmp_path)


def test_open_is_independent_of_close():
    def run(close):
        b=Ledger(100000)
        b.step(0,"2024-03-01",{"600000.SH":Quote(1000,close,1000)},
               [Order("600000.SH",1000,"enter",1_200_000)])
        assert reconcile(b)==1
        return b.daily[0]
    first,last=run(950),run(1050)
    assert first["open_exposure"]==last["open_exposure"]
    assert first["exposure"]!=last["exposure"]


def test_disjoint_cash_waterfall():
    row=dict(open_market=40,open_nav=100,sales=8,blocked=10,wait_demand=3,lot_fen=9)
    attribute(row,.7,6,True)
    assert row["idle_fen"]==dict(active=30,blocked=10,waiting=8,lots=9,other=3)
    attribute(row,.2,0,True)
    assert row["over_target_fen"]==20 and sum(row["idle_fen"].values())==60


def test_unknown_held_day_fails(panel):
    p=panel.p
    t,j=np.argwhere(~np.isfinite(p.close))[0]
    row=dict(date=p.days[t],holdings={p.symbols[j]:[100,100]})
    assert certify.holding_errors(p,SimpleNamespace(daily=[row],last=t,trades=[]))["unpriced"]==1


def test_full_panel_parquet_truncation(panel,tmp_path):
    sink=Scores(panel,"ABCD",tmp_path/"scores.parquet")
    streams,_=generate(panel,True,routes="ABCD",sink=sink)
    metrics=sink.finish(streams)
    assert metrics["rows"]==120*242*4
    assert truncation_check(panel,streams,True,"learn",sink)["passed"]
    table=pq.read_table(sink.path,filters=[("route","=","B"),("date","=",panel.p.days[-1])])
    assert len(table)==120 and len(table)-table["score"].null_count>64
    assert table["missing_reason"].null_count+table["score"].null_count==len(table)


def test_cap_unchanged_and_ranking_exclusions():
    x=dict(path="x",net=.1)
    y=dict(path="y",net=.15)
    pair=grading.compare_caps(x,x)
    assert pair["identical"] and "约束未生效" in pair["note"]
    pairs={"5_A_E2_200000":dict(pair,eligible=True),
           "5_B_E2_200000":dict(grading.compare_caps(y,dict(y,net=.01)),eligible=True)}
    grading.reversals(pairs,False)
    assert all(r["reversal"] is None for r in pairs.values())
    grading.reversals(pairs,True)
    assert all(r["reversal"] for r in pairs.values())


def sample(locked=False):
    stocks=[f"600{i:03d}.SH" for i in range(20)]
    def quote(t,s):
        return Quote(1100 if locked else 1000,1000,1000)
    p=SimpleNamespace(days=["2024-06-03","2024-06-04","2024-06-05","2024-06-06"],
                      symbols=stocks,ids={s:i for i,s in enumerate(stocks)},sector={},actions={},
                      close=np.full((4,20),10.),adv=np.ones((4,20)),quote=quote,
                      op=np.full((4,20),10.),ref=np.full((4,20),10.),
                      halt=np.zeros((4,20),bool),factor=np.ones((4,20)))
    a=SimpleNamespace(p=p,mask=np.ones_like(p.close,bool))
    orders=[Order(s,1000,"buy",1_100_000) for s in stocks[:2]]
    held=dict.fromkeys(stocks[:2],1000)
    tape=[(1,20_000_000,.2,orders,{}),(2,20_000_000,.2,orders,held),
          (3,20_000_000,.2,[Order(s,-1000,"sell") for s in held],held)]
    return a,tape


def test_stable_slots_no_replacement_and_reproducibility():
    a,tape=sample()
    def run():
        return placebo.simulate(a,tape,200000,.20,7,{}, {})
    b,meta=run()
    assert reconcile(b)==3 and run()[1]==meta
    names=[x["symbol"] for x in b.trades]
    assert names[:2]==names[2:4]==names[4:] and len(set(names))==2
    assert not set(names)&set(a.p.symbols[:2])
    a.p.adv[1:]*=-1
    assert [x["symbol"] for x in run()[0].trades[:2]]==names[:2]


def test_no_redraw_on_limit_or_missing_industry_match():
    a,tape=sample(locked=True)
    b,m=placebo.simulate(a,tape[:1],200000,.20,10,{}, {})
    assert len(b.trades)==2 and all(o["status"]=="limit_up" for o in b.trades)
    assert not b.positions and m["industry_fen"]==0
    a.p.sector[0,a.p.symbols[0]]="独立行业"
    b,m=placebo.simulate(a,tape[:1],200000,.20,10,{}, {})
    assert len(b.trades)==1 and m["matched_fen"]*2==m["planned_fen"]


def test_200_tail_and_reconciliation():
    a,tape=sample()
    b,_=placebo.simulate(a,tape,200000,.20,0,{}, {})
    result=placebo.diagnose(a,tape,b,200000,.20,reconcile)
    assert len(set(row["seed"] for row in result["paths"]))==200
    assert result["ledger_error_fen"]==0 and result["p"]==1
    assert result==placebo.diagnose(a,tape,b,200000,.20,reconcile)


def test_participation_bridge_and_cap_paths(panel):
    streams,_=generate(panel,True,routes=("B",))
    first=replay(panel,streams["B"],"E2",200000,0,241)
    duplicate=replay(panel,streams["B"],"E2",200000,0,241)
    assert cap_metrics(first)==cap_metrics(duplicate)
    assert reconcile(first)==242 and grading.diagnostics(first)["actual_matched"] is not None
    for row in first.daily:
        assert sum(row["idle_fen"].values())==row["cash"]+row["receivable"]
def test_orphaned_substitute_exits_only_after_rejection_known():
    a,tape=sample()
    b,_=placebo.simulate(a,[tape[0],(2,20_000_000,.2,[],{})],200000,.2,7,{}, {})
    assert not b.positions and reconcile(b)==2
    assert [o["reason"] for o in b.trades[-2:]]==["slot_closed","slot_closed"]
    assert all(o["day"]==a.p.days[2] for o in b.trades[-2:])


def test_intraday_curve_uses_actual_open_not_close(panel):
    from copy import copy
    streams,_=generate(panel,True,routes=("B",))
    p=panel.p
    ref=replay(panel,streams["B"],"E0",200000,0,len(p.days)-1,allocation="fixed")
    t=next(i for i,row in enumerate(ref.daily) if row["purchases"])
    other=copy(panel)
    other.p=copy(p)
    other.p.close=p.close.copy()
    other.p.close[t]*=1.25
    b=replay(other,streams["B"],"E0",200000,0,t,allocation="fixed")
    assert ref.daily[t]["exposure"]!=b.daily[t]["exposure"]
    assert ref.daily[t]["actual_matched"]==b.daily[t]["actual_matched"]
    assert ref.daily[t]["matched"]==b.daily[t]["matched"]
