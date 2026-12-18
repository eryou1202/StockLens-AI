"""Pure offline tests for availability, portfolio restrictions and optionality."""
import json
import sys

import numpy as np
import pytest

from scripts import v3_tournament
from src.v3.backtest.ledger import Action, Ledger, Order
from src.v3.exam import pit, tournament
from src.v3.exam.data import Market
from src.v3.exam.pit_build import effective, life, status, timeline
from src.v3.routes.diffusion import groups

DAYS=["2024-04-08","2024-04-09","2024-04-10","2024-04-11"]
S="600112.SH"
DEAD="000022.SZ"


def industry(start=1,end=2,name="K",static=False):
    return dict(symbol=S,effective_date=DAYS[start],end_date=DAYS[end],industry=name,
                published_date=DAYS[start-1],is_static_fallback=static)


def warning(i,state):
    return dict(symbol=S,effective_date=DAYS[i],end_date=DAYS[i],state=state,
                known_at=DAYS[i] if state!="unknown" else None)


def test_no_future_classification_no_static_or_inner_join():
    m=Market(DAYS,[S,DEAD])
    m.actions[3][DEAD]=Action(delist=True)
    pit.overlay(m,[industry(),industry(3,3,"F"),dict(industry(static=True),symbol=DEAD)],[])
    assert [m.sector.get((i,S)) for i in range(4)]==[None,"K","K","F"]
    assert not m.truncate(1).sector
    assert m.truncate(3).sector.get((3,S)) is None
    assert m.truncate(3).sector.get((2,S))=="K"
    assert list(groups(m,1,[0,1]))==["K"]
    assert m.symbols==[S,DEAD] and m.actions[3][DEAD].delist
    assert m.sector.get((1,DEAD)) is None


def test_late_or_overlapping_records_rejected():
    m=Market(DAYS,[S])
    with pytest.raises(ValueError):
        pit.overlay(m,[dict(industry(),published_date=DAYS[1])],[])
    with pytest.raises(ValueError):
        pit.overlay(m,[industry(),industry(2,3)],[])
    with pytest.raises(ValueError):
        pit.overlay(m,[],[dict(warning(1,"normal"),known_at=DAYS[2])])


def test_conflict_and_unknown_never_become_normal():
    m=Market(DAYS,[S,DEAD])
    m.st[0,0]=0
    x=pit.overlay(m,[],[warning(0,"*ST"),warning(1,"unknown"),warning(3,"ST")])
    assert x["conflict_days"]==1 and m.st[:,0].tolist()==[-1,-1,-1,1]
    assert (m.st[:,1]==-1).all()


def test_refuse_new_risk_but_allow_exit_and_reconcile():
    m=Market(DAYS,[S])
    m.op[:]=m.ref[:]=m.close[:]=10.
    m.adv=np.full_like(m.op,1e8)
    pit.overlay(m,[],[warning(i,state) for i,state in enumerate(("unknown","normal","delisting","*ST"))])
    book=Ledger()
    for i,day in enumerate(DAYS):
        quote=m.quote(i,S)
        book.step(i,day,{S:quote},[Order(S,-100 if i==2 else 100,"test",budget=110000 if i!=2 else 0)])
        if i==2:
            assert quote.exit_only and not quote.st
    assert [x["status"] for x in book.trades]==["st_or_unknown","filled","filled","st_or_unknown"]
    assert not book.positions and tournament.reconcile(book)==4


def test_intervals_unknown_gap_and_event_order():
    def event(i,state,kind="exchange_change"):
        return dict(day=DAYS[i],source_effective=DAYS[i],announced=DAYS[i],
                    source="mock",kind=kind,state=state,priority=3)
    ev=[event(3,"unknown","missing_pdf"),event(2,"normal","snapshot_seed"),event(1,"ST")]
    rows=list(timeline(DAYS,S,0,4,ev))
    assert [r["state"] for r in rows]==["unknown","ST","unknown"]
    assert rows[0]["is_st"] is None and rows[1]["end_date"]==DAYS[2]
    assert rows[-1]["is_st"] is None
    assert life(dict(sessions=DAYS,securities=[dict(symbol=S,list_date=DAYS[1],delist_date=DAYS[2])]))[S]==(1,3)


def test_effective_dates_and_name_parsing():
    assert effective("实施风险警示起始日:2024年4月9日","实施风险警示",DAYS[0])==DAYS[1]
    assert effective("2020年6月6日实施","实施风险警示",DAYS[0]) is None
    assert [status(s) for s in ["","普通","ST中珠","*ST通葡","S*ST股","退市运盛","中弘退"]]==[
        "unknown","normal","ST","*ST","*ST","delisting","delisting"]


def test_default_args_byte_exact_and_no_sidecars(monkeypatch):
    monkeypatch.setattr(sys,"argv",["v3_tournament.py","--smoke","--paired-caps","--placebo"])
    captured=[]
    monkeypatch.setattr(tournament,"run",lambda args:captured.append(vars(args)))
    monkeypatch.setattr(pit,"attach",lambda *a:pytest.fail("unexpected PIT read"))
    v3_tournament.main()
    expected=(b'{"dataset":"pilot","smoke":true,"routes":["A","B","C","D"],"experiment":"all",'
              b'"cap":0.2,"gate":"learn","action":"run","paired_caps":true,"placebo":true}')
    assert json.dumps(captured[0],separators=(",",":")).encode()==expected


def test_reject_unknown_directory_before_io(monkeypatch):
    monkeypatch.setattr(pit,"safe",lambda p:pytest.fail("unexpected filesystem access"))
    with pytest.raises(ValueError):
        pit.directory("data/v3_research/other")


def test_reject_tampered_sidecar(tmp_path,monkeypatch):
    (tmp_path/"pit_manifest.json").write_text(json.dumps(
        dict(schema=1,reference_sha256=pit.sha(b"ref"),files={"industry_audit.json":"bad"})))
    (tmp_path/"ref").write_bytes(b"ref")
    (tmp_path/"industry_audit.json").write_bytes(b"changed")
    monkeypatch.setattr(pit,"directory",lambda value:tmp_path)
    monkeypatch.setattr(pit,"safe",lambda p:p)
    monkeypatch.setattr(pit,"REFERENCE",tmp_path/"ref")
    with pytest.raises(ValueError,match="哈希"):
        pit.attach(Market(DAYS,[S]),"mock")
