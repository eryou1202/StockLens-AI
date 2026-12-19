"""Offline fund mechanics and archive invariants, never touch equity feeds."""
import json

import pytest

from src.v3.etf import sources
from src.v3.etf.benchmarks import simulate,verify_prefix,LINES,friction_gate
from src.v3.etf.data import build,load,limit_pct,make_rows
from src.v3.etf.ledger import FundBook,afford,charges
from src.v3.etf.sources import ROOT,sha

S="510300.SH"
T="511880.SH"


def bar(px=10.,ref=10.,tradable=True):
    return dict(open=px,close=px,reference=ref,limit_pct=.10,tradable=tradable)


def book(strict=False,events=None,capital=15000):
    meta={s:dict(list_date="2018-01-02",settlement_rule=r,events=events or {})
          for s,r in [(S,"T+1"),(T,"T+0")]}
    return FundBook(capital,meta,slip=0,strict=strict)


def test_fund_fees_lot_and_low_commission():
    assert charges(100000)==dict(commission=500,stamp=0,transfer=0)
    assert charges(10000000)==dict(commission=3000,stamp=0,transfer=0)
    assert charges(100000,100,0)["commission"]==10
    assert afford(100000,1000499)==0 and afford(100000,1000500)==100
    assert afford(100000,1500000)==100


@pytest.mark.parametrize("strict,s,can_sell",[(False,S,False),(False,T,True),(True,T,False)])
def test_settlement(strict,s,can_sell):
    b=book(strict)
    b.begin("2020-01-02",{})
    assert b.trade(s,199,bar())==100
    assert b.trade(s,-100,bar())==(-100 if can_sell else 0)
    b.close({s:bar()})
    if not can_sell:
        b.begin("2020-01-03",{})
        assert b.trade(s,-100,bar())==-100
        b.close({})
    assert b.cash==1499000 and all(not t["stamp"] and not t["transfer"] for t in b.trades)


def test_split_ceil_dividend_receivable_pay_and_no_reinvestment():
    events={"2020-01-03":dict(type="split",ratio="1.14539"),
            "2020-01-06":dict(type="dividend",cash_per_unit=".12",pay="2020-01-08")}
    b=book(events=events)
    b.begin("2020-01-02",{})
    b.trade(S,100,bar())
    b.close({S:bar()})
    b.begin("2020-01-03",{})
    b.close({S:bar(8.731)})
    assert b.units[S]==115
    b.begin("2020-01-06",{})
    assert b.due["2020-01-08"]==1380
    assert b.trade(S,-115,bar(8.611,8.611))==-115
    b.close({})
    before=b.nav
    b.begin("2020-01-08",{})
    b.close({})
    assert b.cash==before==b.nav
    assert b.history[-1]["paid"]==1380 and b.history[-1]["receivable"]==0
    assert all(r["ledger_error_fen"]==0 for r in b.history)


def test_limit_halt_before_listing_and_proceeds():
    b=book(capital=1005)
    b.begin("2017-12-29",{})
    assert b.trade(S,100,bar())==0
    b.close({})
    b.begin("2018-01-02",{})
    assert not b.trade(S,100,bar(11))
    assert not b.trade(S,100,bar(tradable=False))
    assert b.trade(S,100,bar())==100
    b.close({S:bar()})
    b.begin("2018-01-03",{})
    assert not b.trade(S,-100,bar(9))
    assert b.trade(S,-100,bar())==-100
    assert not b.trade(T,100,bar(8,8))
    b.close({})
    assert set(b.blocked)=={"before_listing","limit_up","halt_or_missing","limit_down","cash_or_lot"}


def test_rebase_only_at_ex_date():
    days=["2022-01-12","2022-01-13","2022-01-14"]
    def price(v):
        return dict(open=v,close=v,low=v,high=v,volume=100)
    events={days[2]:dict(ratio="5")}
    data={days[0]:price("5"),days[2]:price("1")}
    rows=list(make_rows("513100.SH",days,data,events))
    assert rows[1]["close"] is None and not rows[1]["tradable"]
    assert rows[0]["close"]==5 and rows[2]["close"]==1
    assert rows[2]["total_return_index"]==rows[0]["total_return_index"]
    assert list(make_rows("513180.SH",["2020-01-02"],{},{}))==[]
    assert limit_pct("159915.SZ","2020-08-21")==.1
    assert limit_pct("159915.SZ","2020-08-24")==.2


def test_friction_gate_preserves_risk_exit():
    b=book()
    bids={"a":-100,"b":100,"c":-100}
    assert friction_gate(b,bids,{k:bar() for k in bids},{"a":.01,"b":.011,"c":-.03})=={"c":-100}


@pytest.mark.parametrize("line",LINES)
def test_seeded_prefix(line):
    market,meta=load()
    b=simulate(market,meta,line,15000)
    assert len(verify_prefix(market,meta,line,15000,b))==3
    assert all(r["date"]>=meta[s]["list_date"] for r in b.history for s in r["holdings"])


def test_evidence_replay_is_byte_identical(monkeypatch):
    def reject(*args,**kwargs):
        pytest.fail("unexpected network")
    monkeypatch.setattr(sources.requests.Session,"get",reject)
    manifest=ROOT/"etf_manifest.json"
    def digests():
        files=list(json.loads(manifest.read_bytes())["files"])+[manifest.name]
        return {name:sha((ROOT/name).read_bytes()) for name in files}
    before=digests()
    build(offline=True)
    assert before==digests()
    assert len(json.loads((ROOT/"etf_meta.json").read_bytes()))==14


def test_replay_fails_on_missing_evidence():
    with pytest.raises(FileNotFoundError):
        sources.Cache(True).get("unavailable_fixture","https://invalid.invalid/",lambda b:True)
