"""ASGI tests through the shared app, including v2 middleware. Never use a network socket."""
import asyncio
from pathlib import Path
import json

import pytest

from src.v2.api.app import app
from src.v3.api import router as api
from src.v3.api.export import get


@pytest.fixture(scope="module")
def pilot():
    # Pin one immutable local pilot. The public fixtures include its run ID.
    sample=Path(__file__).resolve().parents[3]/"docs/samples_v3/sample_today.json"
    if sample.is_file():
        run_id=json.loads(sample.read_text("utf8"))["run_id"]
        if (api.RUNS/run_id/"tournament.json").is_file():
            return run_id
    for path in sorted(api.RUNS.glob("[0-9]*/tournament.json"),reverse=True):
        d=json.loads(path.read_text("utf8"))
        if d["quality"]["dataset"]=="pilot" and d["checks"].get("smoke_groups")==36:
            return path.parent.name
    pytest.skip("requires an archived pilot smoke")


def request(path,params=None,method="GET"):
    return asyncio.run(get(app,"/api/v3/"+path,params,method))


def test_methods_v2_compatibility():
    paths=app.openapi()["paths"]
    assert "get" in paths["/api/v2/today"]
    assert "post" in paths["/api/v2/portfolio/calc"]
    endpoints=[k for k in paths if k.startswith("/api/v3/")]
    assert len(endpoints)==5
    assert all(set(paths[k])=={"get"} for k in endpoints)
    assert request("ledger",method="POST")[0]==405


@pytest.mark.parametrize("url",["today","ledger","lab","stocks/600519.SH","data/status"])
def test_snapshot_integrity(pilot,url):
    code,d=request(url,dict(run_id=pilot))
    assert code==200 and d["contract"]=="3.0.0" and d["dataset"]=="pilot"
    assert d["as_of"]=="2024-12-31" and d["research_only"]
    assert d["run_id"]==pilot
    if url=="today":
        assert sum(d["budget"].values())==pytest.approx(1)
        assert d["briefing"]["mode"]=="rule"
        for row in d["cards"]:
            r=row["ruler"]
            assert 0<=r["stop_x"]<r["entry_x"]<r["take_x"]<=1
    if url=="ledger":
        assert [row["capital"] for row in d["fees"]]==api.CAPS
        assert [v["session"] for v in d["checkpoints"]]==[20,60]
        assert all(v["state"]=="not_enrolled" for v in d["checkpoints"])
    if url=="data/status":
        assert d["full_status"]=="isolated" and d["sources"]


def test_inputs_no_path_or_sql_access(pilot,monkeypatch):
    import sqlite3
    def deny(*args,**kwargs):
        pytest.fail("no SQL connection allowed")
    monkeypatch.setattr(sqlite3,"connect",deny)
    for url in ("data/status","stocks/600519.SH","lab","today","ledger"):
        assert request(url,dict(run_id=pilot))[0]==200
    assert request("today",dict(run_id="../not-a-run"))[0]==422
    assert request("ledger",dict(capital=999,run_id=pilot))[0]==422
    assert request("ledger",dict(shares=109,run_id=pilot))[0]==422
    assert request("lab",dict(limit=9999,run_id=pilot))[0]==422
    assert request("stocks/boom",dict(run_id=pilot))[0]==422


def test_routes_and_candles(pilot):
    _,c=request("today",dict(run_id=pilot,route="C"))
    pro=c["cards"][0]["professional"]
    assert pro["up_probability"]+pro["down_probability"]+pro["timeout_probability"]==pytest.approx(1)
    _,d=request("today",dict(run_id=pilot,route="D"))
    assert d["state"]=="missing_industry" and not d["cards"]
    raw,adj=[request("stocks/600519.SH",dict(run_id=pilot,adjust=v))[1] for v in ("raw","qfq")]
    assert raw["candles"][-1]["close"]==adj["candles"][-1]["close"]
    assert raw["candles"][0]["close"]!=adj["candles"][0]["close"]
    assert len(raw["events"])==2 and len(raw["candles"])==242
    assert any(row["scores"]["C"] is not None for row in raw["history"])


@pytest.mark.parametrize("capital",[100000,200000,300000])
def test_all_lab_lines(pilot,capital):
    _,data=request("lab",dict(capital=capital,limit=3,run_id=pilot))
    assert [row["route"] for row in data["comparisons"]]==list("ABCD")
    for row in data["comparisons"]:
        assert len(row["curve"])==242 and len(row["replay"])<=3
        assert [v["paper"] for v in row["papers"]]==list("ABCDE")
    assert data["comparisons"][-1]["state"]=="inactive"
    assert data["comparisons"][-1]["net"] is None


def test_fees_use_ledger_boundaries():
    pre=api.fee_table("2023-08-27",25,1000)[0]
    post=api.fee_table("2023-08-28",25,1000)[0]
    assert pre["stamp"]==pytest.approx(post["stamp"]*2,abs=.01)
    assert post["breaches_limit"]
    assert api.fee_table("2024-01-02",10,100)[0]["buy_commission"]==5
