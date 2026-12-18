"""Offline tests. No contact with data services or original archives."""
from collections import Counter
import json
import os
import time

import pytest

from src.v3 import harvest as h
from src.v3.audit import merge, reconcile
from src.v3.providers import (BaseMarketProvider, CircuitError, Job, Tencent, Eastmoney,
                              Sohu, TushareProvider, bar)

J = Job("600519.SH","2024-01-01","2024-12-31")


def sample():
    return [bar("2024-01-02",10,10,11,9,100,1000,0.5)]


@pytest.fixture
def store(tmp_path,monkeypatch):
    root = tmp_path / "v3_research"
    monkeypatch.setattr(h,"ROOT",root)
    s = h.Store(root/"pilot")
    s.setup([J])
    yield s
    s.db.close()


def test_resume_after_power_loss_and_corruption(store):
    store.begin(1,"tencent")
    store.save(1,"tencent",(sample(),[(1,1,1,1,"ok","")],0))
    store.begin(1,"sohu")
    store.db.close()
    other = h.Store(store.folder)
    other.recover()
    assert other.summary()=={"pending":1}
    assert other.sources(1)=={"tencent"}
    assert other.db.execute("SELECT status FROM shards WHERE source='sohu'").fetchone()[0]=="interrupted"
    other.db.execute("UPDATE tasks SET status='done'")
    next((other.folder/"raw"/"tencent").glob("*.parquet")).write_bytes(b"corrupt")
    other.recover()
    assert not other.sources(1)
    assert other.summary()=={"pending":1}
    other.db.close()


def test_complete_network_free_resume(store, monkeypatch):
    for src in ("tencent","sohu","xdxr"):
        store.begin(1,src)
        store.save(1,src,([] if src=="xdxr" else sample(),[(1,1,1,1,"ok","")],0))
    store.db.execute("UPDATE tasks SET status='done'")
    store.db.commit()
    monkeypatch.setattr(h.Channel,"run",lambda *a:pytest.fail("duplicate request"))
    h.run(store,"pilot",True)
    assert store.summary()=={"done":1}


def test_block_and_rotation(monkeypatch):
    p=Eastmoney()
    monkeypatch.setattr(p,"get",lambda *a,**kw:{"data":None})
    c=h.Channel(p)
    rows,log,until=c.run(J)
    assert rows is None and log[-1][-2]=="trip" and until>time.time()
    assert c.run(J) is None
    assert "tdx" in h.fallback(J,{"tencent"},["eastmoney"])
    assert not h.sufficient(J,{"tencent","xdxr"})
    assert h.sufficient(J,{"sohu","xdxr","tencent"})
    c.until = time.time()-1
    monkeypatch.setattr(p,"fetch",lambda j:sample())
    assert c.run(J)[0]==sample() and c.failures==0


@pytest.mark.parametrize("status,body",[(429,"rate"),(200,"slide captcha"),(200,"")])
def test_http_breaker(status,body,monkeypatch):
    class Response:
        status_code=status
        text=body
        content=body.encode()
        def raise_for_status(self):
            pass
    p=Eastmoney()
    monkeypatch.setattr(p.session,"request",lambda *a,**kw:Response())
    with pytest.raises(CircuitError):
        p.get("local")


def test_transient_retry(monkeypatch):
    p=Tencent()
    seq=iter([False,True])
    def fetch(j):
        if not next(seq):
            raise TimeoutError()
        return sample()
    monkeypatch.setattr(p,"fetch",fetch)
    monkeypatch.setattr(h.time,"sleep",lambda t:None)
    data,log,_=h.Channel(p).run(J)
    assert data and [r[-2] for r in log]==["fail","ok"]


def test_price_and_event_audit():
    before=sample()[0]|{"qfq_close":9}
    after=bar("2024-01-03",9,10,11,9,100,1000,0.5,qfq_close=10)
    ex={"category":1,"fenhong":10,"songzhuangu":0}
    assert reconcile(before,after,ex)==(9,True)
    assert reconcile(before,after|{"qfq_close":8},ex)==(9,False)
    assert reconcile(before,after,{"songzhuangu":10})[0]==5
    raw=[before,after|{"event":json.dumps({"fh_sh":"10"})}]
    data={"tencent":raw,"sohu":[before,after],"xdxr":[{"date":after["date"],"event":json.dumps(ex)}]}
    rows,ev=merge(J.symbol,data,Counter())
    assert rows[0]["close"]==10 and len(ev)==2
    assert rows[-1]["event_agreement"] and rows[-1]["event_factor"] is None
    data["sohu"]=[before|{"close":10.08},after]
    counts=Counter()
    rows,_=merge(J.symbol,data,counts)
    assert len(rows)==1 and counts["conflict"]==1


def test_units_and_unadjusted(monkeypatch):
    p=Sohu()
    monkeypatch.setattr(p,"get",lambda *a,**kw:[{"code":"cn_600519","hq":[
        ["2024-01-02","10","10","0","0","9","11","20","2","1.2%"]]}])
    r=h.validate(J,p.fetch(J))[0]
    assert (r["volume"],r["amount"],r["turn"])==(2000,20000,1.2)
    p=Tencent()
    monkeypatch.setattr(p,"get",lambda *a,**kw:{"data":{"sh600519":{"day":[
        ["2024-01-02","10","10","11","9","20"]]}}})
    assert p.fetch(J)[0]["qfq_close"] is None


def test_protection(store,tmp_path):
    for p in [tmp_path/"data/v2/bars_daily/dev/foo.parquet", tmp_path/"v1/test",
              h.ROOT/".."/"outside"]:
        with pytest.raises(ValueError):
            h.atomic(p,b"x")
        assert not p.exists()
    outside=tmp_path/"original"
    outside.write_bytes(b"unchanged")
    linked=store.folder/"linked"
    os.link(outside,linked)
    with pytest.raises(ValueError):
        h.atomic(linked,b"changed")
    assert outside.read_bytes()==b"unchanged"


def test_calendar_guards():
    for day in ["2023-12-31","2025-01-01"]:
        with pytest.raises(ValueError):
            h.validate(J,[sample()[0]|{"date":day}])
    with pytest.raises(ValueError):
        h.validate(Job(J.symbol,J.start,"2099-01-01"),sample())
    with pytest.raises(ValueError):
        h.validate(J,sample()*2)
    with pytest.raises(ValueError):
        h.validate(J,[sample()[0]|{"amount":9999999}])


def test_permissions(monkeypatch):
    monkeypatch.setenv("TUSHARE_TOKEN","test")
    p=TushareProvider()
    monkeypatch.setattr(p,"get",lambda *a,**kw: {"code":2002})
    with pytest.raises(CircuitError):
        p.fetch(J)
    assert p.permissions=={"daily":False}


def test_running_scheduler_falls_back_and_keeps_base(store,monkeypatch):
    calls=[]
    def fake(self,j):
        calls.append(self.name)
        if self.name=="sohu":
            raise CircuitError("simulated outage",500)
        if self.name=="xdxr":
            return []
        return sample()
    for cls in h.SOURCES:
        monkeypatch.setattr(cls,"fetch",fake)
    h.run(store,"full",True)
    assert calls.count("tencent")==1 and "eastmoney" in calls
    assert store.summary()=={"done":1}
    assert store.sources(1)>={"tencent","eastmoney","xdxr"}
    assert store.db.execute("SELECT until FROM circuits WHERE source='sohu'").fetchone()[0]>time.time()+480


def test_missing_event_feed_retries_only_missing(store,monkeypatch):
    calls=[]
    def fake(self,j):
        calls.append(self.name)
        if self.name=="xdxr" and calls.count("xdxr")==1:
            raise h.Empty("event service unavailable")
        return [] if self.name=="xdxr" else sample()
    for cls in h.SOURCES:
        monkeypatch.setattr(cls,"fetch",fake)
    h.run(store,"full",True)
    assert store.summary()=={"partial":1}
    h.run(store,"full",True)
    assert store.summary()=={"done":1}
    assert Counter(calls)=={"tencent":1,"sohu":1,"xdxr":2}


def test_xdxr_reuses_events_without_mixing_years(monkeypatch):
    from src.v3.providers import Xdxr
    p=Xdxr()
    calls=[]
    def respond(*a):
        calls.append(a)
        return [dict(year=y,month=4,day=1,category=1) for y in (2023,2024)]
    monkeypatch.setattr(p,"call",respond)
    assert [r["date"] for r in p.fetch(J)]==["2024-04-01"]
    assert [r["date"] for r in p.fetch(Job(J.symbol,"2023-01-01","2023-12-31"))]==["2023-04-01"]
    assert len(calls)==1


def test_ex_factor_controlled_by_reconciliation():
    prev=bar("2024-01-02",10,10,10,10,100,qfq_close=9)
    mid=bar("2024-01-03",11,11,11,11,100,qfq_close=10)
    ex=bar("2024-01-04",10,10,10,10,100,qfq_close=10,event=json.dumps({"fh_sh":"10"}))
    data={"tencent":[prev,mid,ex],"xdxr":[dict(date=ex["date"],event=json.dumps(
        dict(category=1,fenhong=10)))]}
    rows,_=merge(J.symbol,data,Counter())
    assert rows[-1]["ex_check"] and rows[-1]["event_factor"]==pytest.approx(1.1)
    ex["qfq_close"]=9
    rows,_=merge(J.symbol,data,Counter())
    assert rows[-1]["ex_check"] is False and rows[-1]["event_factor"] is None


def test_full_plan_is_only_local_metadata_and_bounded(monkeypatch):
    monkeypatch.setattr(h.pd,"read_parquet",lambda path:h.pd.DataFrame([
        dict(symbol="000001.SZ",status="delisted",list_date="2018-05-02",delist_date="2019-03-01")]))
    jobs=h.plan("full","2020-02-01")
    assert [(j.start,j.end) for j in jobs if j.kind=="stock"]==[
        ("2018-05-02","2018-12-31"),("2019-01-01","2019-03-01")]
    assert len([j for j in jobs if j.kind=="index"])==15


def test_audit_uses_local_shards_and_reports_missing_sessions(store,monkeypatch):
    from src.v3 import report
    store.setup([Job("000300.SH",J.start,J.end,"index","index")])
    for i,rows in [(1,sample()),(2,sample()+[sample()[0]|{"date":"2024-01-03"}])]:
        store.begin(i,"tencent")
        store.save(i,"tencent",(rows,[(1,1,1,len(rows),"ok","")],0))
    store.db.execute("INSERT INTO runs VALUES(1,1,2)")
    store.db.commit()
    monkeypatch.setattr(report,"plan",lambda *a:[J])
    s=report.build(store,"pilot")
    assert s["calendar_coverage"]==0.5
    assert s["unclassified_calendar_gaps"]=={J.symbol:["2024-01-03"]}
    assert not s["tier1"]


def test_business_empty_never_trips_channel_breaker(monkeypatch):
    """A per-symbol Empty (no such stock / no rows in range) is a data fact,
    not a channel-health signal: repeated Empty must not open the breaker."""
    from src.v3.providers import Sohu
    p = Sohu()
    calls = []
    def fake_fetch(j):
        calls.append(j.symbol)
        raise h.Empty("no matching stock")
    monkeypatch.setattr(p, "fetch", fake_fetch)
    monkeypatch.setattr(h.time, "sleep", lambda t: None)
    c = h.Channel(p)
    for i in range(4):
        rows, log, until = c.run(Job(f"00000{i}.SZ", J.start, J.end))
        assert rows is None and until == 0
        assert log[-1][-2] == "fail" and log[-1][-1].startswith("Empty")
    assert c.failures == 0 and c.ready()


def test_circuit_errors_still_trip_the_channel(monkeypatch):
    """Real network/rate-limit/server failures still open the breaker."""
    from src.v3.providers import Sohu
    p = Sohu()
    monkeypatch.setattr(p, "fetch", lambda j: (_ for _ in ()).throw(
        CircuitError("blocked HTTP 429")))
    monkeypatch.setattr(h.time, "sleep", lambda t: None)
    c = h.Channel(p)
    rows, log, until = c.run(Job("000001.SZ", J.start, J.end))
    assert rows is None and log[-1][-2] == "trip" and until > time.time()
    assert not c.ready()
