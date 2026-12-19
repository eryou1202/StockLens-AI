"""Offline stock repair rehearsal, including immutable original bars."""
from collections import Counter
import json

import pytest
from src.v3 import harvest as h, repair as r, report
from src.v3.audit import merge
from src.v3.providers import Job, bar

DAYS=["2018-01-02","2018-01-03"]
J=Job("002121.SZ",DAYS[0],DAYS[1],group="active")
BARS=[bar(d,v,v,v,v,100,100*v,1) for d,v in zip(DAYS,[10.,9.])]
EX=[dict(date=DAYS[1],event=json.dumps(dict(category=1,fenhong=10)))]
FAC=[dict(date=d,divisor=v) for d,v in zip(DAYS,[10/9,1.])]


@pytest.fixture
def setup(tmp_path,monkeypatch):
    root=tmp_path/"research"
    monkeypatch.setattr(h,"ROOT",root)
    store=h.Store(root/"full")
    h.atomic(root/"qualification/reference.json",dict(start=J.start,end=J.end,sessions=DAYS,
             securities=[dict(symbol=J.symbol,list_date=J.start,delist_date=None)]))
    store.setup([J]+[Job(s,J.start,J.end,"index","index") for s in h.INDEX])
    for i in range(2,7):
        r.save(store,i,"tencent",BARS[:1],[(0,1,1,1,"ok","")])
    for src,rows in [("sohu",BARS),("xdxr",EX)]:
        r.save(store,1,src,rows,[(0,1,1,len(rows),"ok","")])
    r.mark(store,1,False)
    monkeypatch.setattr(r.Archive,"fetch",lambda self,j:FAC if self.name=="sina_factor" else BARS)
    yield store
    store.db.close()


def test_independent_index_and_incremental_repair(setup,capsys,monkeypatch):
    s=setup
    before=report.build(s,"full")
    assert before["stock_shards"]["calendar_slots"]==2
    old={p:h.digest(p) for p in (s.folder/"raw").rglob("*.parquet")}
    r.repair(s,True,True,1)
    a=report.build(s,"full")
    assert not any(a["index_session_diff"].values())
    assert a["index_rows"]==dict.fromkeys(h.INDEX,2)
    assert a["status"]=={"done":6}
    assert a["fields"]["qfq_close"]==a["fields"]["adj_factor"]==2
    assert a["stock_shards"]["ex_ok"]==1
    assert "ETA" in capsys.readouterr().out
    assert all(h.digest(p)==v for p,v in old.items())
    monkeypatch.setattr(r.Archive,"fetch",lambda *a:pytest.fail("duplicate request"))
    r.repair(s,True,True,None)


def test_price_preservation(setup):
    p=setup.folder/"canonical"/"1.parquet"
    original=[dict(x,symbol=J.symbol) for x in BARS]
    report.publish(p,original,True)
    with pytest.raises(ValueError,match="原价"):
        report.publish(p,[original[0]|{"close":7},original[1]],True)
    assert p.read_bytes()==h.parquet(original)


def test_factor_step_and_conflict():
    tables=dict(sohu=BARS,xdxr=EX,sina_factor=FAC)
    data,_=merge(J.symbol,tables,Counter())
    assert data[0]["qfq_close"]==pytest.approx(9)
    assert data[1]["event_factor"]==pytest.approx(10/9)
    data,_=merge(J.symbol,tables|dict(sina_factor=[FAC[0],FAC[1]|{"divisor":.5}]),Counter())
    assert data[1]["event_factor"] is None and data[1]["ex_check"] is False
    data,_=merge(J.symbol,tables|dict(xdxr=[]),Counter())
    assert data[1]["event_factor"] is None


@pytest.mark.parametrize("value",[0,-1,float("nan")])
def test_invalid_factor(value):
    with pytest.raises(ValueError):
        merge(J.symbol,dict(sohu=BARS,sina_factor=[FAC[0]|{"divisor":value}]),Counter())


def test_duplicate_day_not_silently_deduplicated():
    with pytest.raises(ValueError,match="duplicate day"):
        merge(J.symbol,dict(sohu=BARS*2),Counter())
    with pytest.raises(ValueError,match="duplicate day"):
        r.supplement(J,{},BARS*2,set(DAYS))


def test_factor_response_scope():
    body=b'var sz002121qfq={"total":2,"data":[{"d":"2019-01-02","f":1},{"d":"1900-01-01","f":"2"}]};'
    assert r.factors(body,J.tx,"qfq",J.end)==[dict(date="1900-01-01",divisor=2,basis="qfq")]
    with pytest.raises(ValueError):
        r.factors(body,"sz000001","qfq",J.end)


def test_no_promotion_on_missing_evidence(setup,monkeypatch):
    monkeypatch.setattr(r.Archive,"fetch",lambda self,j:[] if self.name=="sina_factor" else BARS)
    r.repair(setup,False,True,1)
    assert setup.summary()["partial"]==1
    assert not h.sufficient(J,{"sina","sina_history","xdxr","sina_factor"})


def test_alternate_source_does_not_change_original_prices(setup,monkeypatch):
    monkeypatch.setattr(r.Archive,"fetch",lambda self,j:FAC if self.name=="sina_factor" else [])
    monkeypatch.setattr(r.Eastmoney,"fetch",lambda self,j:[x|{"volume":99} for x in BARS])
    r.repair(setup,False,True,1)
    assert "eastmoney_check" in setup.sources(1)
    t=setup.db.execute("SELECT * FROM tasks WHERE id=1").fetchone()
    rows,_=merge(J.symbol,r.read(setup,t),Counter())
    assert t["status"]=="done" and all(x["volume"]==100 and x["verified"] for x in rows)


def test_disjoint_sources_remain_partial(setup,monkeypatch):
    monkeypatch.setattr(r.Archive,"fetch",lambda self,j:FAC if self.name=="sina_factor" else BARS[1:])
    setup.db.execute("UPDATE shards SET status='failed' WHERE task=1 AND source='sohu'")
    r.save(setup,1,"sohu",BARS[:1],[(0,1,1,1,"ok","")])
    r.repair(setup,False,True,1)
    assert setup.summary()["partial"]==1
