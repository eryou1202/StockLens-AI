"""Synthetic official-style inputs. No HTTP, collectors or research data access."""
from datetime import date
from io import BytesIO
from types import SimpleNamespace

import openpyxl
import pytest

from src.v3.exam import certify
from src.v3.exam.reference_builder import normalize,sessions,sources
from src.v3.exam.reference_sources import Archive,RENAMES,sha
from src.v3.exam import reference_sources as rs


def days():
    return [dict(jyrq=f"2024-06-{n:02}",jybz=int(date(2024,6,n).weekday()<5)) for n in range(1,31)]


def test_calendar_sorted_inclusive_and_duplicates():
    rows=days()
    assert sessions({"2024-06":rows[::-1]+[rows[3]]},"2024-06-06","2024-06-10")==[
        "2024-06-06","2024-06-07","2024-06-10"]


@pytest.mark.parametrize("case",["gap","month","conflict","weekend"])
def test_calendar_corruption(case):
    rows=days()
    if case=="gap":
        rows.pop()
    if case=="month":
        rows[0]["jyrq"]="2024-05-31"
    if case=="conflict":
        rows.append(dict(rows[2],jybz=0))
    if case=="weekend":
        rows[0]["jybz"]=1
    with pytest.raises(ValueError):
        sessions({"2024-06":rows},"2024-06-01","2024-06-30")


def test_closure_and_later_change_does_not_leak():
    ds=["2024-06-07","2024-06-11","2024-06-12"]
    rows=[("600001.SH","1992-02-02","2024-06-11"),("000001.SZ","1993-01-01","2024-07-01")]
    stocks,events=normalize(rows,ds,ds[0],ds[-1])
    assert events==[("600001.SH","2024-06-11","2024-06-07","终止上市")]
    assert stocks[0]["delist_date"] is None


def test_multiple_lives_fail_even_if_same_fields():
    s=("600001.SH","1999-01-01","2019-02-01")
    for other in (s,("600001.SH","2020-01-01",None)):
        with pytest.raises(ValueError,match="重复代码"):
            normalize([s,other],["2020-01-02"],"2018-01-01","2022-01-01")


def test_rename_no_double_coverage():
    ds=["2025-02-14","2025-02-17"]
    rows=[("302132.SZ","2010-08-27",None)]
    result,_=normalize(rows,ds,*ds,RENAMES[-1:])
    assert result[0]==dict(symbol="300114.SZ",list_date="2010-08-27",delist_date=ds[0])
    assert result[1]["list_date"]==ds[1]
    with pytest.raises(ValueError,match="换码"):
        normalize(rows+[("300114.SZ","2010-08-27",None)],ds,*ds,RENAMES[-1:])


def test_exchange_adapters_and_membership():
    def xlsx(ended):
        book=openpyxl.Workbook()
        if ended:
            book.active.append(["证券代码","上市日期","终止上市日期"])
            book.active.append(["200001","1996-01-01","2021-07-01"])
            book.active.append(["000012","1996-01-01","2021-07-01"])
        else:
            book.active.append(["A股代码","A股上市日期"])
            book.active.append(["000001","1991-04-03"])
        data=BytesIO()
        book.save(data)
        return data.getvalue()
    def sh(segment):
        return [{"STOCK_TYPE":n,"A_STOCK_CODE":code,"LIST_DATE":"20180910","DELIST_DATE":"-"}
                for n,code in (("2","600001"),("8","689009"),("1","600001"))] if segment=="1" else []
    rows,ex=sources(SimpleNamespace(sh=sh,sz=xlsx,get=lambda *args:None))
    assert len(rows)==3 and sum(ex.values())==3
    assert ("000012.SZ","1996-01-01","2021-07-01") in rows
    assert ("600001.SH","2018-09-10",None) in rows


def test_reference_api_contract_and_pilot_stays_isolated():
    ref=dict(start="2024-01-01",end="2024-01-03",sessions=["2024-01-02","2024-01-03"],
             calendar_source="SZSE",master_source="SSE",
             securities=[dict(symbol="600001.SH",list_date="2018-01-01",delist_date=None)])
    assert certify.validate_reference(ref)==ref and certify.reference("pilot") is None
    for patch in (dict(sessions=["2024-01-04"]),dict(securities=ref["securities"]*2),
                  dict(securities=[dict(ref["securities"][0],delist_date="2024-01-01")])):
        with pytest.raises(ValueError):
            certify.validate_reference(ref|patch)


def test_archive_replay_hash_and_no_http(tmp_path,monkeypatch):
    monkeypatch.setattr(rs,"ROOT",tmp_path)
    monkeypatch.setattr(rs,"HOME",tmp_path)
    meta=dict(url="https://www.szse.cn/test",sha256=sha(b"{}"))
    folder=tmp_path/"raw_sources"/"2026-12-17"
    folder.mkdir(parents=True)
    (folder/"test.receipt.json").write_bytes(rs.encode(meta))
    f=folder/"test.json"
    f.write_bytes(b"{}")
    archive=Archive("2026-12-17",offline=True)
    assert archive.get("test",meta["url"],{})==b"{}"
    f.write_bytes(b"bad")
    with pytest.raises(ValueError,match="哈希"):
        archive.get("test",meta["url"],{})
    with pytest.raises(ValueError):
        rs.checked(tmp_path.parent/"other.json")


def test_non_equity_scope():
    from src.v3.exam.data import Market
    p=Market(["2024-01-02"],["600001.SH","689009.SH"])
    tasks=[dict(symbol=s) for s in p.symbols]
    active,excluded=certify.separate_non_equity(p,dict(master_source="cdr.html proof"),tasks)
    assert excluded==["689009.SH"] and len(active)==1
    assert p.symbols==["600001.SH"] and p.close.shape==(1,1) and len(tasks)==2
