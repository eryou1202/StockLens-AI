"""Offline timing, independent lanes, portfolio isolation and CLI controls."""
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest

from scripts import v3_tournament
from src.v3.exam import tournament
from src.v3.exam.financial_build import normalize
from src.v3.exam.financial_sources import FIELDS,queries
from src.v3.exam.financials import next_day,screening,timeline,rank_group
from src.v3.routes.models import signal

DATES=["2024-04-25","2024-04-26","2024-04-29","2024-04-30","2024-05-06"]
S="000153.SZ"


def make_bundle(day,update):
    return {k:({"NOTICE_DATE":day,"UPDATE_DATE":update},"hash") for k in FIELDS}


def normalize_test(tables):
    return list(normalize(tables,DATES,{S:dict(list_date="2000-01-01")}))


def test_no_early_access_even_on_publication_day():
    assert next_day(DATES,DATES[1])==DATES[2]
    assert next_day(DATES,DATES[3])==DATES[4]
    assert next_day(DATES,DATES[-1]) is None
    assert next_day(DATES,None) is None
    item=normalize_test({(S,"2023-12-31"):make_bundle(DATES[1],DATES[1])})[0]
    assert item["effective_date"]==item["available_date"]==DATES[2]


def test_late_restatement_never_replaces_original_in_past():
    tables={(S,"2023-12-31"):make_bundle(DATES[1],DATES[3])}
    assert normalize_test(tables)[0]["available_date"] is None
    tables[S,"2024-03-31"]=make_bundle(DATES[3],DATES[3])
    first=normalize_test(tables)[0]
    assert first["effective_date"]==DATES[2] and first["available_date"]==DATES[-1]
    assert list(timeline([first]))==[(DATES[-1],None)]


def test_missing_or_disputed_ann_date_stays_unknown():
    for date in (None,"bogus",DATES[2]):
        b=make_bundle(DATES[1],DATES[1])
        b["GCASHFLOW"][0]["NOTICE_DATE"]=date
        r=normalize_test({(S,"2023-12-31"):b})[0]
        assert r["ann_date"] is r["effective_date"] is r["available_date"] is None


def fixture(n=12):
    symbols=[str(i) for i in range(n)]
    p=SimpleNamespace(days=DATES,symbols=symbols,ids={s:i for i,s in enumerate(symbols)},
        sector={(t,s):"C 制造业" for t in range(5) for s in symbols})
    data=[]
    for j,s in enumerate(symbols):
        for i,d in enumerate(("2022-12-31","2023-03-31","2023-06-30","2023-09-30","2023-12-31")):
            data.append(dict(symbol=s,report_date=d,ocf=(j-3)*i,total_assets=100.+i,
                net_assets=80.,parent_profit=2.*i,parent_equity=50.,
                ann_date=DATES[1] if i==4 else DATES[0],effective_date=DATES[2] if i==4 else DATES[1]))
    return p,np.ones((5,n),bool),data


def test_ttm_and_sector_change():
    p,m,rows=fixture()
    p.sector[2,"0"]="J 金融业"
    p.sector[3,"0"]=None
    log=[]
    rejected,counts=screening(p,m,rows,log.append)
    assert not rejected[:2].any()
    assert not rejected[2,0] and not rejected[3,0] and rejected[4,0]
    assert counts["financial"]==counts["unknown"]==1
    x=next(r for r in log if r["symbol"]=="0")
    assert x["ocf_ratio"]==pytest.approx(-12/102)
    assert x["roe_std"]==pytest.approx(0)


def test_missing_quarter_no_penalty_and_thin_peer_fallback():
    p,m,rows=fixture(10)
    rows[2]["ocf"]=None
    mask,counts=screening(p,m,rows)
    assert not mask.any() and counts["thin"]==27
    assert not screening(p,m,[])[0].any()
    assert not any(v["excluded"] for v in rank_group({i:dict(ocf_ratio=0,roe_std=None)
                                                         for i in range(10)}).values())


def test_random_future_truncation_rebuilds_from_records():
    p,m,rows=fixture()
    original=screening(p,m,rows)[0]
    for stop in np.random.default_rng(512).permutation(np.arange(1,6)):
        p.days=DATES[:stop]
        observed=[dict(r) for r in rows if r["effective_date"]<=p.days[-1]]
        np.testing.assert_array_equal(screening(p,m[:stop],observed)[0],original[:stop])
        changed=[dict(r,ocf=999) if r["effective_date"]>p.days[-1] else r for r in rows]
        np.testing.assert_array_equal(screening(p,m[:stop],changed)[0],original[:stop])


def test_rejected_defense_is_not_a_short_list_reserve():
    p,mask,_=fixture()
    p.cashflow_reject=mask
    sig=signal(p,np.arange(12),np.arange(12.),np.full(12,-np.inf),(.3,.3,.4))
    assert set(sig.buckets.values())=={"attack"}
    assert len(sig.ranks)==12


def test_cli_default_payload_byte_exact(monkeypatch):
    monkeypatch.setattr(sys,"argv",["v3_tournament.py","--smoke","--pit-meta-dir","data/v3_research/pit_meta"])
    captured=[]
    monkeypatch.setattr(tournament,"run",lambda a:captured.append(json.dumps(vars(a),separators=(",",":"))))
    v3_tournament.main()
    assert captured==['{"dataset":"pilot","smoke":true,"routes":["A","B","C","D"],"experiment":"all",'
                      '"cap":0.2,"gate":"learn","action":"run","paired_caps":false,"placebo":false,'
                      '"pit_meta_dir":"data/v3_research/pit_meta"}']


@pytest.mark.parametrize("option",[["--cashflow-defense"],["--pit-financials-dir","unused"]])
def test_cli_rejects_half_enabled(monkeypatch,option):
    monkeypatch.setattr(sys,"argv",["v3_tournament.py",*option])
    with pytest.raises(SystemExit):
        v3_tournament.main()


def test_request_filters_are_bounded():
    symbols=[f"{i:06d}.SZ" for i in range(120)]
    calls=list(queries(symbols,"2024-01-02","2024-12-31"))
    assert len(calls)==30 and all(len(g)==12 for g,_,_ in calls)
    assert all(all(s[:6] in q["filter"] for s in g) for g,k,q in calls)


def test_no_requests_for_windows_before_listing_or_after_exit():
    dates={"old":dict(list_date="2014-01-01",delist_date="2019-12-31"),
           "new":dict(list_date="2021-01-01",delist_date=None)}
    calls=list(queries(sorted(dates),"2018-01-01","2025-12-31",dates))
    assert [g for g,_,_ in calls]==[["old"]]*3+[["new"]]*3
