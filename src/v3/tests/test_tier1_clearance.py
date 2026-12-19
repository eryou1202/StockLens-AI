from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from src.v3.audit import merge
from src.v3.exam.certify import classify,coverage,apply_scope
from src.v3.halt_evidence import shanghai,shenzhen,reconcile_events
from src.v3.tier1 import checked_bar

S="302132.SZ"
D=["2025-02-13","2025-02-14","2025-02-17","2025-02-18"]
REF=dict(sessions=D,end=D[-1],securities=[dict(symbol=S,list_date=D[2],delist_date=None)])


def test_lifecycle_excludes_before_start_discloses_no_amount():
    p=SimpleNamespace(days=D,ids={S:0},symbols=[S],actions={0:{S:"event"}},
        st=np.zeros((4,1)),halt=np.zeros((4,1),bool))
    for k in ("op","close","high","low","amount","ref","factor","upper","lower"):
        setattr(p,k,np.ones((4,1)))
    p.amount[1,0]=np.nan
    p.close[3,0]=np.nan
    report=apply_scope(p,REF,{(S,D[3]):"sse/1",(S,D[2]):"conflict"})
    assert report["excluded_rows"]==2 and report["excluded_priced"]==1
    assert not p.actions[0] and not np.isfinite(p.close[:2]).any()
    assert p.halt[:,0].tolist()==[False,False,False,True]
    c=coverage(p,REF,[dict(kind="stock",symbol=S,start=D[0],end=D[-1])])
    assert c["outside_lifecycle"]==0 and c["total"]["due"]==c["total"]["priced"]==1


def test_exchange_half_days_and_resumption_excluded():
    row={"证券代码":"302132","停牌期限":"停牌","停牌时间":D[0]+" 13:00:00"}
    end={"证券代码":"302132","停牌期限":"取消停牌","复牌时间":D[2]+" 开市"}
    assert list(shenzhen([end,row],D))[0][:3]==(S,D[1],D[1])
    assert not list(shenzhen([row],D))
    assert shanghai(dict(type="LSTP",stopTime="PM")) is None


def test_unverified_event_is_still_blocking():
    counts=Counter(off_calendar_events=3)
    reconcile_events(counts,[(S,D[1]),(S,D[2]),(S,D[3])],REF,{(S,D[2]):"szse#4"})
    assert counts["off_calendar_events"]==counts["suspended_events"]==counts["outside_lifecycle_events"]==1
    with pytest.raises(ValueError):
        reconcile_events(counts,[],REF,{})


def test_price_check_and_no_imputation():
    row=dict(symbol=S,trade_date="20250217",open=10,close=10,high=10,low=10,vol=5,amount=5)
    gap=dict(row,date=D[2],kind="A",volume=500,sources="sina_history")
    new=checked_bar(row,gap)
    assert new["amount"]==5000
    for delta in (dict(amount=0),dict(open=9,low=9),dict(vol=50),dict(trade_date="20250218")):
        with pytest.raises(ValueError):
            checked_bar(row|delta,gap)
    orig=new|dict(volume=499,amount=None)
    prices,_=merge(S,{"sina_history":[orig],"moneytree_a":[new]},Counter())
    assert prices[0]["amount"]==5000 and prices[0]["volume"]==499
    assert prices[0]["verified"]
    with pytest.raises(ValueError):
        merge(S,{"moneytree_b":[new],"moneytree_a":[new]},Counter())


def test_announcement_is_required_to_bridge_missing_start():
    days=["2018-05-28","2018-05-29","2018-05-31","2018-10-09","2018-10-10"]
    rows=[{"证券代码":"300131","停牌期限":"取消停牌","复牌时间":"2018-10-10 开市"}]
    assert list(shenzhen(rows,days))==[]
    assert list(shenzhen(rows,days,True))[0][:3]==("300131.SZ",days[1],days[-2])


def test_equity_blockers_do_not_relax():
    from src.v3.exam.data import INDICES
    cov=dict(total=dict(due=100,rate=.98,st_known=100),years={"2018":dict(rate=.98)},
             independent=True,calendar_match=True,extra_symbols=[],missing_tasks=[],outside_lifecycle=0,
             year_board={},delisted={})
    def grade(ratio,events=0):
        return classify("full",cov,dict.fromkeys(INDICES,True),dict(off_calendar_events=events),ratio,0,0,True)
    assert grade(.99)["status"]=="research_tier1"
    assert grade(.98999)["status"]=="engineering_smoke"
    assert grade(.99,1)["status"]=="engineering_smoke"
    cov["years"]["2018"]["rate"]=.97999
    assert grade(1)["status"]=="engineering_smoke"


def test_replay_fails_closed_on_halt_tampering(tmp_path):
    import json
    from src.v3.halt_evidence import load
    p=tmp_path/"repair_cache"/"tier1"/"sse"
    p.mkdir(parents=True)
    (p/"one.json").write_text(json.dumps(dict(url="https://query.sse.com.cn/commonSoaQuery.do?",
                                             sha256="0"*64)))
    (p/("0"*64+".bin")).write_bytes(b"incorrect")
    with pytest.raises(ValueError,match="哈希"):
        load(tmp_path,REF)
