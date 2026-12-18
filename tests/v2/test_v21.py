"""Deterministic v2.1 execution and data-boundary contracts."""
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch, Mock

import numpy as np
import pandas as pd
import pytest

from src.v2.alpha_engine.evolution.learning import promote
from src.v2.alpha_engine.evolution.simulation import simulate, brakes
from src.v2.data_hub.fast_sync import last_close
from src.v2.data_hub.fetcher import sync
from src.v2.data_hub.symbol_registry import Registry
from src.v2.ui_app.portfolio_store import presentation
from src.v2.market_weather.plans import candidates, plans
from src.v2.ai_briefing.coach import memo, review, config
from src.v2.ai_briefing.brief import brief

S="000001.SZ"
D="2026-12-17"


def test_session_cut_and_weekend():
    assert last_close(datetime(2026,12,18,15,14))==D
    assert last_close(datetime(2026,12,18,15,15))=="2026-12-18"
    assert last_close(datetime(2026,12,20,16))=="2026-12-18"


def test_no_live_partition(tmp_path,monkeypatch):
    r=Registry(tmp_path)
    r.ensure(S)
    r.save()
    monkeypatch.setenv("MARKET_DATA_UPGRADE_V2","1")
    with patch("src.v2.data_hub.fast_sync.last_close",return_value=D):
        with pytest.raises(ValueError):
            sync("2026-08-14",start_date="2026-08-10",root=tmp_path)
    with patch("src.v2.ui_app.portfolio_store.quotes_service.get",
               return_value={S:SimpleNamespace(is_realtime=True,is_stale=False,latest_price=10,
                                                pct_chg=2.,quote_time=D+" 10:30:00")}):
        assert presentation([S],D)[S]["realtime_change"]==.02
    assert not (tmp_path/"bars_daily").exists()


def test_switch_serial(tmp_path,monkeypatch):
    monkeypatch.setenv("MARKET_DATA_UPGRADE_V2","0")
    r=Registry(tmp_path)
    r.ensure(S)
    r.save()
    with patch("src.v2.data_hub.fetcher.BaoStock") as remote, patch("src.v2.data_hub.fetcher._sync_group",return_value=0) as stage:
        remote.return_value.return_value=[{"calendar_date":D,"is_trading_day":"1"}]
        sync(D,start_date=D,root=tmp_path,workers=8,skip_basic_refresh=True)
        assert all(c.args[-1]==1 for c in stage.call_args_list)
        assert stage.call_count==2


def test_promotion_gate():
    d=pd.DataFrame(dict(window=[.01]*12,dual=[.04]*12,decay=[-.1]*12))
    assert promote("window",d.iloc[:9])=="window"
    assert promote("window",d)=="dual"
    assert promote("window",d-.2)=="window"


def test_simulated_close_uses_prior_signal_and_cash_brake():
    days=pd.bdate_range("2026-09-01",periods=6).strftime("%Y-%m-%d")
    frame=pd.DataFrame(10.,index=days,columns=[S])
    p=SimpleNamespace(days=days,cols=[S],open=frame.copy(),pre_close=frame,close=frame,
                      suspended=frame<0,st=frame<0,bench=pd.Series(100.,index=days))
    orders={"GREEN":{d:[S] for d in days},"reserve":{}}
    signals={d:"GREEN" for d in days}
    p.open.iloc[1,0]=10.4
    p.suspended.iloc[3,0]=True
    p.open.iloc[4,0]=9.
    result=simulate(p,1,orders,signals,set(days[2:]))
    assert result["daily"][0]["empty"]==1
    assert result["trades"][0]["entry"]==days[2]
    assert result["trades"][0]["exit"]==days[5]
    assert result["trades"][0]["reason"]=="risk_cap"
    assert result["kpi"]["net"]<0


def test_no_early_brake():
    daily=[dict(date=str(i),nav=990000,bench=100) for i in range(20)]
    assert brakes(dict(daily=daily,initial_bench=100))=={"19"}


def test_cash_and_reserve():
    reg=Mock(rows={s:dict(status="active") for s in "abc"})
    reg.skipped.return_value=False
    scores=dict(groups=dict(GREEN=["a"],reserve=["a","b"]),candidates=[dict(symbol=s) for s in "abc"])
    for mode,health in [("GREEN","HEALTHY"),("RED","HEALTHY"),("YELLOW","WARNING")]:
        w=dict(signal=mode,model_health_badge=health)
        _,a,b=candidates(scores,w,reg)
        plan,backup=plans(w,{s:dict(close=10) for s in "abc"},a,b)
        if mode=="GREEN":
            assert plan["items"][0]["symbol"]=="a"
            assert backup["items"][0]["symbol"]=="b"
        else:
            assert not plan["items"] and not backup["items"]


def test_deepseek_degrades(monkeypatch,tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY",raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY",raising=False)
    weather=dict(headline="观察",model_health_badge="WARNING")
    assert memo(weather,dict(message="主"),dict(message="备"),[])["status"]=="unconfigured"
    assert review(dict(entered=D,sold=D,price=10,cost=11),tmp_path)[1]=="unconfigured"
    monkeypatch.setenv("DEEPSEEK_API_KEY","test")
    assert config()[:2]==("https://api.deepseek.com","deepseek-chat")
    with patch("src.v2.ai_briefing.coach.requests.post",side_effect=TimeoutError):
        note=brief(S,D,[],lambda *_:["减持公告"])
        assert note["titles"] and "减持" in note["tags"][0]
        assert memo(weather,dict(message="主"),dict(message="备"),[])["status"]=="fallback"
