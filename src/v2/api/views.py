import json
from statistics import mean, stdev
from threading import Lock

from ..data_hub.parquet_store import ROOT, save_json
from . import schema as s

lock = Lock()


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def bundle():
    return read("app_state/daily_bundle.json")


def today():
    b = bundle()
    from ..ui_app.portfolio_store import presentation
    live = presentation([x["symbol"] for x in b["cards"]], b["date"])
    for x in b["cards"]:
        x.update(live[x["symbol"]])
    b["model_health"]=b["weather"]["model_health_badge"]
    return s.Today(**b)


def backtest():
    return s.Backtest.model_validate(read("reports/three_line_backtest.json"))


def overview():
    from ..data_hub.audit import audit
    from ..data_hub.symbol_registry import Registry
    from ..data_hub.parquet_store import Store
    b = bundle()
    live=read("signals/evolution.json")
    report=read("reports/three_line_backtest.json")
    if b["date"]!=live["date"] or b["model"]!=live["model"]:
        raise FileNotFoundError("daily bundle needs refresh")
    day=b["date"]
    rows=Registry(ROOT).rows
    prices=Store(ROOT).read(day,day,["symbol","close","pre_close"]).set_index("symbol")
    top=[]
    for item in live["candidates"][:50]:
        code=item["symbol"]
        q=prices.loc[code]
        top.append(s.Row(**item,name=rows[code]["name"],industry=rows[code]["industry"],
                         close=q.close,change=q.close/q.pre_close-1 if q.pre_close>0 else None))
    monthly = []
    for h, stats in report["ic"]["rolling"].items():
        for month, ic in stats["monthly"].items():
            values = [v for d,v in stats["daily"].items() if d.startswith(month)]
            ratio = mean(values)/stdev(values) if len(values)>1 and stdev(values) else None
            monthly.append(s.IC(month=month, horizon=int(h), rank_ic=ic, icir=ratio, days=len(values)))
    current = [k for k,v in rows.items() if v["status"] != "delisted"]
    return s.Pro(date=day, top50=top, monthly_rank_ic=monthly, feature_importance=live["feature_importance"],
                 strategies={k:report["strategies"].get(k,{}) for k in ("GREEN","YELLOW","RED")}, model_history=report["versions"],
                 audit=audit(ROOT), coverage=prices.close.reindex(current).notna().mean())
