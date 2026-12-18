"""Single, local, read-only-to-broker after-close update."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.v2.ai_briefing.brief import brief, tags
from src.v2.alpha_engine.features import load
from src.v2.alpha_engine.pipeline import infer, REPORT
from src.v2.data_hub.fetcher import sync
from src.v2.data_hub.parquet_store import ROOT, save_json, now
from src.v2.data_hub.symbol_registry import Registry
from src.v2.market_weather.weather import evaluate, publish
from src.v2.ui_app.portfolio_store import journal, status
from scripts.v2_data_ops import exclusive_writer


def log(n, message):
    print(f"STEP {n} {message}", flush=True)


def last_close():
    local = datetime.now()
    d = local.date() - timedelta(days=int((local.hour, local.minute) < (15, 15)))
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.isoformat()


def optional(value):
    return float(value) if math.isfinite(value) else None


def snapshots(p, reg, symbols):
    day = p.days[-1]
    pct = p.close.tail(21).pct_change(fill_method=None).iloc[1:]
    vol = pct.std().where(p.active.iloc[-1]).rank(pct=True)
    amounts = p.amount.tail(20).mean()
    out = {}
    for s in symbols:
        meta = reg.rows.get(s, {})
        if s not in p.cols:
            out[s] = dict(symbol=s, stale=True, tags=["⚠️ 无行情"])
            continue
        close = p.close[s].dropna()
        if close.empty:
            out[s] = dict(symbol=s, stale=True, tags=["⚠️ 无行情"])
            continue
        price = float(close.iloc[-1])
        flags = tags(day, optional(p.r5[s].iloc[-1]), optional(price/p.close[s].iloc[-21]-1),
                     optional(vol[s]), optional(amounts[s]))
        out[s] = dict(symbol=s, name=meta.get("name") or s, industry=meta.get("industry", "Unknown"),
                      close=price, change=optional(pct[s].iloc[-1]), stale=close.index[-1] != day,
                      weak=bool(price < close.tail(20).mean()*.95), tags=flags,
                      suspended=bool(p.suspended[s].iloc[-1]), observed=close.index[-1])
    return out


def card(item, quote, news):
    price = quote["close"]
    return dict(**item, quote=quote, briefing=news,
                watch=[round(price*.98, 2), round(price*1.02, 2)], stop=round(price*.93, 2),
                target=[round(price*1.10, 2), round(price*1.15, 2)], hold=5)


def health_window(root, report, p):
    # Use the sealed record verbatim. Only new dates may form a separate live track.
    health = dict(report["portfolios"]["10"]["novice"]["20"], through=report["end"])
    if p.days[-1] <= report["end"]:
        return health
    import pandas as pd
    from src.v2.alpha_engine.backtest import replay
    start = p.days.get_loc(report["end"]) + 1
    rows = []
    for day in p.days[start-1:-1]:
        file = root / "signals" / (day + ".json")
        if not file.exists():
            return dict(health="CAUTION", through=report["end"], excess_pct=None,
                        reason="新增交易日的盘后记录不连续，无法核算近期表现")
        signal = json.loads(file.read_text(encoding="utf-8"))
        if signal["model"] != report["model"]:
            raise ValueError("信号模型不一致")
        rows.extend((day, item["symbol"], item["score"]) for item in signal["candidates"]
                    if item["rank"] <= 10)
    if not rows:
        return dict(health="CAUTION", through=report["end"], excess_pct=None)
    series = pd.DataFrame(rows, columns=["date", "symbol", "score"]).set_index(["date", "symbol"]).score
    live = replay(p, series, start, 10)
    save_json(root / "reports/live_track.json", live)
    return dict(live["novice"]["20"], through=p.days[-1])


def run(root=ROOT):
    report = json.loads((root / REPORT).with_suffix(".json").read_text(encoding="utf-8"))
    end = last_close()
    log(5, "核对最新已收盘行情")
    import time
    started = time.monotonic()
    with exclusive_writer():
        fresh = root / "meta/basic_refresh.json"
        ready = fresh.exists() and json.loads(fresh.read_text(encoding="utf-8"))["date"] >= end
        stats = sync(end, start_date=report["end"], root=root, skip_basic_refresh=ready,
                     timeout=25)
    print(f"sync {time.monotonic()-started:.2f}s {stats}", flush=True)
    log(35, "计算市场宽度、趋势与波动")
    p = load(end, root)
    day = p.days[-1]
    if day < report["end"] or p.close.iloc[-1].count() < .9 * p.close.tail(5).count(axis=1).median():
        raise ValueError("最新行情覆盖不足，保留旧数据包")
    from src.v2.alpha_engine.evolution import run as evolution
    from src.v2.market_weather.plans import candidates, plans
    from src.v2.ai_briefing.coach import memo
    if (not evolution.REPORT.exists() or evolution.read(evolution.REPORT)["end"] != day
            or not evolution.LIVE.exists() or evolution.read(evolution.LIVE)["date"] != day):
        evolution.run(day)
    research = evolution.read(evolution.REPORT)
    health = dict(research["health"]["20"],through=day)
    weather = evaluate(p, health)
    if weather["model_health_badge"]=="WARNING":
        weather.update(max_position_pct=0,headline="模型近期偏弱，暂停新增股票仓位")
    publish(root, weather)
    log(50, "读取最新已晋级模型的候选评分")
    scores = evolution.read(evolution.LIVE)
    reg = Registry(root)
    selected,main,reserve = candidates(scores,weather,reg)
    holdings, _ = journal(root)
    symbols = sorted({r["symbol"] for r in holdings + selected})
    quotes = snapshots(p, reg, symbols)
    log(78, "检查精选和持仓的行情风险与近期标题")
    with ThreadPoolExecutor(max_workers=4) as pool:
        notes = dict(zip(symbols, pool.map(lambda s: brief(s, day, quotes[s]["tags"]), symbols)))
    cards = [card(x, quotes[x["symbol"]], notes[x["symbol"]]) for x in selected]
    log(95, "检查持仓提醒，保存本地数据包")
    alerts = [status(r, quotes.get(r["symbol"]), p.days, date.today().isoformat()) for r in holdings]
    bundle = dict(date=day, updated_at=now(), weather=weather, cards=cards, quotes=quotes,
                  sessions=list(p.days), holdings=alerts, briefings=notes, sync=stats, model=scores["model"])
    a,b = plans(weather,quotes,main,reserve)
    bundle.update(plan_a=a,plan_b=b,deepseek_briefing=memo(weather,a,b,alerts),
                  eligible=scores["eligible"],role=scores["role"])
    save_json(root / "app_state/daily_bundle.json", bundle)
    log(100, f"{day} 完成 · {len(cards)} 只精选 · {len(alerts)} 笔持仓")


if __name__ == "__main__":
    run()
