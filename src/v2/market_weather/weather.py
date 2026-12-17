"""Transparent EOD rules. No model input changes the market light."""
from pathlib import Path

import numpy as np

from ..data_hub.parquet_store import save_json


def evaluate(p, health):
    c = p.bench
    if len(c) < 65:
        raise ValueError("天气至少需要65个交易日")
    ma20, ma60 = c.rolling(20).mean(), c.rolling(60).mean()
    d20, d60 = (float(c.iloc[-1] / x.iloc[-1] - 1) for x in (ma20, ma60))
    slope20, slope60 = (float(x.iloc[-1] / x.iloc[-6] - 1) for x in (ma20, ma60))
    change = (p.close.tail(5) / p.pre_close.tail(5) - 1).where(p.active.tail(5))
    widths = change.gt(0).sum(axis=1) / change.count(axis=1)
    if not np.isfinite(widths).all():
        raise ValueError("活跃行情不足")
    width, trailing = float(widths.iloc[-1]), float(widths.mean())
    thresholds = np.array([.20 if s.startswith(("30", "68")) else .10 for s in p.cols])
    up = int((change.iloc[-1] >= thresholds - .001).sum())
    down = int((change.iloc[-1] <= -thresholds + .001).sum())
    vol = float(c.pct_change().tail(10).std())
    dd = float((c.tail(5) / c.tail(5).cummax() - 1).min())
    strong = min(d20, d60, slope20, slope60) > 0
    broad = width >= .55 and trailing >= .5 and up >= down
    panic = vol >= .022 or dd <= -.05
    weak = (d20 < 0 and d60 < 0 and slope20 < 0) or (width < .3 and trailing < .45 and down > up)
    if panic or weak:
        signal, cap, title = "RED", 0, "市场偏弱，今天先不加仓，优先检查持仓风险"
    elif strong and broad:
        signal, cap, title = "GREEN", 60, "趋势向上，多数活跃股上涨，可按计划小仓观察"
    else:
        signal, cap, title = "YELLOW", 30, "市场方向还不明确，控制仓位，不追高"
    reasons = [f"沪深300相对20日均线 {d20:+.1%}，相对60日均线 {d60:+.1%}",
               f"活跃股上涨 {width:.0%}，近5日平均 {trailing:.0%}，约 {up} 只涨停、{down} 只跌停",
               f"指数近10日日波动 {vol:.2%}，近5日最大回撤 {dd:.2%}"]
    state = health.get("health", "CAUTION")
    if (health.get("excess_pct") or 0) < 0:
        state = "WARNING"
    return dict(date=c.index[-1], signal=signal, max_position_pct=cap, headline=title,
                reasons=reasons, model_health_badge=state, model_20d=health,
                metrics=dict(ma20_gap=d20, ma60_gap=d60, slope20=slope20, slope60=slope60,
                             breadth=width, breadth5=trailing, limit_up=up, limit_down=down,
                             volatility10=vol, drawdown5=dd))


def publish(root, weather):
    folder = Path(root) / "weather"
    save_json(folder / (weather["date"] + ".json"), weather)
    save_json(folder / "latest_weather.json", weather)

