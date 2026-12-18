"""One-day plans use the same gates and thresholds as the operation replay."""
from ..alpha_engine.evolution.simulation import POLICY


def candidates(scores,weather,reg):
    mode = weather["signal"]
    by_symbol = {x["symbol"]:x for x in scores["candidates"]
                 if not reg.skipped(x["symbol"]) and reg.rows.get(x["symbol"],{}).get("status")=="active"}
    order = scores["groups"].get(mode,[])
    main = [s for s in order if s in by_symbol][:3]
    reserve = [s for s in scores["groups"]["reserve"] if s not in main and s in by_symbol][:2]
    allowed = mode!="RED" and weather["model_health_badge"]=="HEALTHY"
    keys = list(dict.fromkeys((main+reserve if allowed else [])+list(by_symbol)))[:5]
    return [by_symbol[k] for k in keys],main if allowed else [],reserve if allowed else []


def plans(weather,quotes,main,reserve):
    rule=POLICY[weather["signal"]]
    def item(s):
        price=quotes[s]["close"]
        def at(r):return round(price*(1+r),2)
        return dict(symbol=s,conditions=["开盘涨跌幅在 -2% 至 +3.5% 之间","未停牌、未封涨跌停且未跌破关注区"],
                    watch=[at(-.02),at(.035)],stop=at(-rule["stop"]),target=[at(rule["take"]*.8),at(rule["take"])],
                    trailing_stop=rule["trail"],hold_days=[3,rule["hold"]])
    a=dict(status="active" if main else "cash",trigger="市场允许且模型健康",
           message="仅在条件满足时观察主选" if main else "明日建议空仓，无主买入方案",
           items=[item(s) for s in main])
    b=dict(status="standby" if main and reserve else "cash",
           trigger="主选高开超 3.5%、涨停无法买入或早盘跌破支撑时放弃主选",
           message="候补也须满足入场条件，未满足时留现金" if main and reserve else "保留现金，不启用股票候补",
           items=[item(s) for s in reserve] if main else [])
    return a,b
