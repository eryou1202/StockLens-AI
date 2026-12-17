"""Close signals, next-open orders and rolling equal-budget cohorts. No broker API."""
from dataclasses import dataclass
from math import isfinite
from statistics import mean, stdev

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Rules:
    capital: float = 1_000_000.
    commission: float = .0003
    minimum: float = 5.
    stamp: float = .0005
    slip: float = .001
    stop: float = -.07
    take: float = .15
    hold: int = 5
    max_run: float = .15
    max_gap: float = .04

    def __post_init__(self):
        if self.hold < 2 or self.capital <= 0 or min(self.minimum, self.stamp, self.slip, self.commission) < 0:
            raise ValueError("invalid rules")


def cashflow(price, quantity, buy, rules):
    gross = price * quantity * (1 + rules.slip if buy else 1 - rules.slip)
    fee = max(rules.minimum, gross * rules.commission)
    return -gross - fee if buy else gross * (1 - rules.stamp) - fee


def executable(symbol, price, previous, suspended, st, buy, age=None):
    if suspended or not isfinite(price) or not isfinite(previous) or min(price, previous) <= 0:
        return False
    # Rate proxy on qfq prices. No historical exchange limit-price feed in Phase 1.
    limit = .20 if symbol.startswith(("30", "68")) else (.05 if st else .10)
    if buy:
        return not st and price < previous * (1 + limit) - 1e-8
    return age is not None and age >= 1 and price > previous * (1 - limit) + 1e-8


def ic_series(scores, target):
    df = pd.concat([scores.rename("s"), target.rename("y")], axis=1, join="inner").dropna()
    values = {}
    for day, group in df.groupby(level="date"):
        if len(group) >= 3 and group.s.nunique() > 1 and group.y.nunique() > 1:
            values[day] = float(group.s.rank().corr(group.y.rank()))
    return values


def ic_report(scores, y):
    result = {}
    for h in (5, 10):
        daily = ic_series(scores, y[f"excess{h}"])
        vals = list(daily.values())
        monthly = {}
        for d, value in daily.items():
            monthly.setdefault(d[:7], []).append(value)
        result[str(h)] = dict(daily=daily, monthly={k: mean(v) for k, v in monthly.items()},
                              mean=mean(vals) if vals else None, n=len(vals),
                              icir=mean(vals) / stdev(vals) if len(vals) > 1 and stdev(vals) else None)
    return result


def summarize(daily, trades, start, count):
    first = max(0, len(daily) - count)
    window = daily[first:]
    prior = daily[first - 1] if first else start
    pnl = [t["net"] for t in trades if t["exit"] >= window[0]["date"]]
    net = window[-1]["nav"] / prior["nav"] - 1
    benchmark = window[-1]["bench"] / prior["bench"] - 1
    excess = net - benchmark
    win = sum(v > 0 for v in pnl) / len(pnl) if pnl else None
    health = "CAUTION"
    if excess <= 0:
        health = "WARNING"
    elif len(window) == count and len(pnl) >= 10 and win >= .5 and mean(pnl) > 0:
        health = "HEALTHY"
    return dict(days=len(window), trades=len(pnl), average_trade_pct=100 * mean(pnl) if pnl else None,
                win_pct=100 * win if pnl else None, excess_pct=100 * excess, health=health)


def replay(p, scores, begin, top, rules=Rules()):
    if begin < 1 or begin >= len(p.days) or top <= 0:
        raise ValueError("invalid simulation range")
    signals = {d: g.droplevel("date").sort_values(ascending=False, kind="stable").head(top).index.tolist()
               for d, g in scores.groupby(level="date")}
    pos = {s: j for j, s in enumerate(p.cols)}
    prices = {k: getattr(p, k).to_numpy() for k in
              ("open", "close", "pre_close", "suspended", "st", "r5")}
    cash = nav = peak = rules.capital
    benchmark = float(p.bench.iloc[begin - 1])
    start = {"nav": nav, "bench": benchmark}
    lots, trades, daily = [], [], []
    skipped = delayed = stale = 0
    for i in range(begin, len(p.days)):
        day = p.days[i]
        traded = 0.
        budget = nav / rules.hold / top
        # Stop/take signals observed at yesterday's close execute at today's open.
        # Expiry is known at entry and may therefore use today's closing auction.
        for phase in ("open", "close"):
            remaining = []
            for lot in lots:
                s = lot["symbol"]
                j = pos[s]
                age = i - lot["i"]
                due = (lot["pending"] if phase == "open" else
                       age + 1 >= rules.hold and not lot["pending"])
                price = prices[phase][i, j]
                if due and executable(s, price, prices["pre_close"][i, j],
                                      prices["suspended"][i, j], prices["st"][i, j], False, age):
                    proceeds = cashflow(price, lot["qty"], False, rules)
                    cash += proceeds
                    traded += price * lot["qty"]
                    trades.append(dict(symbol=s, entry=p.days[lot["i"]], exit=day,
                                       net=float(proceeds / lot["cost"] - 1), phase=phase,
                                       reason=lot["reason"]))
                    continue
                if due:
                    lot["pending"] = True
                    delayed += 1
                if phase == "close":
                    if not prices["suspended"][i, j] and isfinite(price) and price > 0:
                        lot["mark"] = price
                    else:
                        stale += 1
                    change = lot["mark"] / lot["fill"] - 1
                    if not lot["pending"] and (change <= rules.stop or change >= rules.take):
                        lot["pending"] = True
                        lot["reason"] = "stop" if change <= rules.stop else "take"
                remaining.append(lot)
            lots = remaining
            if phase == "close":
                continue
            for s in signals.get(p.days[i - 1], ()):
                j = pos[s]
                price, prev = prices["open"][i, j], prices["pre_close"][i, j]
                run = prices["r5"][i - 1, j]
                if (not executable(s, price, prev, prices["suspended"][i, j], prices["st"][i, j], True)
                        or not isfinite(run) or run > rules.max_run + 1e-10
                        or price / prev - 1 > rules.max_gap + 1e-10):
                    skipped += 1
                    continue
                fill = price * (1 + rules.slip)
                cap = min(budget, cash)
                qty = int(cap / fill / 100) * 100
                while qty and -cashflow(price, qty, True, rules) > cap:
                    qty -= 100
                if qty < (200 if s.startswith("68") else 100):
                    skipped += 1
                    continue
                cost = -cashflow(price, qty, True, rules)
                cash -= cost
                traded += price * qty
                lots.append(dict(symbol=s, i=i, qty=qty, fill=fill, mark=price,
                                 cost=cost, pending=False, reason="expiry"))
        turnover = traded / (2 * nav)
        nav = cash + sum(x["qty"] * x["mark"] for x in lots)
        peak = max(peak, nav)
        daily.append(dict(date=day, nav=float(nav), bench=float(p.bench.iloc[i]),
                          turnover=float(turnover), drawdown=float(nav / peak - 1)))
    net = float(nav / rules.capital - 1)
    bench = float(p.bench.iloc[-1] / benchmark - 1)
    return dict(net=net, benchmark=bench, excess=net - bench,
                max_drawdown=min(t["drawdown"] for t in daily),
                daily_turnover=mean(t["turnover"] for t in daily),
                total_turnover=sum(t["turnover"] for t in daily),
                win_rate=sum(t["net"] > 0 for t in trades) / len(trades) if trades else None,
                skipped_buys=skipped, deferred_sales=delayed, stale_marks=stale, open_lots=len(lots),
                novice={str(n): summarize(daily, trades, start, n) for n in (20, 60)},
                daily=daily, trades=trades)

