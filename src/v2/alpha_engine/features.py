"""Point-in-time panels. No current snapshot of names, industries or status is joined."""
import numpy as np
import pandas as pd

from ..data_hub.parquet_store import Store, CUTOFF, ROOT, iso

BENCH = "000300.SH"
NAMES = {
    "ma20": "股价相对20日均线的位置", "ma60": "股价相对60日均线的位置",
    "position60": "股价在60日高低区间的位置", "slope": "中期均线走向",
    "r5": "近5日涨跌幅", "r10": "近10日涨跌幅", "amp5": "近5日振幅",
    "amp10": "近10日振幅", "streak": "最近连续上涨天数", "ma5": "股价偏离5日均线的程度",
    "gap": "今日开盘跳空幅度", "wick": "今日冲高回落幅度", "overnight": "近10日隔夜表现",
    "turn_ratio": "换手相对20日均值的变化", "corr": "成交量与涨跌的同步程度",
    "money": "近期成交额变化", "atr": "近期波动放大程度", "pressure": "上涨日成交额占比",
    "impact": "单位成交额带来的价格波动", "volume_cv": "成交量稳定程度",
    "ex20": "近20日相对沪深300的表现", "ex60": "近60日相对沪深300的表现",
    "sharpe": "近期收益与波动之比", "recovery": "最大回撤后的修复程度",
    "down": "下跌日波动强度", "beta": "跟随大盘涨跌的程度", "hit": "近20日跑赢大盘的天数占比",
    "pe": "市盈率在活跃股中的位置", "pb": "市净率在活跃股中的位置",
    "turn": "换手率在活跃股中的位置", "industry": "同行业内的20日相对表现",
}


def load(end=CUTOFF, root=ROOT):
    end = iso(end)
    bars = Store(root).read(end)
    index = Store(root, indices=True).read(end, columns=["date", "symbol", "close"])
    if bars.empty or index.empty:
        raise ValueError("缺少股票或沪深300日线，请先完成 Phase 1 同步")
    bench = index.loc[index.symbol == BENCH].set_index("date").close.sort_index()
    if bench.empty or not bench.gt(0).all() or not bench.index.is_unique:
        raise ValueError("沪深300基准无效")
    if set(bench.index) != set(bars.date.unique()):
        raise ValueError("股票与沪深300交易日不一致，请先核对缺口")
    return Panel(bars, bench)


class Panel:
    def __init__(self, bars, bench):
        self.bench = bench.sort_index()
        self.days = self.bench.index
        if not self.days.is_unique or not set(bars.date).issubset(self.days):
            raise ValueError("invalid calendar")
        data = bars.set_index(["date", "symbol"]).sort_index()
        self.cols = sorted(data.index.get_level_values("symbol").unique())

        def wide(name, default=np.nan):
            if name not in data:
                return pd.DataFrame(default, index=self.days, columns=self.cols)
            return data[name].unstack().reindex(index=self.days, columns=self.cols)

        for k in "open close pre_close high low volume amount turn pe_ttm pb_mrq".split():
            setattr(self, k, wide(k))
        self.suspended = wide("is_suspended", True).astype("boolean").fillna(True).astype(bool)
        self.st = wide("is_st", True).astype("boolean").fillna(True).astype(bool)
        # Only use an industry observation supplied on the historical bar itself.
        self.industry = wide("industry") if "industry" in data else None
        self.r5 = self.close / self.close.shift(5) - 1
        self.active = (~self.suspended & ~self.st & self.close.gt(0)
                       & self.amount.mask(self.suspended, 0).rolling(20).mean().ge(5e7)
                       & self.close.shift(60).gt(0))
        self.active.loc[:, [s for s in self.cols if s.endswith(".BJ")]] = False
        # A 60-session warm-up also implies at least 60 calendar days since listing.
        self.i, self.j = np.where(self.active.to_numpy())
        self.keys = pd.MultiIndex.from_arrays([self.days.take(self.i), np.take(self.cols, self.j)],
                                              names=["date", "symbol"])

    def take(self, values):
        return values.to_numpy()[self.i, self.j]


def features(panel):
    p = panel
    c, h, l, v, a = p.close, p.high, p.low, p.volume, p.amount
    r = c / p.pre_close - 1
    market = p.bench.pct_change(fill_method=None)
    result = {}

    def add(name, x):
        # Quantiles and ranks are independent for every session, including missingness.
        x = x.where(p.active).replace([np.inf, -np.inf], np.nan)
        bounds = x.quantile([.01, .99], axis=1)
        x = x.clip(bounds.iloc[0], bounds.iloc[1], axis=0)
        ranks = x.rank(axis=1, method="average")
        z = ranks.sub(ranks.mean(axis=1), axis=0).div(ranks.std(axis=1).replace(0, np.nan), axis=0)
        result[name] = np.nan_to_num(p.take(z), nan=0.).astype("float32")

    ma20 = c.rolling(20).mean()
    add("ma20", c / ma20 - 1)
    add("ma60", c / c.rolling(60).mean() - 1)
    low = l.rolling(60).min()
    add("position60", (c - low) / (h.rolling(60).max() - low))
    add("slope", ma20 / ma20.shift(10) - 1)
    add("r5", p.r5)
    add("r10", c / c.shift(10) - 1)
    for n in (5, 10):
        add(f"amp{n}", h.rolling(n).max() / l.rolling(n).min() - 1)
    up = r.gt(0)
    run = up.copy()
    streak = up.astype("int8")
    for k in range(1, 5):
        run = run & up.shift(k, fill_value=False)
        streak += run
    add("streak", streak)
    add("ma5", c / c.rolling(5).mean() - 1)
    gap = p.open / p.pre_close - 1
    add("gap", gap)
    add("wick", (h - np.maximum(p.open, c)) / p.pre_close)
    add("overnight", gap.rolling(10).mean())
    add("turn_ratio", p.turn / p.turn.rolling(20).mean())
    add("corr", v.rolling(20).corr(r, pairwise=False))
    add("money", a.rolling(5).mean() / a.rolling(20).mean())
    tr = np.maximum(h, p.pre_close) - np.minimum(l, p.pre_close)
    add("atr", tr.rolling(5).mean() / tr.rolling(20).mean())
    add("pressure", a.where(up, 0).rolling(20).sum() / a.rolling(20).sum())
    add("impact", (r.abs() / a.where(a > 0)).rolling(20, min_periods=15).mean())
    add("volume_cv", v.rolling(20).std() / v.rolling(20).mean())
    for n in (20, 60):
        add(f"ex{n}", (c / c.shift(n)).sub(p.bench / p.bench.shift(n), axis=0))
    add("sharpe", r.rolling(20).mean() / r.rolling(20).std())
    dd = 1 - c / c.rolling(30, min_periods=1).max()
    add("recovery", 1 - dd / dd.rolling(30).max())
    add("down", (r.clip(upper=0) ** 2).rolling(20).mean() ** .5)
    cov = r.mul(market, axis=0).rolling(40).mean() - r.rolling(40).mean().mul(
        market.rolling(40).mean(), axis=0)
    add("beta", cov.div(market.rolling(40).var(ddof=0), axis=0))
    add("hit", r.gt(market, axis=0).rolling(20).mean())
    add("pe", p.pe_ttm.where(p.pe_ttm > 0))
    add("pb", p.pb_mrq.where(p.pb_mrq > 0))
    add("turn", p.turn)
    if p.industry is not None:
        groups = p.industry.where(p.active & ~p.industry.isin(["", "Unknown"]))
        relative = (c / c.shift(20)).where(p.active)
        out = relative.copy() * np.nan
        for day in p.days:
            if groups.loc[day].count() >= .8 * max(1, p.active.loc[day].sum()):
                out.loc[day] = relative.loc[day].groupby(groups.loc[day]).rank(pct=True)
        add("industry", out)
    return pd.DataFrame(result, index=p.keys)

