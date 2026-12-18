"""Incremental features for v2.1. No change to v2.0's signed source files."""
import numpy as np
import pandas as pd
from ..features import features, NAMES
from .industry import FILE

LABELS = dict(NAMES, skew="收益偏度", flow="收盘买盘强度", bounce="回撤后反弹强度",
              residual="剔除大盘后的动量", reversal="短期反转", style="市场风格敏感度",
              relative="行业内相对强弱")


def panel_features(p):
    base = features(p)
    history = pd.read_parquet(FILE,filters=[("effective","<=",str(p.days[-1]))])
    dates = history[history.effective <= p.days[-1]].pivot(index="effective", columns="symbol", values="industry")
    # Effective date is the earliest permitted use, never backward fill.
    sectors = dates.reindex(index=dates.index.union(p.days),columns=p.cols).sort_index().ffill().loc[p.days]
    groups = pd.Series(p.take(sectors), index=p.keys).fillna("未披露")
    amount = p.amount.rolling(20).mean()
    r = p.close/p.pre_close - 1
    m = p.bench.pct_change(fill_method=None)
    flow = ((2*p.close-p.high-p.low)/(p.high-p.low).replace(0,np.nan)).mul(p.amount)
    beta = r.mul(m,axis=0).rolling(30).mean().div((m*m).rolling(30).mean(),axis=0)
    offset = p.close/p.close.shift(20)-1
    factors = dict(skew=r.rolling(20).skew(),flow=flow.rolling(5).sum()/p.amount.rolling(5).sum(),
                   bounce=p.close/p.close.rolling(20).min()-1,
                   residual=offset-beta.mul(p.bench/p.bench.shift(20)-1,axis=0),
                   reversal=-p.r5,style=beta.mul(m.rolling(10).sum(),axis=0))
    raw = base.copy()
    for k,v in factors.items():
        raw[k] = pd.Series(p.take(v),index=p.keys).groupby(level=0).rank(pct=True).sub(.5).mul(3.46).fillna(0).astype("float32")
    elig = ((p.take(amount)>=1e8) & (p.take(p.amount)>=5e7) & (p.take(p.r5)<=.12)
            & (p.take(offset)<=.25) & groups.ne("未披露").to_numpy())
    x = raw.loc[elig].copy()
    industry = groups.loc[elig]
    keys = [x.index.get_level_values(0),industry]
    # Within-industry daily ranks, tiny groups fall back to centered market scores.
    ranked = x.groupby(keys,sort=False).rank(pct=True)
    ranked -= ranked.groupby(keys,sort=False).transform("mean")
    size = industry.groupby(keys).transform("size")
    ranked = (ranked*3.46).astype("float32")
    x.loc[size>=5] = ranked.loc[size>=5]
    x["relative"] = ((ranked.ex20-ranked.ex60)*.5).astype("float32")
    return base, x, industry

