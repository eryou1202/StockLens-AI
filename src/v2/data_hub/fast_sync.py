"""Settled daily data only. The realtime service has no write path."""
from datetime import datetime, timedelta
import os
import pandas as pd

from .parquet_store import Store, ROOT, CUTOFF
from .providers.baostock_safe import BaoStockSafeClient
from .providers.daily_fast import (TencentQuoteBulkDailyProvider, SinaQuoteBulkDailyProvider,
                                   TencentSinaBulkDailyProvider, TushareProDailyProvider)
from .providers.normalizer import merge_and_detect_ex_dividend


def last_close(now=None):
    now = now or datetime.now()
    day = now.date() - timedelta(days=int((now.hour, now.minute) < (15,15)))
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day.isoformat()


def snapshots(day, symbols, timeout):
    providers = [TencentQuoteBulkDailyProvider(), SinaQuoteBulkDailyProvider()]
    if os.getenv("TUSHARE_TOKEN"):
        providers.insert(0, TushareProDailyProvider())
    missing = set(symbols)
    parts = []
    for source in providers:
        if not missing:
            break
        try:
            data = source.fetch_daily(day, sorted(missing), timeout=timeout).frame
            data = data[(data.date == day) & data.symbol.isin(missing) & data.close.gt(0)]
            parts.append(data)
            missing.difference_update(data.symbol)
            print(source.name, day, len(data), flush=True)
        except Exception as exc:
            print(source.name, type(exc).__name__, flush=True)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def enriched(symbol, first, end, timeout):
    from curl_cffi import requests
    bars = TencentSinaBulkDailyProvider().fetch_history(symbol,first,end,timeout=timeout).frame
    if bars.empty:
        raise ValueError("empty qfq")
    market = "1" if symbol.endswith(".SH") else "0"
    params = dict(secid=market+"."+symbol[:6],klt=101,fqt=1,beg=first.replace("-",""),
                  end=end.replace("-",""),fields1="f1,f2,f3,f4,f5,f6",
                  fields2="f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61")
    try:
        response = requests.get("https://push2his.eastmoney.com/api/qt/stock/kline/get",
                                params=params,timeout=min(7,timeout)).json()["data"]
        if response["code"] != symbol[:6]:
            raise ValueError("symbol mismatch")
        fields = {v[0]:(float(v[6]),float(v[10])) for v in
                  (line.split(",") for line in response["klines"])}
    except Exception:
        raw = requests.get("https://q.stock.sohu.com/hisHq",params=dict(code="cn_"+symbol[:6],
                  start=first.replace("-",""),end=end.replace("-",""),stat=1,order="D",
                  period="d",rt="json"),timeout=min(7,timeout)).json()[0]
        fields = {v[0]:(float(v[8])*10000,float(v[9].rstrip("%"))) for v in raw["hq"]}
    for i,k in enumerate(("amount","turn")):
        bars[k] = bars.date.map({d:v[i] for d,v in fields.items()})
    return bars


def history(client, symbol, first, end, timeout, index=False):
    try:
        result = client.query_history(symbol, first, end, is_index=index,
                                      adjustflag="3" if index else "2", timeout=timeout).frame
        if result.empty:
            raise ValueError("empty BaoStock history")
        return result
    except Exception as exc:
        from .providers.models import BlacklistCircuitOpen
        if not client.circuit_open and not isinstance(exc, BlacklistCircuitOpen):
            raise
        print("BaoStock 熔断，降级 fqkline/get，缺失成交额将保留原值", symbol, flush=True)
        return enriched(symbol,first,end,timeout)


def update(root, reg, start, end, timeout, retry, retry_only, indices):
    from .fetcher import BaoStock
    remote = BaoStock(timeout)

    def query(code, start_date, end_date, **kwargs):
        ex, n = code.split(".")
        symbol = n + "." + ex.upper()
        return remote("index" if symbol in indices else "stock",symbol,start_date,end_date)

    safe = BaoStockSafeClient(workers=1, login_fn=lambda: True, query_fn=query, logout_fn=remote.close)
    stocks, idx = Store(root), Store(root,True)
    stat = dict(indices_daily=0, bars_daily=0)
    data = stocks.read(end)
    index = idx.read(end)
    symbols = {s for s,r in reg.rows.items() if r["status"] != "delisted" and
               (retry or retry_only or not reg.skipped(s)) and (not retry_only or s in reg.failures)}
    try:
        minima = data.groupby("symbol").date.min().to_dict()
        repairs = []
        for symbol, failure in list(reg.failures.items()):
            if "qfq basis" not in failure["reason"] or symbol not in minima or reg.rows[symbol]["status"]=="delisted":
                continue
            try:
                f = history(safe,symbol,minima[symbol],end,timeout)
                f = f[(f.date>CUTOFF)&(f.date<=end)&(f.symbol==symbol)].set_index("date")
                prior = data[(data.symbol==symbol)&(data.date>CUTOFF)].set_index("date")
                if end not in f.index or not prior.index.isin(f.index).all():
                    raise ValueError("missing qfq dates")
                f = f.fillna(prior)
                if f.loc[~f.is_suspended.fillna(False),"amount"].isna().any():
                    raise ValueError("missing qfq amount")
                repairs.append(f.reset_index())
            except Exception as exc:
                print("qfq",symbol,exc,flush=True)
        if repairs:
            corrected = pd.concat(repairs,ignore_index=True)
            stat["bars_daily"] += stocks.write(corrected,revision="qfq_"+end)
            reg.observe(corrected)
            for s in corrected.symbol.unique():
                reg.success(s)
            reg.save()
            data = stocks.read(end)
            print("qfq corrected", len(repairs),flush=True)
        dates = set(index.loc[index.symbol == indices[0],"date"])
        latest = max(dates, default="")
        if latest < end:
            first = max(start, (pd.Timestamp(latest)+pd.Timedelta(days=1)).date().isoformat()) if latest else start
            if first < end or end != last_close():
                h = TencentSinaBulkDailyProvider().fetch_history(indices[0],first,end,timeout=timeout).frame
                if h.empty:
                    raise RuntimeError("missing index calendar")
                dates.update(h.date)
            if end == last_close():
                dates.add(end)
        known = {d:set(g.symbol) for d,g in data[data.date>=start].groupby("date")}
        prev = data[data.date<start].sort_values("date").drop_duplicates("symbol",keep="last")
        minima = data.groupby("symbol").date.min().to_dict()
        for day in sorted(d for d in dates if max(start,"2026-08-15") <= d <= end):
            current = data[data.date == day]
            needed = {s for s in symbols-known.get(day,set()) if (reg.rows[s]["list_date"] or start)<=day}
            required = set(indices)-set(index.loc[index.date==day,"symbol"])
            batch = snapshots(day, needed | required, timeout) if (needed or required) and day == last_close() else pd.DataFrame()
            if not batch.empty:
                ix = batch[batch.symbol.isin(indices)]
                batch = batch[batch.symbol.isin(needed)].reset_index(drop=True)
            else:
                ix = pd.DataFrame()
            for s in sorted(required-set(ix.get("symbol",[]))):
                h = history(safe,s,day,day,timeout,True)
                ix = pd.concat([ix,h[h.date==day]],ignore_index=True)
            if required:
                if set(ix.get("symbol",[])) != required:
                    raise RuntimeError(f"incomplete index data {day}")
                stat["indices_daily"] += idx.write(ix)
            gaps = needed-set(batch.get("symbol",[]))
            if gaps:
                from concurrent.futures import ThreadPoolExecutor
                def fill(s):
                    try:
                        df = enriched(s,day,day,timeout)
                        return df[(df.symbol==s)&(df.date==day)]
                    except Exception:
                        return pd.DataFrame()
                with ThreadPoolExecutor(5) as pool:
                    batch = pd.concat([batch,*pool.map(fill,sorted(gaps))],ignore_index=True)
            if not batch.empty:
                batch = batch.reset_index(drop=True)
                clean, events, _ = merge_and_detect_ex_dividend(batch,prev)
                parts = [clean]
                for event in events:
                    s = event["symbol"]
                    try:
                        full = history(safe,s,minima.get(s,day),day,timeout)
                        full = full[(full.symbol==s)&(full.date<=day)&(full.date>CUTOFF)].set_index("date")
                        old = data[(data.symbol==s)&(data.date>CUTOFF)&(data.date<day)].set_index("date")
                        if day not in full.index or not old.index.isin(full.index).all():
                            raise ValueError("incomplete qfq history")
                        original = pd.concat([old,batch[batch.symbol==s].set_index("date")])
                        full = full.fillna(original)
                        if pd.isna(full.loc[day,"amount"]) and not full.loc[day,"is_suspended"]:
                            raise ValueError("missing amount")
                        parts.append(full.reset_index())
                    except Exception as exc:
                        print("隔离除权冲突",s,str(exc),flush=True)
                rows = pd.concat(parts,ignore_index=True)
                if not rows.empty:
                    if rows.date.min() <= CUTOFF or rows.date.max()>last_close():
                        raise ValueError("unsettled or sealed partition")
                    stat["bars_daily"] += stocks.write(rows,revision="qfq_"+day if events else None)
                    reg.observe(rows)
                    current = pd.concat([current,rows[rows.date==day]])
            for s in needed & set(current.symbol):
                reg.success(s)
            for s in needed-set(current.symbol):
                reg.fail(s,"missing settled or adjusted bar "+day)
            prev = pd.concat([prev,current]).drop_duplicates("symbol",keep="last")
        if stat["bars_daily"] or reg.failures:
            reg.save()
        return dict(**stat,failures=len(reg.failures),isolated=sum(f["isolated"] for f in reg.failures.values()))
    finally:
        remote.close()

