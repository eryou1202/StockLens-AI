"""BaoStock batch sync. One reusable, killable worker owns the provider session."""
from __future__ import annotations

import math
import multiprocessing as mp
import re
import socket
import os
import warnings
from .providers.baostock_safe import _is_blacklist_error
from .providers.models import BlacklistCircuitOpen
from datetime import date

import pandas as pd

from .parquet_store import ROOT, Store, iso, source_rows, save_json
from .symbol_registry import Registry

INDICES = ("000300.SH", "000905.SH", "000001.SH")
COMMON = "date,code,open,high,low,close,preclose,volume,amount,pctChg"
STOCK = COMMON + ",turn,peTTM,pbMRQ,tradestatus,isST"


def _records(rs):
    # BaoStock.get_data uses the removed pandas.DataFrame.append for pagination.
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(dict(zip(rs.fields, rs.get_row_data(), strict=True)))
    if rs.error_code != "0":
        raise RuntimeError(f"{rs.error_code}: {rs.error_msg}")
    return rows


def _worker(pipe):
    import baostock as bs
    socket.setdefaulttimeout(60)
    try:
        login = bs.login()
        if login.error_code != "0":
            raise RuntimeError(login.error_msg)
        while True:
            request = pipe.recv()
            if request is None:
                break
            kind, symbol, start, end = request
            if kind == "basic":
                rs = bs.query_stock_basic()
            elif kind == "calendar":
                rs = bs.query_trade_dates(start_date=start, end_date=end)
            else:
                code = symbol[-2:].lower() + "." + symbol[:6]
                rs = bs.query_history_k_data_plus(code, COMMON if kind == "index" else STOCK,
                      start_date=start, end_date=end, frequency="d",
                      adjustflag="3" if kind == "index" else "2")
            rows = _records(rs)
            # rs.next() may silently report EOF on an interrupted full page.
            if kind == "basic" and (not rows or len(rows) % 500 == 0 or
                                    not any(r["code"].startswith("sz.") for r in rows)):
                raise RuntimeError(f"possibly truncated basic response ({len(rows)} rows)")
            pipe.send((True, rows))
        bs.logout()
    except Exception as exc:
        pipe.send((False, str(exc)))
    finally:
        pipe.close()


class BaoStock:
    def __init__(self, timeout=30, worker=_worker, basic_timeout=240):
        if not all(math.isfinite(t) and t > 0 for t in (timeout, basic_timeout)):
            raise ValueError("timeout must be positive")
        self.timeout = timeout
        self.basic_timeout = basic_timeout
        self.worker = worker
        self.process = None
        self.ban = ROOT / "meta/baostock_blocked.json"
        self.blocked = worker is _worker and self.ban.exists()

    def close(self, force=False):
        if self.process is None:
            return
        if not force and self.process.is_alive():
            try:
                self.pipe.send(None)
            except OSError:
                pass
            self.process.join(1)
        if self.process.is_alive():
            self.process.kill()
        self.process.join(2)
        self.pipe.close()
        self.process = None

    def __call__(self, kind, symbol, start, end):
        if self.blocked:
            raise BlacklistCircuitOpen("BaoStock blocked")
        if self.process is None:
            ctx = mp.get_context("spawn")
            self.pipe, child = ctx.Pipe()
            self.process = ctx.Process(target=self.worker, args=(child,), daemon=True)
            self.process.start()
            child.close()
        try:
            self.pipe.send((kind, symbol, start, end))
            limit = self.basic_timeout if kind == "basic" else self.timeout
            if not self.pipe.poll(limit):
                raise TimeoutError(f"{symbol or kind} timeout after {limit}s")
            ok, response = self.pipe.recv()
            if not ok:
                if _is_blacklist_error(response):
                    self.blocked = True
                    save_json(self.ban, {"date":date.today().isoformat(),"reason":"provider blacklist"})
                    raise BlacklistCircuitOpen(response)
                raise RuntimeError(response)
            return response
        except BaseException:
            self.close(force=True)
            raise


def _bars(records, symbol, needed, anchor, index):
    if not records:
        raise ValueError("empty result")
    frame = pd.DataFrame(records)
    code = symbol[-2:].lower() + "." + symbol[:6]
    if not frame.code.eq(code).all():
        raise ValueError("provider symbol mismatch")
    frame["symbol"] = symbol
    if index:
        frame["tradestatus"], frame["isST"] = "1", "0"
    frame = source_rows(frame)
    if frame.is_suspended.isna().any() or (frame.close.fillna(0).le(0) & ~frame.is_suspended).any():
        raise ValueError("invalid close or trade status")
    if anchor:
        day, previous = anchor
        overlap = frame.loc[frame.date == day, "close"]
        if overlap.empty or not math.isclose(overlap.iloc[0], previous, rel_tol=1e-7, abs_tol=1e-6):
            raise ValueError(f"qfq basis changed at {day}; review before --revision")
    bars = frame.loc[frame.date.isin(needed)]
    if bars.empty:
        raise ValueError("empty result for requested sessions")
    return bars


def _sync_group(provider, reg, store, sessions, symbols, start, end, revision, retry, workers=1):
    existing = store.read(end, columns=["symbol", "date", "close", "is_suspended", "is_st"])
    if not store.indices:
        # A previous run may have stopped after replacing a partition and before
        # committing the registry. Reconcile from the durable rows on restart.
        reg.observe(existing)
    history = {s: dict(zip(g.date, g.close)) for s, g in existing.groupby("symbol")}
    pending = []
    partial = set()
    written = 0

    def flush():
        nonlocal written
        if not pending:
            return
        batch = pd.concat(pending, ignore_index=True)
        written += store.write(batch, revision=revision)
        if not store.indices:
            reg.observe(batch)
        for s in batch.symbol.unique():
            if s not in partial:
                reg.success(s)
        reg.save()
        pending.clear()

    jobs = []
    for symbol in symbols:
        row = reg.rows.get(symbol, {})
        if row.get("status") == "delisted" or (reg.skipped(symbol) and not retry):
            continue
        listed = row.get("list_date") or start
        available = history.get(symbol, {})
        needed = {d for d in sessions if d >= listed and (revision or d not in available)}
        if not needed:
            continue
        first = min(needed)
        anchor = None
        if available and not store.indices:
            if revision:
                if min(available) < start or (row.get("last_observed_date") or "") > end:
                    reg.fail(symbol, "revision must span all stored dates", immediate=True)
                    continue
            else:
                # Compare an overlapping close, including when backfilling a gap.
                valid = [d for d, price in available.items() if price > 0]
                if valid:
                    day = max((d for d in valid if d < first), default=min(valid))
                    anchor = day, available[day]
                    first = min(first, day)
        jobs.append((symbol, first, needed, anchor))
    print(f"{store.path.name}: {len(jobs)} requests / {len(symbols)} symbols", flush=True)
    def request(job):
        symbol, first, needed, anchor = job
        try:
            client = provider
            records = client("index" if store.indices else "stock", symbol, first, end)
            bars = _bars(records, symbol, needed, anchor, store.indices)
            return symbol, needed, bars, None
        except BlacklistCircuitOpen:
            raise
        except Exception as exc:
            return symbol, needed, None, str(exc) or type(exc).__name__

    for done, (symbol, needed, bars, reason) in enumerate(map(request, jobs), 1):
        if done == 1 or done % 50 == 0 or done == len(jobs):
            print(f"{store.path.name} {done}/{len(jobs)} {symbol} failures={len(reg.failures)}", flush=True)
        if reason:
            immediate = bool(re.search("empty result|delist|退市|qfq basis", reason, re.I))
            reg.fail(symbol, reason, immediate)
            continue
        missing = needed.difference(bars.date)
        if missing:
            reg.fail(symbol, f"missing {len(missing)} sessions from {min(missing)}")
            # A partial replacement could mix two adjustment bases in one history.
            if revision:
                continue
            partial.add(symbol)
        pending.append(bars)
        if len(pending) >= 300:
            flush()
    flush()
    reg.save()
    return written


def sync(end_date, start_date="2025-10-20", *, root=ROOT, timeout=30,
         retry=False, revision=None, provider=None, basic_timeout=240, basic_retries=1,
         skip_basic_refresh=False, workers=1, retry_only=False):
    start, end = iso(start_date), iso(end_date)
    if end < start or end > date.today().isoformat():
        raise ValueError("invalid date range")
    if revision is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", revision):
        raise ValueError("invalid revision identifier")
    reg = Registry(root)
    if not 1 <= workers <= 12 or basic_retries < 0:
        raise ValueError("invalid workers or retries")
    workers = 1
    if provider is None:
        from .fast_sync import update, last_close
        from .parquet_store import CUTOFF
        end = min(end, last_close())
        if end <= CUTOFF:
            raise ValueError("DEV is immutable")
        start = max(start, "2026-08-15")
        if start > end:
            raise ValueError("no completed session")
        if os.getenv("MARKET_DATA_UPGRADE_V2", "1") == "1" and reg.rows and not revision:
            return update(root, reg, start, end, timeout, retry, retry_only, INDICES)
    remote = provider if provider is not None else BaoStock(timeout, basic_timeout=basic_timeout)
    try:
        if skip_basic_refresh and not reg.rows:
            raise ValueError("--skip-basic-refresh requires a local registry")
        if not skip_basic_refresh:
            for attempt in range(basic_retries + 1):
                print(f"basic {attempt+1}/{basic_retries+1}, timeout={basic_timeout}s", flush=True)
                try:
                    basic = remote("basic", "", start, end)
                    if not basic:
                        raise ValueError("empty market metadata")
                except BlacklistCircuitOpen:
                    raise
                except Exception as exc:
                    if attempt < basic_retries:
                        print(f"basic retry: {exc}", flush=True)
                        continue
                    if not reg.rows:
                        raise
                    warnings.warn(f"basic failed: {exc}; using local registry")
                else:
                    reg.basic(basic)
                    reg.save()
                    save_json(reg.path.parent / "basic_refresh.json", {"date": end, "count": len(reg.rows)})
                break
        print(f"registry={len(reg.rows)}, calendar {start}..{end}", flush=True)
        reg.save()  # persist terminal states before issuing any per-symbol requests
        calendar = remote("calendar", "", start, end)
        sessions = {iso(r["calendar_date"]) for r in calendar if r["is_trading_day"] == "1"}
        if not calendar or any(d < start or d > end for d in sessions):
            raise ValueError("invalid market calendar")
        result = {}
        for index, symbols in ((True, INDICES), (False, sorted(reg.rows))):
            if retry_only:
                symbols = [s for s in symbols if s in reg.failures]
            store = Store(root, indices=index)
            result[store.path.name] = _sync_group(remote, reg, store, sessions, symbols,
                                                  start, end, revision, retry or retry_only,
                                                  workers if not index and provider is None else 1)
        result["failures"] = len(reg.failures)
        result["isolated"] = sum(f["isolated"] for f in reg.failures.values())
        return result
    finally:
        if provider is None:
            remote.close()
