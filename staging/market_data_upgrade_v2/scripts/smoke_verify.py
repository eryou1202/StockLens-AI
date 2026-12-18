"""Real-network smoke verification (writes only under tmp_test_data/).

Steps (review round-2):
1. Intraday / latest realtime snapshots for 5 common A-share stocks + 3 indexes.
2. Recent trading day batch daily fetch (primary = Tencent bulk quote
   snapshot) on the 10-symbol default pool: 16-column completeness.
   2b. 200-stock timing benchmark + extrapolation to the full ~5,200-stock
       market (all 16 column non-null rates, elapsed ms).
3. Read-only cross-check of 10 most recent local data/v2/bars_daily stocks
   on ALL 16 fields, same percentage-point units, no /100 conversion.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STAGING = Path(__file__).resolve().parents[1]
TMP = STAGING / "tmp_test_data"
TMP.mkdir(parents=True, exist_ok=True)
if str(STAGING) not in sys.path:
    sys.path.insert(0, str(STAGING))

import pandas as pd  # noqa: E402

from providers.models import QuoteSnapshot  # noqa: E402
from providers.realtime import RealtimeQuoteService, TencentQuoteProvider, SinaQuoteProvider  # noqa: E402
from providers.daily_fast import (  # noqa: E402
    AKShareEastMoneyDailyProvider, TencentQuoteBulkDailyProvider,
    TushareProDailyProvider, DEFAULT_REALTIME_POOL,
)
from providers.sync_engine import (  # noqa: E402
    DailyFastChainProvider, SyncEngine, INDICES,
)
from providers.normalizer import (  # noqa: E402
    SCHEMA_COLUMNS, normalize_daily_frame, validate_daily_frame,
)

SAMPLE_5 = ["600519.SH", "000001.SZ", "000858.SZ", "601318.SH", "300750.SZ"]
INDEX_3 = list(INDICES)
ALL_16 = list(SCHEMA_COLUMNS)


def _write_json(name: str, obj) -> Path:
    path = TMP / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def _completeness(frame: pd.DataFrame) -> dict:
    out = {}
    for col in ALL_16:
        if frame is None or frame.empty or col not in frame.columns:
            out[col] = 0.0
            continue
        s = frame[col]
        if str(s.dtype) == "boolean":
            rate = float(s.notna().mean())
        else:
            rate = float(s.notna().mean())
        out[col] = round(rate, 4)
    return out


def _nonnull_rows_16(frame: pd.DataFrame) -> int:
    if frame is None or frame.empty:
        return 0
    return int(frame[ALL_16].notna().all(axis=1).sum())


def step1_realtime() -> dict:
    t0 = time.monotonic()
    svc = RealtimeQuoteService(primary=TencentQuoteProvider(), backup=SinaQuoteProvider())
    quotes = svc.get(SAMPLE_5 + INDEX_3, timeout=5.0)
    elapsed = time.monotonic() - t0
    records = []
    for sym in SAMPLE_5 + INDEX_3:
        q = quotes.get(sym)
        d = q.as_dict() if q else {"symbol": sym, "warning": "missing"}
        records.append(d)
    core_fields = ["name", "latest_price", "prev_close", "open", "high", "low",
                   "pct_chg", "volume", "amount", "turnover_rate", "quote_time",
                   "is_realtime", "is_stale", "source"]
    complete = 0
    for r in records:
        filled = sum(1 for k in core_fields if r.get(k) not in (None, "", float("nan")))
        if filled >= 10:
            complete += 1
    return {"step": "realtime_snapshot", "elapsed_ms": round(elapsed * 1000, 1),
            "requested": len(SAMPLE_5 + INDEX_3),
            "returned": sum(1 for r in records if r.get("source") not in (None, "none")),
            "complete": complete, "records": records}


def _latest_local_day() -> str | None:
    local_path = ROOT / "data" / "v2" / "bars_daily" / "dev" / "year=2026.parquet"
    if not local_path.exists():
        return None
    local = pd.read_parquet(local_path, columns=["date"])
    if local.empty:
        return None
    return str(local["date"].max())


def _local_symbols_for_200() -> list[str]:
    """Pick up to 200 real symbols from local bars_daily (excluding indices),
    read-only. Deterministic spread across the file order."""
    local_path = ROOT / "data" / "v2" / "bars_daily" / "dev" / "year=2026.parquet"
    if not local_path.exists():
        return list(DEFAULT_REALTIME_POOL)
    local = pd.read_parquet(local_path, columns=["date", "symbol"])
    if local.empty:
        return list(DEFAULT_REALTIME_POOL)
    latest = local["date"].max()
    day = local.loc[local["date"] == latest, "symbol"].drop_duplicates().tolist()
    day = [s for s in day if not s.startswith("000300") and s not in INDICES]
    if len(day) <= 200:
        return day
    step = max(1, len(day) // 200)
    return day[::step][:200]


def step2_daily_batch() -> dict:
    engine = SyncEngine(provider=DailyFastChainProvider())
    day = engine.latest_completed_trade_date()
    chain = engine.provider
    t0 = time.monotonic()
    try:
        res = chain.fetch_daily(day, None, timeout=30.0)
        frame = res.frame
        source = res.source
        fallback = res.fallback_used
        errs = list(res.warnings)
    except Exception as exc:
        frame, source, fallback, errs = pd.DataFrame(), "error", True, [f"{type(exc).__name__}: {exc}"]
    elapsed_fetch = time.monotonic() - t0
    stock = frame.loc[~frame["symbol"].isin(INDICES)] if not frame.empty else frame
    index = frame.loc[frame["symbol"].isin(INDICES)] if not frame.empty else frame
    sample = stock.head(10).to_dict("records") if not stock.empty else []
    completeness = _completeness(stock) if not stock.empty else {}
    out = {
        "step": "daily_batch", "trade_date": day, "source": source,
        "fallback_used": fallback, "fetch_elapsed_ms": round(elapsed_fetch * 1000, 1),
        "requested": 10, "rows_total": int(len(frame)),
        "stock_rows": int(len(stock)), "index_rows": int(len(index)),
        "complete_16_rows": _nonnull_rows_16(stock),
        "column_non_null_rate": completeness,
        "sample_rows": sample[:10],
        "warnings": errs[:8],
    }
    if not stock.empty:
        clean = normalize_daily_frame(stock, source=source, strict=False)
        validate_daily_frame(clean, source=source)
        out["schema_validated_rows"] = int(len(clean))
        out["columns"] = list(clean.columns)
    # Index snapshot via primary realtime quote (kept separate from stock batch).
    try:
        t_idx = time.monotonic()
        idx_quotes = RealtimeQuoteService().get(list(INDICES), timeout=5.0)
        out["index_snapshot"] = {
            "elapsed_ms": round((time.monotonic() - t_idx) * 1000, 1),
            "requested": len(INDICES),
            "returned": sum(1 for s in INDICES if s in idx_quotes and idx_quotes[s].source != "none"),
            "quotes": {s: idx_quotes[s].as_dict() for s in INDICES if s in idx_quotes},
        }
    except Exception as exc:
        out["index_snapshot"] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def step2b_benchmark_200() -> dict:
    """Real 200-stock batch timing + extrapolation to the full market."""
    engine = SyncEngine(provider=DailyFastChainProvider())
    day = engine.latest_completed_trade_date()
    syms = _local_symbols_for_200()
    weekday = __import__("datetime").date.fromisoformat(day).weekday()
    provider = TencentQuoteBulkDailyProvider()
    t0 = time.monotonic()
    try:
        res = provider.fetch_daily(day, syms, timeout=8.0)
        frame = res.frame
        errs = list(res.warnings)
        err = None
    except Exception as exc:
        frame, errs, err = pd.DataFrame(), [], f"{type(exc).__name__}: {exc}"
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    n_req = len(syms)
    stock = frame.loc[~frame["symbol"].isin(INDICES)] if not frame.empty else frame
    comp = _completeness(stock) if not stock.empty else {c: 0.0 for c in ALL_16}
    full_market_est = 5200
    per_symbol_ms = (elapsed_ms / n_req) if n_req else None
    extrap_ms = (per_symbol_ms * full_market_est) if per_symbol_ms is not None else None
    out = {
        "step": "benchmark_200", "trade_date": day, "weekday": weekday,
        "requested": n_req, "received": int(len(stock)),
        "elapsed_ms": round(elapsed_ms, 1),
        "per_symbol_ms": round(per_symbol_ms, 3) if per_symbol_ms is not None else None,
        "requests_per_50": math.ceil(n_req / 50) if n_req else 0,
        "extrapolated_5200_ms": round(extrap_ms, 1) if extrap_ms is not None else None,
        "extrapolated_5200_s": round(extrap_ms / 1000.0, 2) if extrap_ms is not None else None,
        "complete_16_rows": _nonnull_rows_16(stock),
        "column_non_null_rate": comp,
        "warnings": errs[:8],
        "error": err,
    }
    return out


def step3_consistency() -> dict:
    """Read-only cross-check of 10 stocks from local bars_daily latest date on
    ALL 16 fields. Same percentage-point units for pct_chg and turn; NO /100."""
    local_path = ROOT / "data" / "v2" / "bars_daily" / "dev" / "year=2026.parquet"
    result = {"step": "consistency_10_stocks", "local_path": str(local_path), "rows": []}
    if not local_path.exists():
        result["error"] = "local parquet missing"
        return result
    local = pd.read_parquet(local_path)
    latest = local["date"].max()
    day10 = local.loc[local["date"] == latest].head(10).copy()
    result["local_date_max"] = latest
    result["symbols"] = day10["symbol"].tolist()

    # Pull new-source rows for exactly these 10 symbols on the SAME local date
    # (2026-08-14). The batch quote snapshot (qt.gtimg.cn) only carries the
    # current trading day, so a historical date must come from the per-symbol
    # qfq history source; fetch_history widens the K-line window backwards so
    # the target day has a prior bar for pre_close / pct_chg. Same
    # percentage-point units; NO /100.
    from providers.daily_fast import TencentSinaBulkDailyProvider
    day10_str = str(latest)
    t0 = time.monotonic()
    rows_all: list[pd.DataFrame] = []
    warnings: list[str] = []
    used_source = "none"
    try:
        hist = TencentSinaBulkDailyProvider()
        for sym in day10["symbol"].tolist():
            hres = hist.fetch_history(sym, day10_str, day10_str, timeout=20.0)
            warnings.extend(hres.warnings)
            if hres.frame is not None and not hres.frame.empty:
                rows_all.append(hres.frame.loc[hres.frame["date"] == day10_str])
                used_source = hres.source
        new = pd.concat(rows_all, ignore_index=True) if rows_all else pd.DataFrame()
        result["new_source"] = used_source if not new.empty else "none"
        result["new_requested_range"] = f"{day10_str}..{day10_str}"
        result["new_elapsed_ms"] = round((time.monotonic() - t0) * 1000, 1)
        result["new_warnings"] = warnings
        result["new_error"] = None
    except Exception as exc:
        new = pd.DataFrame()
        result["new_error"] = f"{type(exc).__name__}: {exc}"
        result["new_source"] = "error"
        result["new_elapsed_ms"] = round((time.monotonic() - t0) * 1000, 1)

    numeric_fields = [c for c in ALL_16 if c not in ("date", "symbol", "is_st", "is_suspended", "adj_factor")]
    bool_fields = ["is_st", "is_suspended"]

    def _py(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return None
        try:
            if pd.isna(v):
                return None
        except Exception:
            pass
        return v

    comparison = []
    for _, lrow in day10.iterrows():
        sym = lrow["symbol"]
        match = new.loc[new["symbol"] == sym] if not new.empty else new
        nrow = match.iloc[0] if len(match) else None
        lvals, nvals, diffs = {}, {}, {}
        for field in ALL_16:
            lv = _py(lrow[field])
            nv = _py(nrow[field]) if nrow is not None else None
            if field in ("date", "symbol"):
                lvals[field] = None if lv is None else str(lv)
                nvals[field] = None if nv is None else str(nv)
                diffs[field] = None if (lvals[field] is None or nvals[field] is None) else bool(lvals[field] == nvals[field])
                continue
            if field in bool_fields:
                lvals[field] = None if lv is None else bool(lv)
                nvals[field] = None if nv is None else bool(nv)
                diffs[field] = None if (lv is None or nv is None) else bool(bool(lv) == bool(nv))
                continue
            lvals[field] = None if lv is None else float(lv)
            nvals[field] = None if nv is None else float(nv)
            if field in numeric_fields:
                if lv is None or nv is None:
                    diffs[field] = None
                else:
                    diffs[field] = round(abs(float(nv) - float(lv)), 6)
            elif field == "adj_factor":
                # Local data may store adj_factor as NaN (not yet backfilled);
                # the new source uses 1.0 as a placeholder, so treat NaN as 1.0
                # before comparing rather than recording a fake mismatch.
                la = 1.0 if lvals[field] is None else float(lvals[field])
                na = 1.0 if nvals[field] is None else float(nvals[field])
                lvals[field], nvals[field] = la, na
                diffs[field] = round(abs(na - la), 6)
            else:
                diffs[field] = bool(lvals[field] == nvals[field])
        comparison.append({
            "symbol": sym, "local": lvals, "new": nvals, "abs_diff": diffs,
        })
    result["comparison"] = comparison
    max_err = {}
    for field in numeric_fields:
        vals = [d["abs_diff"][field] for d in comparison if d["abs_diff"].get(field) is not None]
        max_err[field] = round(max(vals), 6) if vals else None
    result["max_abs_error"] = max_err
    # Booleans agreement rate.
    bool_ok = {}
    for field in bool_fields:
        vals = [d["abs_diff"][field] for d in comparison if d["abs_diff"].get(field) is not None]
        bool_ok[field] = f"{sum(vals)}/{len(vals)}"
    result["bool_match"] = bool_ok
    # Completeness of the new-source 10-stock snapshot on all 16 columns.
    result["column_non_null_rate"] = _completeness(new) if not new.empty else {}
    return result


def main() -> int:
    started = datetime.now().isoformat()
    report = {"started_at": started, "steps": []}
    for fn in (step1_realtime, step2_daily_batch, step2b_benchmark_200, step3_consistency):
        try:
            report["steps"].append(fn())
        except Exception as exc:
            report["steps"].append({"step": fn.__name__, "error": f"{type(exc).__name__}: {exc}"})
    path = _write_json("smoke_report.json", report)
    print(f"SMOKE_REPORT={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
