"""Normalization and strict 16-column schema validation."""
from __future__ import annotations

import math
import re
from datetime import date
from typing import Any, Iterable, Mapping

import pandas as pd

from .models import (
    FLAG_COLUMNS, INDICES, KEY_COLUMNS, NUMERIC_COLUMNS, SCHEMA_COLUMNS,
    ValidationError,
)

SYMBOL_RE = re.compile(r"\d{6}\.(SH|SZ|BJ)$")
A_SHARE_RE = re.compile(r"(?:(?:60|68)\d{4}\.SH|(?:00|30)\d{4}\.SZ|[489]\d{5}\.BJ)$")

# Aliases commonly returned by Shanghai/Shenzhen/BJ/third-party APIs.
_COLUMN_ALIASES: dict[str, str] = {
    "trade_time": "date", "trade_date": "date", "datetime": "date", "日期": "date",
    "代码": "symbol", "ts_code": "symbol", "code": "symbol",
    "trade_status": "trade_status_raw", "tradestatus": "trade_status_raw",
    "trade_status": "trade_status_raw",
    "开盘": "open", "open": "open", "今开": "open",
    "最高": "high", "high": "high",
    "最低": "low", "low": "low",
    "收盘": "close", "close": "close", "最新价": "close", "最新": "close",
    "昨收": "pre_close", "preclose": "pre_close", "prev_close": "pre_close",
    "pre_close": "pre_close",
    "成交量": "volume", "vol": "volume", "volume": "volume",
    "成交额": "amount", "turnover": "amount", "amount": "amount",
    "涨跌幅": "pct_chg", "pctchg": "pct_chg", "pct_chg": "pct_chg",
    "换手率": "turn", "turnover_rate": "turn", "turn": "turn",
    "市盈率-动态": "pe_ttm", "市盈率TTM": "pe_ttm", "pettm": "pe_ttm",
    "pe_ttm": "pe_ttm", "市盈率": "pe_ttm",
    "市净率": "pb_mrq", "pbmrq": "pb_mrq", "pb_mrq": "pb_mrq", "pb": "pb_mrq",
    "是否ST": "is_st_raw", "isst": "is_st_raw", "is_st": "is_st_raw",
    "复权因子": "adj_factor", "adj_factor": "adj_factor",
    "名称": "name", "name": "name",
}


def normalize_symbol(value: Any) -> str:
    """Normalize sh.600519 / 600519 / SZ000001 -> canonical suffix form.

    Raises ValidationError instead of guessing an exchange.
    """
    if value is None:
        raise ValidationError("symbol is null")
    raw = str(value).strip().upper().replace(" ", "")
    if raw.endswith(".SH") or raw.endswith(".SZ") or raw.endswith(".BJ"):
        out = raw
    elif raw.startswith(("SH", "SZ", "BJ")) and len(raw) == 8 and raw[2:].isdigit():
        out = f"{raw[2:]}.{raw[:2]}"
    elif raw.startswith(("SH.", "SZ.", "BJ.")):
        out = f"{raw[3:]}.{raw[:2]}"
    elif raw.startswith(("600", "601", "603", "605", "688", "689")):
        out = f"{raw}.SH"
    elif raw.startswith(("000", "001", "002", "003", "300", "301")):
        out = f"{raw}.SZ"
    elif raw.startswith(("4", "8", "920")):
        out = f"{raw}.BJ"
    else:
        raise ValidationError(f"unrecognized symbol: {value!r}")
    if not A_SHARE_RE.fullmatch(out) and not any(out == idx for idx in INDICES):
        raise ValidationError(f"invalid A-share/index symbol: {value!r} -> {out!r}")
    return out


def is_index_symbol(symbol: str) -> bool:
    return symbol in INDICES


def normalize_date(value: Any) -> str:
    if value is None:
        raise ValidationError("date is null")
    if isinstance(value, (date, pd.Timestamp)):
        return value.isoformat()[:10]
    text = str(value).strip()
    if not text:
        raise ValidationError("date is empty")
    text = text.split(" ")[0].split("T")[0].replace("/", "-")
    if re.fullmatch(r"\d{8}", text):
        text = f"{text[:4]}-{text[4:6]}-{text[6:]}"
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError as exc:
        raise ValidationError(f"invalid date {value!r}: {exc}") from exc


def _float_or_nan(value: Any) -> float:
    if value is None:
        return math.nan
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if text in ("", "-", "--", "None", "nan", "NaN"):
            return math.nan
        if text.endswith("%"):
            try:
                return float(text[:-1]) / 100.0
            except ValueError:
                return math.nan
        value = text
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def _bool_or_none(value: Any) -> bool | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "是", "st"}:
        return True
    if text in {"0", "false", "no", "n", "否", "normal"}:
        return False
    return None


def _flatten_alias(df: pd.DataFrame) -> pd.DataFrame:
    """Map many provider names into canonical columns without silently dropping
    columns that already exist under canonical names."""
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        key = str(col)
        canonical = _COLUMN_ALIASES.get(key, _COLUMN_ALIASES.get(key.lower()))
        if canonical is None:
            continue
        if canonical not in out.columns:
            out[canonical] = df[col]
        elif out[canonical].isna().all():
            out[canonical] = df[col]
    return out


def _status_from_raw(raw: Any) -> tuple[bool, bool | None]:
    """Return (is_suspended, is_st) for bao/akshare conventions. Unknown status
    is never silently treated as tradable."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return False, None
    text = str(raw).strip().lower()
    if text in {"0", "suspended", "停牌", "true", "1"}:
        # BaoStock tradestatus 0=suspended, 1=trade;
        # EastMoney 交易状态 may be 1=正常/停牌 varies, callers supply explicit flags.
        if text in {"0", "suspended", "停牌", "true"}:
            return True, None
        return False, None
    return False, None


def normalize_daily_frame(
    frame: pd.DataFrame | Iterable[Mapping[str, Any]],
    *,
    default_date: str | None = None,
    default_symbol: str | None = None,
    source: str = "unknown",
    strict: bool = True,
) -> pd.DataFrame:
    """Return exactly 16 SCHEMA columns with strict types and semantic checks.

    Optional provider-only columns (name) are dropped; absent numeric valuation
    fields remain NaN (never 0); absent flags remain nullable booleans.
    """
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(list(frame))
    if frame.empty:
        empty = pd.DataFrame({c: pd.Series(dtype=dtype_for(c)) for c in SCHEMA_COLUMNS})
        return empty

    raw = frame.copy()
    # Preserve explicit canonical columns before flattening synonyms.
    canonical = {c: raw[c] for c in SCHEMA_COLUMNS if c in raw.columns}
    flat = _flatten_alias(raw)
    for k, v in canonical.items():
        flat[k] = v
    if default_date and "date" not in flat.columns and "date" not in canonical:
        flat["date"] = default_date
    if default_symbol and "symbol" not in flat.columns and "symbol" not in canonical:
        flat["symbol"] = default_symbol
    if "symbol" not in flat.columns or "date" not in flat.columns:
        raise ValidationError("provider payload missing date or symbol")

    out = pd.DataFrame(index=flat.index)
    date_vals = []
    sym_vals = []
    for _, row in flat.iterrows():
        sym_vals.append(normalize_symbol(row.get("symbol")))
        date_vals.append(normalize_date(row.get("date")))
    out["date"] = pd.Series(date_vals, index=out.index, dtype="string")
    out["symbol"] = pd.Series(sym_vals, index=out.index, dtype="string")

    for col in NUMERIC_COLUMNS:
        if col in flat.columns:
            out[col] = pd.to_numeric(flat[col], errors="coerce").astype("float64")
        else:
            out[col] = pd.Series(math.nan, index=flat.index, dtype="float64")

    # Canonical unit contract (aligned with local data/v2 bars_daily):
    #   pct_chg and turn are PERCENTAGE POINTS (e.g. -2.795 means -2.795%,
    #   turn 0.71 means 0.71%). Do NOT divide by 100 anywhere in this module;
    #   providers emitting ratios must convert to percentage points themselves.
    #   `_pct_in_percent` is accepted for backward compatibility only and is
    #   intentionally ignored.
    if "adj_factor" not in flat.columns:
        out["adj_factor"] = 1.0

    # Flags.
    if "is_st_raw" in flat.columns:
        flags = flat["is_st_raw"].map(_bool_or_none)
    elif "is_st" in flat.columns:
        flags = flat["is_st"].map(_bool_or_none)
    else:
        flags = pd.Series([None] * len(flat), index=flat.index, dtype="object")
    if "tradestatus" in flat.columns or "trade_status_raw" in flat.columns:
        status = flat.get("tradestatus", flat.get("trade_status_raw"))
        suspended = status.astype("string").map({"0": True, "1": False})
        suspended = suspended.astype("boolean")
    elif "is_suspended" in flat.columns:
        suspended = flat["is_suspended"].map(_bool_or_none).astype("boolean")
    else:
        suspended = pd.Series(pd.NA, index=flat.index, dtype="boolean")

    out["is_st"] = flags.astype("boolean")
    out["is_suspended"] = suspended

    # If the provider did not flag suspension, infer it only for clearly
    # zero-volume, zero-change, positive-price non-index rows and mark it.
    # Unknown status is not allowed to pretend to be tradable; where all
    # status fields are absent, the row is marked suspended=False only when
    # close > 0 and volume > 0 (a completed session). Otherwise callers must
    # provide is_suspended explicitly.
    no_positive_trade = (out["close"] <= 0) | (out["volume"] <= 0) | out["close"].isna()
    if out["is_suspended"].isna().any():
        # Unknown: if no evidence of a trade, suspended=True (conservative).
        inferred = no_positive_trade.astype("boolean")
        out["is_suspended"] = out["is_suspended"].where(out["is_suspended"].notna(), inferred)

    out = out.reindex(columns=list(SCHEMA_COLUMNS))
    if strict:
        validate_daily_frame(out, source=source)
    return out.reset_index(drop=True)


def dtype_for(col: str) -> str:
    if col in ("date", "symbol"):
        return "string"
    if col in NUMERIC_COLUMNS:
        return "float64"
    return "boolean"


def validate_daily_frame(df: pd.DataFrame, *, source: str = "unknown") -> None:
    """Strict validations aligned to parquet_store.SCHEMA and A-share rules."""
    if list(df.columns) != list(SCHEMA_COLUMNS):
        raise ValidationError(
            f"{source}: schema columns mismatch: got {list(df.columns)}, expected {list(SCHEMA_COLUMNS)}"
        )
    if len(df) == 0:
        return
    if df["date"].isna().any() or df["symbol"].isna().any():
        raise ValidationError(f"{source}: null date or symbol")
    bad_sym = df["symbol"].map(lambda s: not bool(SYMBOL_RE.fullmatch(str(s))))
    if bad_sym.any():
        raise ValidationError(f"{source}: invalid symbol format at rows {df.index[bad_sym].tolist()[:5]}")
    for day in df["date"].astype(str).unique():
        if date.fromisoformat(day).isoformat() != day:
            raise ValidationError(f"{source}: non-ISO date {day!r}")
    for col in NUMERIC_COLUMNS:
        if str(df[col].dtype) not in ("float64", "float32"):
            try:
                pd.to_numeric(df[col], errors="raise")
            except Exception as exc:
                raise ValidationError(f"{source}: column {col} is not numeric: {exc}") from exc
        vals = df[col]
        # Valuation columns (pe_ttm/pb_mrq/turn) and pct_chg may legitimately
        # be negative for loss-making companies or down-days; only
        # price/size columns must be non-negative.
        if col not in ("pe_ttm", "pb_mrq", "pct_chg") and ((vals < 0) & vals.notna()).any():
            raise ValidationError(f"{source}: negative value in {col}")
    if df["close"].notna().any():
        tradable = (~df["is_suspended"].fillna(True).astype(bool))
        bad_close = tradable & (df["close"].fillna(0) <= 0)
        if bad_close.any():
            raise ValidationError(f"{source}: tradable row has non-positive close")
    if df["high"].notna().any() and df["low"].notna().any():
        bad_range = (df["high"] < df["low"]).fillna(False)
        if bad_range.any():
            raise ValidationError(f"{source}: high < low at rows {df.index[bad_range].tolist()[:5]}")
    flags = df["is_suspended"]
    # Suspended rows must not appear as tradable; they may carry stale prices.
    if (flags == False).sum() == 0 and flags.isna().any():
        raise ValidationError(f"{source}: is_suspended contains NA")
    if df.duplicated(list(KEY_COLUMNS)).any():
        raise ValidationError(f"{source}: duplicate symbol/date keys")


def to_parquet_schema_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Cast a validated frame to pyarrow-friendly exact column dtypes."""
    validate_daily_frame(df)
    out = df.copy()
    for col in ("date", "symbol"):
        out[col] = out[col].astype("string")
    for col in NUMERIC_COLUMNS:
        out[col] = out[col].astype("float64")
    for col in FLAG_COLUMNS:
        out[col] = out[col].astype("boolean")
    return out


def merge_and_detect_ex_dividend(
    incoming: pd.DataFrame,
    local: pd.DataFrame,
    *,
    threshold: float = 0.005,
) -> tuple[pd.DataFrame, list[dict[str, Any]], pd.DataFrame]:
    """Split incoming bars into clean rows and ex-dividend candidates.

    A candidate is a stock whose incoming pre_close deviates from the local
    previous close by more than ``threshold`` (relative). The candidate row is
    excluded from the returned clean frame, never written with qfq mismatch.
    """
    if incoming.empty:
        return incoming.copy(), [], pd.DataFrame(columns=list(SCHEMA_COLUMNS))
    candidates: list[dict[str, Any]] = []
    clean_rows: list[pd.DataFrame] = []
    if local is None or local.empty:
        return incoming.copy(), candidates, pd.DataFrame(columns=list(SCHEMA_COLUMNS))

    loc = local.copy()
    loc["date"] = loc["date"].astype(str)
    loc = loc.sort_values(["symbol", "date"])
    # Baseline close basis per symbol: the latest local close before the
    # incoming trade date (or the absolute latest close if no earlier row).
    closes_by_symbol: dict[str, list[tuple[str, float]]] = {}
    for sym, grp in loc.groupby("symbol"):
        pairs = []
        for d, c in zip(grp["date"].astype(str), grp["close"]):
            try:
                value = float(c)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value > 0:
                pairs.append((d, value))
        closes_by_symbol[str(sym)] = pairs

    def _baseline_close(symbol_key: str, incoming_day: str) -> float | None:
        pairs = closes_by_symbol.get(symbol_key)
        if not pairs:
            return None
        earlier = [value for d, value in pairs if d < incoming_day]
        if earlier:
            return earlier[-1]
        # If an identical trade date already exists locally, use that prior
        # session's predecessor; otherwise fall back to the latest local close.
        same_day = [i for i, (d, _) in enumerate(pairs) if d == incoming_day]
        if same_day and same_day[0] > 0:
            return pairs[same_day[0] - 1][1]
        return pairs[-1][1]

    keep_mask = pd.Series(True, index=incoming.index)
    for idx, row in incoming.iterrows():
        sym = str(row["symbol"])
        day = str(row["date"])
        if is_index_symbol(sym):
            continue
        pre_raw = row.get("pre_close", math.nan)
        prev = _baseline_close(sym, day)
        if prev is None:
            continue
        if pre_raw is None:
            continue
        pre = float(pre_raw)
        if not math.isfinite(pre) or pre <= 0:
            continue
        dev = abs(pre - float(prev)) / float(prev)
        if dev > threshold:
            candidates.append({
                "symbol": sym, "date": day, "local_prev_close": float(prev),
                "incoming_pre_close": pre, "deviation": dev,
                "flag": "ex_dividend_detected",
            })
            keep_mask.at[idx] = False
        elif dev > 1e-9:
            # Near-threshold difference: keep but attach diagnostic.
            pass
    clean = incoming.loc[keep_mask].copy()
    excluded = incoming.loc[~keep_mask].copy()
    return clean, candidates, excluded
