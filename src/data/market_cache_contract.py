from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


MARKET_CACHE_READER_CONTRACT_VERSION = "market_cache_reader_contract_v1"
MARKET_CACHE_SCHEMA_VERSION = "market_data_cache_v2"

NUMERIC_MARKET_COLUMNS = (
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "volume",
    "amount",
    "turnover_rate",
    "pct_chg",
    "pe_ttm",
    "pb",
    "ps_ttm",
    "pcf_ncf_ttm",
)

_ADJUST_FLAG_TO_TYPE = {
    "1": "hfq",
    "1.0": "hfq",
    "2": "qfq",
    "2.0": "qfq",
    "3": "none",
    "3.0": "none",
}
_SYMBOL_PREFIX = re.compile(r"^(sh|sz|bj)[._](\d{6})$", re.IGNORECASE)
_SYMBOL_SUFFIX = re.compile(r"^(\d{6})[._](sh|sz|bj)$", re.IGNORECASE)


class MarketCacheContractError(ValueError):
    """Raised when a cache frame cannot satisfy the reader contract."""


def market_cache_file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_market_cache_frame(
    frame: pd.DataFrame,
    *,
    fallback_symbol: str,
) -> pd.DataFrame:
    """Normalize cache aliases without renaming two sources to one column."""
    duplicate_columns = sorted({
        str(value)
        for value in frame.columns[frame.columns.duplicated(keep=False)]
    })
    if duplicate_columns:
        raise MarketCacheContractError(
            "market cache contains duplicate column names: "
            + ", ".join(duplicate_columns)
        )

    result = frame.copy()
    date_candidates = [
        pd.to_datetime(result[column], errors="coerce")
        for column in ("trade_date", "trade_time", "date")
        if column in result.columns
    ]
    if not date_candidates:
        raise MarketCacheContractError(
            "market cache missing trade_date/trade_time/date"
        )
    trade_date = date_candidates[0]
    for candidate in date_candidates[1:]:
        trade_date = trade_date.combine_first(candidate)
    if trade_date.isna().any():
        invalid_count = int(trade_date.isna().sum())
        raise MarketCacheContractError(
            f"market cache contains {invalid_count} invalid trade date values"
        )
    result["trade_date"] = trade_date.dt.normalize()

    _coalesce(result, "pre_close", ("preclose",))
    _coalesce(result, "trade_status", ("tradestatus",))
    _coalesce(result, "is_st", ("isST",))
    _coalesce(result, "turnover_rate", ("turn",))
    _coalesce(result, "pct_chg", ("pctChg",))
    _coalesce_adjustment(result)

    fallback = normalize_market_symbol(fallback_symbol)
    if "symbol" not in result.columns:
        result["symbol"] = fallback
    else:
        result["symbol"] = result["symbol"].map(
            lambda value: fallback
            if _is_missing(value)
            else normalize_market_symbol(value)
        )

    if "trade_status" in result.columns:
        result["trade_status"] = result["trade_status"].map(
            _parse_trade_status
        )
    if "is_st" in result.columns:
        result["is_st"] = result["is_st"].map(_parse_is_st)
    for column in NUMERIC_MARKET_COLUMNS:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in ("provider", "frequency", "adjust_type"):
        if column in result.columns:
            result[column] = (
                result[column].astype("string").str.strip().str.lower()
            )

    duplicate_canonical = sorted({
        str(value)
        for value in result.columns[result.columns.duplicated(keep=False)]
    })
    if duplicate_canonical:
        raise MarketCacheContractError(
            "normalization produced duplicate canonical columns: "
            + ", ".join(duplicate_canonical)
        )
    return result


def inspect_market_cache_file(
    path: str | Path,
    *,
    fallback_symbol: str,
    expected_provider: str | None = None,
    expected_frequency: str | None = None,
    expected_adjustment: str | None = None,
    required_fields: Iterable[str] = (),
    require_manifest: bool = False,
    allow_missing_identity: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Read and validate one cache file using the shared reader contract."""
    source = Path(path)
    expected_symbol = normalize_market_symbol(fallback_symbol)
    record: dict[str, Any] = {
        "reader_contract_version": MARKET_CACHE_READER_CONTRACT_VERSION,
        "reader_contract_valid": False,
        "symbol": expected_symbol,
        "provider": "unknown",
        "frequency": "unknown",
        "adjustment": "unknown",
        "available_fields": [],
        "start_date": None,
        "end_date": None,
        "row_count": 0,
        "duplicate_key_count": 0,
        "manifest_status": "legacy_unknown",
        "quality_status": "invalid",
        "identity_contract_correct": False,
        "trade_time_sorted": False,
        "validation_failures": [],
    }
    try:
        raw = pd.read_csv(source, low_memory=False)
        normalized = normalize_market_cache_frame(
            raw,
            fallback_symbol=expected_symbol,
        )
    except (
        OSError,
        MarketCacheContractError,
        ValueError,
        pd.errors.ParserError,
    ) as exc:
        record["validation_failures"] = [
            f"reader_error:{type(exc).__name__}:{exc}"
        ]
        return record, None

    failures: list[str] = []
    if normalized.empty:
        failures.append("empty_normalized_frame")

    providers = _identity_values(normalized, "provider")
    frequencies = _identity_values(normalized, "frequency")
    adjustments = _identity_values(normalized, "adjust_type")
    provider = _resolve_identity(
        "provider",
        providers,
        expected_provider,
        failures,
        allow_missing_identity=allow_missing_identity,
    )
    frequency = _resolve_identity(
        "frequency",
        frequencies,
        expected_frequency,
        failures,
        allow_missing_identity=allow_missing_identity,
    )
    adjustment = _resolve_identity(
        "adjustment",
        adjustments,
        expected_adjustment,
        failures,
        allow_missing_identity=allow_missing_identity,
    )

    symbols = set(normalized["symbol"].dropna().astype(str).str.upper())
    if symbols != {expected_symbol}:
        failures.append(
            "identity_mismatch:symbol:"
            + ",".join(sorted(symbols or {"missing"}))
        )
    missing_fields = sorted(set(required_fields).difference(normalized.columns))
    if missing_fields:
        failures.append("missing_required_fields:" + ",".join(missing_fields))

    dates = normalized["trade_date"]
    duplicate_count = int(
        normalized.duplicated(
            ["symbol", "trade_date"],
            keep=False,
        ).sum()
    )
    sorted_dates = bool(dates.is_monotonic_increasing)
    if duplicate_count:
        failures.append(f"duplicate_market_keys:{duplicate_count}")
    if not sorted_dates:
        failures.append("trade_dates_not_sorted")

    manifest_status, manifest_failures = _inspect_manifest(
        source,
        expected_symbol=expected_symbol,
        expected_provider=expected_provider,
        expected_frequency=expected_frequency,
        expected_adjustment=expected_adjustment,
        require_manifest=require_manifest,
    )
    failures.extend(manifest_failures)
    identity_ok = not any(
        value.startswith(("identity_", "manifest_identity_"))
        for value in failures
    )
    quality = (
        "duplicate_keys"
        if duplicate_count
        else "unsorted"
        if not sorted_dates
        else "invalid"
        if failures
        else "valid"
    )
    valid = not failures
    record.update({
        "reader_contract_valid": valid,
        "provider": provider,
        "frequency": frequency,
        "adjustment": adjustment,
        "available_fields": sorted(str(value) for value in normalized.columns),
        "start_date": (
            None if normalized.empty else dates.min().date().isoformat()
        ),
        "end_date": (
            None if normalized.empty else dates.max().date().isoformat()
        ),
        "row_count": int(len(normalized)),
        "duplicate_key_count": duplicate_count,
        "manifest_status": manifest_status,
        "quality_status": quality,
        "identity_contract_correct": identity_ok,
        "trade_time_sorted": sorted_dates,
        "validation_failures": failures,
    })
    return record, normalized


def normalize_market_symbol(value: Any) -> str:
    text = str(value).strip().upper()
    prefix = _SYMBOL_PREFIX.fullmatch(text)
    if prefix:
        return f"{prefix.group(2)}.{prefix.group(1).upper()}"
    suffix = _SYMBOL_SUFFIX.fullmatch(text)
    if suffix:
        return f"{suffix.group(1)}.{suffix.group(2).upper()}"
    return text.replace("_", ".")


def _coalesce(
    frame: pd.DataFrame,
    target: str,
    aliases: tuple[str, ...],
) -> None:
    values = (
        frame[target].copy()
        if target in frame.columns
        else pd.Series(pd.NA, index=frame.index, dtype=object)
    )
    for alias in aliases:
        if alias not in frame.columns:
            continue
        missing = values.map(_is_missing)
        values = values.where(~missing, frame[alias])
    if target in frame.columns or any(alias in frame.columns for alias in aliases):
        frame[target] = values


def _coalesce_adjustment(frame: pd.DataFrame) -> None:
    values = (
        frame["adjust_type"].copy()
        if "adjust_type" in frame.columns
        else pd.Series(pd.NA, index=frame.index, dtype=object)
    )
    if "adjustment" in frame.columns:
        missing = values.map(_is_missing)
        values = values.where(~missing, frame["adjustment"])
    if "adjustflag" in frame.columns:
        mapped = (
            frame["adjustflag"]
            .map(lambda value: None if _is_missing(value) else str(value).strip())
            .map(_ADJUST_FLAG_TO_TYPE)
        )
        missing = values.map(_is_missing)
        values = values.where(~missing, mapped)
    if any(
        column in frame.columns
        for column in ("adjust_type", "adjustment", "adjustflag")
    ):
        frame["adjust_type"] = (
            values.astype("string").str.strip().str.lower()
        )


def _inspect_manifest(
    path: Path,
    *,
    expected_symbol: str,
    expected_provider: str | None,
    expected_frequency: str | None,
    expected_adjustment: str | None,
    require_manifest: bool,
) -> tuple[str, list[str]]:
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    if not manifest_path.exists():
        return (
            "missing" if require_manifest else "legacy_validated",
            ["manifest_missing"] if require_manifest else [],
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return "unreadable", [f"manifest_unreadable:{type(exc).__name__}"]

    failures: list[str] = []
    if manifest.get("schema_version") != MARKET_CACHE_SCHEMA_VERSION:
        failures.append("manifest_schema_version_mismatch")
    for key, expected in (
        ("provider", expected_provider),
        ("frequency", expected_frequency),
        ("adjustment", expected_adjustment),
    ):
        if expected is None:
            continue
        actual = str(manifest.get(key, "")).strip().lower()
        if actual != str(expected).strip().lower():
            failures.append(f"manifest_identity_mismatch:{key}")
    manifest_symbols = {
        normalize_market_symbol(value)
        for value in manifest.get("symbols", [])
        if not _is_missing(value)
    }
    if manifest_symbols and manifest_symbols != {expected_symbol}:
        failures.append("manifest_identity_mismatch:symbol")
    expected_hash = str(manifest.get("file_sha256", "")).strip().lower()
    if not expected_hash:
        failures.append("manifest_file_sha256_missing")
    elif expected_hash != market_cache_file_sha256(path).lower():
        failures.append("manifest_file_sha256_mismatch")
    return ("available" if not failures else "invalid"), failures


def _resolve_identity(
    name: str,
    values: list[str],
    expected: str | None,
    failures: list[str],
    *,
    allow_missing_identity: bool,
) -> str:
    normalized_expected = (
        None if expected is None else str(expected).strip().lower()
    )
    if len(values) > 1:
        failures.append(f"identity_multiple_values:{name}")
        return "unknown"
    if values:
        actual = values[0]
        if normalized_expected is not None and actual != normalized_expected:
            failures.append(f"identity_mismatch:{name}:{actual}")
        return actual
    if normalized_expected is not None and allow_missing_identity:
        return normalized_expected
    if normalized_expected is not None:
        failures.append(f"identity_missing:{name}")
    return "unknown"


def _identity_values(frame: pd.DataFrame, column: str) -> list[str]:
    if column not in frame.columns:
        return []
    return sorted(
        frame[column]
        .dropna()
        .astype(str)
        .str.strip()
        .str.lower()
        .loc[lambda values: values.ne("")]
        .unique()
        .tolist()
    )


def _parse_trade_status(value: Any) -> str | None:
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        return "1" if value else "0"
    text = str(value).strip().lower()
    if text in {"1", "1.0", "true"}:
        return "1"
    if text in {"0", "0.0", "false"}:
        return "0"
    return text


def _parse_is_st(value: Any) -> bool | None:
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "1.0", "true"}:
        return True
    if text in {"0", "0.0", "false"}:
        return False
    return None


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        if bool(pd.isna(value)):
            return True
    except (TypeError, ValueError):
        return False
    return isinstance(value, str) and not value.strip()
