from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.data.cache_store import CACHE_SCHEMA_VERSION
from src.ml.shadow_manifest import atomic_write_json


CACHE_STATUSES = {"full_hit", "partial_hit", "miss", "invalid", "stale"}


@dataclass(frozen=True)
class CacheRequestContract:
    provider: str
    asset_type: str
    symbols: tuple[str, ...]
    start_date: str
    end_date: str
    frequency: str
    adjustment: str
    requested_fields: tuple[str, ...]
    schema_version: str = CACHE_SCHEMA_VERSION

    @property
    def universe_hash(self) -> str:
        payload = json.dumps(
            sorted(str(value).upper() for value in self.symbols),
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "universe_hash": self.universe_hash}


def evaluate_cache_coverage(
    cache: dict[str, Any],
    request: CacheRequestContract,
) -> dict[str, Any]:
    reasons: list[str] = []
    if not cache:
        return {"cache_status": "miss", "reasons": ["cache_missing"]}
    for field, expected in (
        ("provider", request.provider),
        ("asset_type", request.asset_type),
        ("frequency", request.frequency),
        ("adjustment", request.adjustment),
    ):
        if str(cache.get(field)) != str(expected):
            reasons.append(f"{field}_mismatch")
    if cache.get("schema_version") in {None, "", "legacy_unknown"}:
        manifest_status = "legacy_unknown"
    elif str(cache.get("schema_version")) != request.schema_version:
        manifest_status = "stale"
        reasons.append("schema_version_mismatch")
    else:
        manifest_status = "available"

    cached_symbols = {
        str(value).upper() for value in cache.get("symbols") or []
    }
    requested_symbols = {
        str(value).upper() for value in request.symbols
    }
    missing_symbols = sorted(requested_symbols - cached_symbols)
    cached_fields = {str(value) for value in cache.get("requested_fields") or []}
    missing_fields = sorted(set(request.requested_fields) - cached_fields)
    cached_start = pd.to_datetime(cache.get("start_date"), errors="coerce")
    cached_end = pd.to_datetime(cache.get("end_date"), errors="coerce")
    requested_start = pd.Timestamp(request.start_date)
    requested_end = pd.Timestamp(request.end_date)
    missing_date_ranges: list[dict[str, str]] = []
    if pd.isna(cached_start) or pd.isna(cached_end):
        reasons.append("invalid_date_coverage")
    else:
        if cached_start > requested_start:
            missing_date_ranges.append({
                "start": requested_start.date().isoformat(),
                "end": (cached_start - pd.Timedelta(days=1)).date().isoformat(),
            })
        if cached_end < requested_end:
            missing_date_ranges.append({
                "start": (cached_end + pd.Timedelta(days=1)).date().isoformat(),
                "end": requested_end.date().isoformat(),
            })
    if missing_symbols:
        reasons.append("partial_symbol_coverage")
    if missing_fields:
        reasons.append("missing_required_fields")
    if missing_date_ranges:
        reasons.append("partial_date_coverage")

    mismatch = [
        reason for reason in reasons
        if reason.endswith("_mismatch") or reason == "invalid_date_coverage"
    ]
    if "schema_version_mismatch" in reasons:
        status = "stale"
    elif mismatch or missing_fields:
        status = "invalid"
    elif not missing_symbols and not missing_date_ranges:
        status = "full_hit"
    elif cached_symbols & requested_symbols and not pd.isna(cached_start):
        status = "partial_hit"
    else:
        status = "miss"
    return {
        "cache_status": status,
        "manifest_status": manifest_status,
        "reasons": reasons,
        "missing_symbols": missing_symbols,
        "missing_fields": missing_fields,
        "missing_date_ranges": missing_date_ranges,
        "requested_contract": request.as_dict(),
    }


def merge_market_frames(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    valid = [frame.copy() for frame in frames if frame is not None and not frame.empty]
    if not valid:
        return pd.DataFrame()
    combined = pd.concat(valid, ignore_index=True, sort=False)
    required = {"symbol", "trade_time"}
    if not required.issubset(combined.columns):
        raise ValueError(f"market cache merge missing keys: {sorted(required - set(combined.columns))}")
    combined["trade_time"] = pd.to_datetime(
        combined["trade_time"], errors="coerce"
    )
    if combined["trade_time"].isna().any():
        raise ValueError("market cache merge contains invalid trade_time")
    keys = [
        column for column in
        ("provider", "symbol", "trade_time", "frequency", "adjust_type")
        if column in combined.columns
    ]
    combined = (
        combined.sort_values(keys, kind="stable")
        .drop_duplicates(keys, keep="last")
        .reset_index(drop=True)
    )
    return combined


class CacheCoverageAuditor:
    def __init__(self, data_root: str | Path = "data") -> None:
        self.data_root = Path(data_root)

    def audit(self) -> dict[str, Any]:
        records = [
            self._root_record(path)
            for path in self._cache_roots()
        ]
        return {
            "audit_version": "cache_coverage_audit_v1",
            "generated_on": date.today().isoformat(),
            "cache_count": len(records),
            "status_counts": self._counts(
                record["cache_status"] for record in records
            ),
            "caches": records,
            "network_access_used": False,
        }

    def write(self, path: str | Path) -> dict[str, Any]:
        payload = self.audit()
        atomic_write_json(path, payload)
        return payload

    def _cache_roots(self) -> list[Path]:
        if not self.data_root.exists():
            return []
        roots: set[Path] = set()
        for path in self.data_root.rglob("*.csv"):
            parts = [value.lower() for value in path.parts]
            if "cache" not in parts and not any(
                "cache" in value for value in parts
            ):
                continue
            if len(path.parents) >= 3:
                roots.add(path.parent)
        return sorted(roots, key=lambda value: str(value).lower())

    def _root_record(self, root: Path) -> dict[str, Any]:
        files = sorted(root.glob("*.csv"))
        sample = files[0] if files else None
        columns: list[str] = []
        provider = "unknown"
        frequency = "unknown"
        adjustment = "unknown"
        starts: list[pd.Timestamp] = []
        ends: list[pd.Timestamp] = []
        unreadable_files = 0
        duplicate_key_count = 0
        duplicate_file_count = 0
        unsorted_file_count = 0
        if sample is not None:
            try:
                with sample.open("r", encoding="utf-8-sig", newline="") as handle:
                    reader = csv.DictReader(handle)
                    columns = list(reader.fieldnames or [])
                    first = next(reader, None)
                if first:
                    provider = str(first.get("provider") or "unknown")
                    frequency = str(first.get("frequency") or "unknown")
                    adjustment = str(
                        first.get("adjust_type") or "unknown"
                    )
            except (OSError, csv.Error):
                columns = []
        for file_path in files:
            integrity = self._file_integrity(file_path)
            if integrity is None:
                unreadable_files += 1
                continue
            starts.append(integrity["start"])
            ends.append(integrity["end"])
            duplicate_key_count += int(integrity["duplicate_key_count"])
            duplicate_file_count += int(integrity["duplicate_key_count"] > 0)
            unsorted_file_count += int(not integrity["trade_time_sorted"])
        start_date = (
            None if not starts else min(starts).date().isoformat()
        )
        end_date = None if not ends else max(ends).date().isoformat()
        common_start = (
            None if len(starts) != len(files) else max(starts).date().isoformat()
        )
        common_end = (
            None if len(ends) != len(files) else min(ends).date().isoformat()
        )
        manifest_count = sum(
            self._manifest_path(path).exists() for path in files
        )
        raw_manifest_status = (
            "available"
            if files and manifest_count == len(files)
            else "legacy_unknown"
        )
        content_validated = bool(
            files
            and unreadable_files == 0
            and duplicate_key_count == 0
            and {"symbol", "trade_time"}.issubset(columns)
        )
        manifest_status = (
            "legacy_validated"
            if raw_manifest_status == "legacy_unknown" and content_validated
            else raw_manifest_status
        )
        known_risk: list[str] = []
        if manifest_status == "legacy_unknown":
            known_risk.append("cache_has_no_complete_manifest")
        if not {"symbol", "trade_time"}.issubset(columns):
            known_risk.append("cache_identity_columns_missing")
        if unreadable_files:
            known_risk.append("cache_contains_unreadable_files")
        if duplicate_key_count:
            known_risk.append("cache_contains_duplicate_trade_time_keys")
        if unsorted_file_count:
            known_risk.append("cache_contains_unsorted_trade_time")
        if common_start and common_end and common_start > common_end:
            known_risk.append("cache_has_no_common_date_interval")
        return {
            "cache_name": "market_data_csv_directory",
            "cache_path": str(root),
            "key_fields": [
                "provider",
                "asset_type",
                "symbol",
                "start_date",
                "end_date",
                "frequency",
                "adjustment",
                "requested_fields",
                "schema_version",
            ],
            "current_key": {
                "provider": provider,
                "frequency": frequency,
                "adjustment": adjustment,
                "file_name_encodes_symbol": True,
            },
            "symbol_coverage": len(files),
            "start_date": start_date,
            "end_date": end_date,
            "common_start_date": common_start,
            "common_end_date": common_end,
            "coverage_file_count": len(files) - unreadable_files,
            "unreadable_file_count": unreadable_files,
            "duplicate_key_count": duplicate_key_count,
            "duplicate_file_count": duplicate_file_count,
            "unsorted_file_count": unsorted_file_count,
            "trade_time_content_scanned": True,
            "frequency": frequency,
            "adjustment": adjustment,
            "provider": provider,
            "schema_version": (
                CACHE_SCHEMA_VERSION
                if manifest_status == "available"
                else "legacy"
            ),
            "manifest_status": manifest_status,
            "cache_status": (
                "invalid"
                if unreadable_files or duplicate_key_count
                else "stale"
                if unsorted_file_count
                else "legacy_validated"
                if manifest_status == "legacy_validated"
                else "legacy_unknown"
                if manifest_status == "legacy_unknown"
                else "full_hit"
            ),
            "available_fields": columns,
            "known_risk": known_risk,
            "fix_required": bool(known_risk),
        }

    @staticmethod
    def _manifest_path(path: Path) -> Path:
        return path.with_suffix(path.suffix + ".manifest.json")

    @staticmethod
    def _date(value: Any) -> str | None:
        parsed = pd.to_datetime(value, errors="coerce")
        return None if pd.isna(parsed) else parsed.date().isoformat()

    @staticmethod
    def _file_bounds(path: Path) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        integrity = CacheCoverageAuditor._file_integrity(path)
        if integrity is None:
            return None
        return integrity["start"], integrity["end"]

    @staticmethod
    def _file_integrity(path: Path) -> dict[str, Any] | None:
        try:
            frame = pd.read_csv(
                path,
                usecols=lambda value: value in {"symbol", "trade_time", "date"},
                low_memory=False,
            )
        except (OSError, ValueError, pd.errors.ParserError):
            return None
        date_column = "trade_time" if "trade_time" in frame else "date"
        if date_column not in frame:
            return None
        dates = pd.to_datetime(frame[date_column], errors="coerce")
        valid = dates.dropna()
        if valid.empty:
            return None
        keys = [date_column]
        if "symbol" in frame:
            keys.insert(0, "symbol")
        duplicate_count = int(frame.duplicated(keys, keep=False).sum())
        return {
            "start": valid.min(),
            "end": valid.max(),
            "row_count": int(len(frame)),
            "duplicate_key_count": duplicate_count,
            "trade_time_sorted": bool(valid.is_monotonic_increasing),
        }

    @staticmethod
    def _last_csv_row(
        path: Path,
        fieldnames: list[str],
    ) -> dict[str, str] | None:
        if not fieldnames:
            return None
        with path.open("rb") as handle:
            handle.seek(0, 2)
            position = handle.tell()
            payload = b""
            while position > 0:
                block_size = min(8192, position)
                position -= block_size
                handle.seek(position)
                payload = handle.read(block_size) + payload
                lines = [line for line in payload.splitlines() if line.strip()]
                if len(lines) >= 2 or position == 0:
                    break
        lines = [line for line in payload.splitlines() if line.strip()]
        if len(lines) < 2:
            return None
        text = lines[-1].decode("utf-8-sig")
        values = next(csv.reader([text]), None)
        if values is None:
            return None
        return {
            fieldnames[index]: value
            for index, value in enumerate(values)
            if index < len(fieldnames)
        }

    @staticmethod
    def _counts(values: Iterable[str]) -> dict[str, int]:
        result: dict[str, int] = {}
        for value in values:
            result[str(value)] = result.get(str(value), 0) + 1
        return result
