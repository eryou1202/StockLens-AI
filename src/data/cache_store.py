from __future__ import annotations

import ast
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.ml.shadow_manifest import atomic_write_csv, atomic_write_json, file_sha256
from src.models.schemas import MarketBar, MarketDataBundle


CACHE_SCHEMA_VERSION = "market_data_cache_v2"
MARKET_BAR_FIELDS = tuple(MarketBar.model_fields)


@dataclass(frozen=True)
class CacheLookup:
    cache_status: str
    manifest_status: str
    bundle: MarketDataBundle | None
    cache_path: str
    requested_start: str
    requested_end: str
    cached_start: str | None
    cached_end: str | None
    missing_ranges: tuple[tuple[datetime, datetime], ...]
    reasons: tuple[str, ...]
    required_fields: tuple[str, ...]
    available_fields: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "cache_status": self.cache_status,
            "manifest_status": self.manifest_status,
            "cache_path": self.cache_path,
            "requested_start": self.requested_start,
            "requested_end": self.requested_end,
            "cached_start": self.cached_start,
            "cached_end": self.cached_end,
            "missing_ranges": [
                {
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                }
                for start, end in self.missing_ranges
            ],
            "reasons": list(self.reasons),
            "required_fields": list(self.required_fields),
            "available_fields": list(self.available_fields),
        }


class MarketDataCache:
    """CSV market cache with explicit identity and coverage validation."""

    def __init__(self, cache_dir: str = "data/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(
        self,
        provider: str,
        symbol: str,
        frequency: str,
        adjust_type: str,
    ) -> Path:
        safe_symbol = symbol.replace(".", "_")
        return (
            self.cache_dir
            / provider
            / frequency
            / adjust_type
            / f"{safe_symbol}.csv"
        )

    @staticmethod
    def _manifest_path(cache_path: Path) -> Path:
        return cache_path.with_suffix(cache_path.suffix + ".manifest.json")

    def save_bundle(self, bundle: MarketDataBundle) -> None:
        path = self._cache_path(
            bundle.provider,
            bundle.symbol,
            bundle.frequency,
            bundle.adjust_type,
        )
        incoming = pd.DataFrame(
            [bar.model_dump(mode="json") for bar in bundle.bars]
        )
        if incoming.empty:
            return
        if path.exists():
            try:
                existing = pd.read_csv(path, low_memory=False)
            except (OSError, pd.errors.ParserError):
                existing = pd.DataFrame()
        else:
            existing = pd.DataFrame()
        combined = pd.concat([existing, incoming], ignore_index=True, sort=False)
        combined["trade_time"] = pd.to_datetime(
            combined["trade_time"], errors="coerce"
        )
        combined = combined.loc[combined["trade_time"].notna()].copy()
        identity = [
            column
            for column in (
                "symbol",
                "trade_time",
                "frequency",
                "adjust_type",
            )
            if column in combined.columns
        ]
        combined = (
            combined.sort_values("trade_time", kind="stable")
            .drop_duplicates(identity, keep="last")
            .reset_index(drop=True)
        )
        combined["trade_time"] = combined["trade_time"].map(
            lambda value: pd.Timestamp(value).isoformat()
        )
        atomic_write_csv(path, combined)
        dates = pd.to_datetime(combined["trade_time"], errors="coerce")
        manifest = {
            "cache_name": "market_data_csv",
            "cache_path": str(path),
            "provider": bundle.provider,
            "asset_type": "stock",
            "symbols": [bundle.symbol],
            "symbol_count": 1,
            "start_date": dates.min().date().isoformat(),
            "end_date": dates.max().date().isoformat(),
            "frequency": bundle.frequency,
            "adjustment": bundle.adjust_type,
            "requested_fields": sorted(str(value) for value in combined.columns),
            "schema_version": CACHE_SCHEMA_VERSION,
            "row_count": int(len(combined)),
            "file_sha256": file_sha256(path),
        }
        atomic_write_json(self._manifest_path(path), manifest)

    def repair_missing_manifest_hashes(self) -> dict[str, int]:
        """Add integrity hashes to existing v2 sidecars without rewriting cache CSVs."""
        repaired = 0
        already_hashed = 0
        skipped = 0
        for manifest_path in sorted(self.cache_dir.rglob("*.csv.manifest.json")):
            cache_path = Path(str(manifest_path)[:-len(".manifest.json")])
            if not cache_path.is_file():
                skipped += 1
                continue
            try:
                import json

                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                skipped += 1
                continue
            if manifest.get("schema_version") != CACHE_SCHEMA_VERSION:
                skipped += 1
                continue
            if manifest.get("file_sha256"):
                already_hashed += 1
                continue
            manifest["file_sha256"] = file_sha256(cache_path)
            atomic_write_json(manifest_path, manifest)
            repaired += 1
        return {
            "repaired_manifest_count": repaired,
            "already_hashed_manifest_count": already_hashed,
            "skipped_manifest_count": skipped,
        }

    def inspect_bundle(
        self,
        provider: str,
        symbol: str,
        start_time: datetime,
        end_time: datetime,
        frequency: str,
        adjust_type: str,
        required_fields: Iterable[str] | None = None,
    ) -> CacheLookup:
        path = self._cache_path(provider, symbol, frequency, adjust_type)
        required = tuple(
            str(value)
            for value in (
                required_fields
                or ("symbol", "trade_time", "open", "high", "low", "close")
            )
        )
        base = {
            "cache_path": str(path),
            "requested_start": start_time.isoformat(),
            "requested_end": end_time.isoformat(),
            "required_fields": required,
        }
        if not path.exists():
            return CacheLookup(
                cache_status="miss",
                manifest_status="missing",
                bundle=None,
                cached_start=None,
                cached_end=None,
                missing_ranges=((start_time, end_time),),
                reasons=("cache_file_missing",),
                available_fields=(),
                **base,
            )
        try:
            frame = pd.read_csv(path, low_memory=False)
        except (OSError, pd.errors.ParserError) as exc:
            return CacheLookup(
                cache_status="invalid",
                manifest_status="unreadable",
                bundle=None,
                cached_start=None,
                cached_end=None,
                missing_ranges=((start_time, end_time),),
                reasons=(f"cache_read_error:{type(exc).__name__}",),
                available_fields=(),
                **base,
            )
        available = tuple(str(value) for value in frame.columns)
        reasons: list[str] = []
        missing_fields = sorted(set(required).difference(frame.columns))
        if missing_fields:
            reasons.append("missing_required_fields:" + ",".join(missing_fields))
        if "trade_time" not in frame.columns:
            reasons.append("missing_trade_time")
            dates = pd.Series(dtype="datetime64[ns]")
        else:
            dates = pd.to_datetime(frame["trade_time"], errors="coerce")
            if dates.notna().sum() != len(frame):
                reasons.append("invalid_trade_time")
        for column, expected in (
            ("provider", provider),
            ("frequency", frequency),
            ("adjust_type", adjust_type),
        ):
            if column not in frame.columns:
                reasons.append(f"missing_identity_field:{column}")
                continue
            actual = set(frame[column].dropna().astype(str).str.strip())
            if actual and actual != {str(expected)}:
                reasons.append(f"identity_mismatch:{column}")
        if "symbol" in frame.columns:
            actual_symbols = set(
                frame["symbol"].dropna().astype(str).str.strip().str.upper()
            )
            if actual_symbols and actual_symbols != {str(symbol).upper()}:
                reasons.append("identity_mismatch:symbol")

        manifest_path = self._manifest_path(path)
        manifest_status = "legacy_unknown"
        if manifest_path.exists():
            try:
                import json

                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest_status = "available"
                if manifest.get("schema_version") != CACHE_SCHEMA_VERSION:
                    manifest_status = "stale"
                    reasons.append("schema_version_mismatch")
                for key, expected in (
                    ("provider", provider),
                    ("frequency", frequency),
                    ("adjustment", adjust_type),
                ):
                    if str(manifest.get(key)) != str(expected):
                        reasons.append(f"manifest_identity_mismatch:{key}")
            except (OSError, ValueError):
                manifest_status = "unreadable"
                reasons.append("manifest_unreadable")

        valid_dates = dates.dropna().sort_values()
        cached_start = (
            None if valid_dates.empty else valid_dates.min().to_pydatetime()
        )
        cached_end = (
            None if valid_dates.empty else valid_dates.max().to_pydatetime()
        )
        missing_ranges = self._missing_ranges(
            start_time,
            end_time,
            cached_start,
            cached_end,
            frequency=frequency,
        )
        identity_errors = [
            value
            for value in reasons
            if (
                value.startswith("missing_")
                or "mismatch" in value
                or value in {"invalid_trade_time", "manifest_unreadable"}
            )
        ]
        if identity_errors:
            status = "stale" if "schema_version_mismatch" in reasons else "invalid"
        elif not missing_ranges:
            status = "full_hit"
        elif cached_start is None or cached_end is None:
            status = "miss"
        elif cached_end < start_time or cached_start > end_time:
            status = "miss"
        else:
            status = "partial_hit"

        sliced = pd.DataFrame()
        if status in {"full_hit", "partial_hit"}:
            mask = dates.ge(pd.Timestamp(start_time)) & dates.le(
                pd.Timestamp(end_time)
            )
            sliced = frame.loc[mask].copy()
        bundle = self._frame_to_bundle(
            sliced,
            provider=provider,
            symbol=symbol,
            start_time=start_time,
            end_time=end_time,
            frequency=frequency,
            adjust_type=adjust_type,
            status=status,
            manifest_status=manifest_status,
            path=path,
        )
        return CacheLookup(
            cache_status=status,
            manifest_status=manifest_status,
            bundle=bundle,
            cached_start=(
                None if cached_start is None else cached_start.isoformat()
            ),
            cached_end=None if cached_end is None else cached_end.isoformat(),
            missing_ranges=tuple(missing_ranges),
            reasons=tuple(reasons),
            available_fields=available,
            **base,
        )

    def load_bundle(
        self,
        provider: str,
        symbol: str,
        start_time: datetime,
        end_time: datetime,
        frequency: str,
        adjust_type: str,
    ) -> MarketDataBundle | None:
        lookup = self.inspect_bundle(
            provider,
            symbol,
            start_time,
            end_time,
            frequency,
            adjust_type,
        )
        return lookup.bundle if lookup.cache_status == "full_hit" else None

    @staticmethod
    def merge_bundles(
        cached: MarketDataBundle | None,
        fetched: Iterable[MarketDataBundle],
        *,
        symbol: str,
        start_time: datetime,
        end_time: datetime,
        frequency: str,
        adjust_type: str,
        provider: str,
    ) -> MarketDataBundle:
        bars: list[MarketBar] = []
        if cached is not None:
            bars.extend(cached.bars)
        for bundle in fetched:
            bars.extend(bundle.bars)
        by_key = {
            (bar.symbol, bar.trade_time, bar.frequency, bar.adjust_type): bar
            for bar in bars
        }
        selected = sorted(
            (
                bar
                for bar in by_key.values()
                if start_time <= bar.trade_time <= end_time
            ),
            key=lambda value: value.trade_time,
        )
        return MarketDataBundle(
            symbol=symbol,
            start_time=start_time,
            end_time=end_time,
            frequency=frequency,
            adjust_type=adjust_type,
            provider=provider,
            bars=selected,
            data_quality={
                "from_cache": cached is not None,
                "cache_status": "partial_hit" if cached is not None else "miss",
                "rows": len(selected),
                "duplicate_key_count": 0,
            },
        )

    @staticmethod
    def _missing_ranges(
        requested_start: datetime,
        requested_end: datetime,
        cached_start: datetime | None,
        cached_end: datetime | None,
        *,
        frequency: str = "1d",
    ) -> list[tuple[datetime, datetime]]:
        if cached_start is None or cached_end is None:
            return [(requested_start, requested_end)]
        ranges: list[tuple[datetime, datetime]] = []
        step = (
            timedelta(days=1)
            if str(frequency).lower() in {"1d", "d", "daily"}
            else timedelta(microseconds=1)
        )
        if requested_start < cached_start:
            ranges.append((
                requested_start,
                min(requested_end, cached_start - step),
            ))
        if requested_end > cached_end:
            ranges.append((
                max(requested_start, cached_end + step),
                requested_end,
            ))
        return [item for item in ranges if item[0] <= item[1]]

    def _frame_to_bundle(
        self,
        frame: pd.DataFrame,
        *,
        provider: str,
        symbol: str,
        start_time: datetime,
        end_time: datetime,
        frequency: str,
        adjust_type: str,
        status: str,
        manifest_status: str,
        path: Path,
    ) -> MarketDataBundle | None:
        if frame.empty:
            return None
        bars: list[MarketBar] = []
        for row in frame.to_dict(orient="records"):
            cleaned = self._clean_market_bar_row(row)
            bars.append(MarketBar(**cleaned))
        return MarketDataBundle(
            symbol=symbol,
            start_time=start_time,
            end_time=end_time,
            frequency=frequency,
            adjust_type=adjust_type,
            provider=provider,
            bars=bars,
            data_quality={
                "from_cache": True,
                "cache_status": status,
                "manifest_status": manifest_status,
                "rows": len(bars),
                "cache_path": str(path),
            },
        )

    def _clean_market_bar_row(self, row: dict[str, Any]) -> dict[str, Any]:
        cleaned = {
            key: self._nan_to_none(value)
            for key, value in row.items()
            if key in MARKET_BAR_FIELDS
        }
        if cleaned.get("trade_time") is not None:
            cleaned["trade_time"] = pd.to_datetime(
                cleaned["trade_time"]
            ).to_pydatetime()
        if cleaned.get("fetched_at") is not None:
            cleaned["fetched_at"] = pd.to_datetime(
                cleaned["fetched_at"]
            ).to_pydatetime()
        if cleaned.get("trade_status") is not None:
            cleaned["trade_status"] = str(cleaned["trade_status"])
        cleaned["raw"] = self._parse_raw_dict(cleaned.get("raw"))
        cleaned["is_st"] = self._parse_bool(cleaned.get("is_st"))
        return cleaned

    @staticmethod
    def _nan_to_none(value: Any) -> Any:
        try:
            if pd.isna(value):
                return None
        except TypeError:
            pass
        return value

    @staticmethod
    def _parse_raw_dict(value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return {}
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, dict):
                    return parsed
            except (SyntaxError, ValueError):
                return {"raw_text": text}
        return {}

    @staticmethod
    def _parse_bool(value: Any) -> bool | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"1", "1.0", "true", "yes"}:
            return True
        if text in {"0", "0.0", "false", "no"}:
            return False
        return None
