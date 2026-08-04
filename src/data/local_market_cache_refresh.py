from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import pandas as pd

from src.data.cache_store import CACHE_SCHEMA_VERSION
from src.data.market_cache_contract import (
    MARKET_CACHE_READER_CONTRACT_VERSION,
    inspect_market_cache_file,
    normalize_market_cache_frame,
)
from src.data.provider_factory import create_market_data_provider
from src.ml.shadow_manifest import atomic_write_csv, atomic_write_json, file_sha256
from src.models.schemas import MarketDataBundle


REFRESH_VERSION = "local_market_cache_refresh_v1"
REQUESTED_FIELDS = (
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "volume",
    "amount",
    "adjustflag",
    "turn",
    "tradestatus",
    "pctChg",
    "isST",
)
NORMALIZED_REQUIRED_FIELDS = (
    "symbol",
    "trade_time",
    "frequency",
    "adjust_type",
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "volume",
    "amount",
    "turnover_rate",
    "pct_chg",
    "trade_status",
    "is_st",
    "provider",
    "raw_symbol",
    "fetched_at",
)
NETWORK_REASONS = {
    "missing_recent_range",
    "historical_gap",
    "material_source_conflict",
    "schema_conflict",
    "manual_request",
}
REASON_PRIORITY = {
    "material_source_conflict": 0,
    "schema_conflict": 1,
    "historical_gap": 2,
    "missing_recent_range": 3,
    "manual_request": 4,
    "manifest_missing": 5,
}
TASK_COLUMNS = [
    "task_id",
    "symbol",
    "requested_start",
    "requested_end",
    "reason",
    "network_required",
    "conflict_date_count",
    "conflict_dates",
    "canonical_destination",
]


@dataclass(frozen=True)
class LocalMarketRefreshConfig:
    plan_path: str | Path = "data/data_quality/local_market_update_plan.json"
    oof_path: str | Path = (
        "data/ml/evaluation/unified_oof_predictions.csv"
    )
    cache_dir: str | Path = "data/ml/cache"
    provider: str = "baostock"
    frequency: str = "1d"
    adjustment: str = "qfq"
    mode: str = "dry-run"
    start: str | None = None
    end: str | None = None
    symbols: tuple[str, ...] = ()
    symbols_from_oof: bool = False
    repair_conflicts: bool = False
    conflict_summary_path: str | Path = (
        "data/ml/executable_evaluation/"
        "local_market_source_conflict_summary.json"
    )
    conflict_details_path: str | Path = (
        "data/ml/executable_evaluation/local_market_source_conflicts.csv"
    )
    coverage_index_path: str | Path = (
        "data/ml/executable_evaluation/local_market_coverage_index.csv"
    )
    coverage_summary_path: str | Path = (
        "data/ml/executable_evaluation/local_market_coverage_summary.json"
    )
    resume: bool = False
    overwrite_manifest: bool = False
    max_symbols: int | None = None
    output_dir: str | Path = "data/data_quality"

    def validate(self) -> None:
        if self.mode not in {"dry-run", "execute", "validate"}:
            raise ValueError("mode must be dry-run, execute, or validate")
        if self.frequency != "1d":
            raise ValueError("refresh v1 only supports frequency=1d")
        if self.adjustment not in {"qfq", "hfq", "none"}:
            raise ValueError("unsupported adjustment")
        if self.max_symbols is not None and self.max_symbols <= 0:
            raise ValueError("max_symbols must be positive")
        if bool(self.start) != bool(self.end):
            raise ValueError("--start and --end must be provided together")


class LocalMarketCacheRefreshService:
    """Thin, deterministic cache refresh orchestration."""

    OUTPUT_NAMES = {
        "task_matrix": "local_market_refresh_task_matrix.csv",
        "plan": "local_market_refresh_plan.json",
        "repairs": "local_market_conflict_repairs.csv",
        "repair_summary": "local_market_conflict_repair_summary.json",
        "summary": "local_market_refresh_summary.json",
    }

    def __init__(
        self,
        config: LocalMarketRefreshConfig | None = None,
        *,
        provider: Any | None = None,
        provider_factory: Callable[..., Any] = create_market_data_provider,
        replace_func: Callable[[str | Path, str | Path], None] = os.replace,
    ) -> None:
        self.config = config or LocalMarketRefreshConfig()
        self.config.validate()
        self._provider = provider
        self._provider_factory = provider_factory
        self._replace_func = replace_func

    @property
    def canonical_dir(self) -> Path:
        return (
            Path(self.config.cache_dir)
            / self.config.provider
            / self.config.frequency
            / self.config.adjustment
        )

    def run(self) -> dict[str, Any]:
        output = Path(self.config.output_dir)
        paths = {
            key: output / value for key, value in self.OUTPUT_NAMES.items()
        }
        if self.config.mode == "validate":
            return self._validate_only(paths)
        tasks, planning_context = self.build_task_matrix()
        plan = self._build_plan(tasks, planning_context)
        atomic_write_csv(paths["task_matrix"], tasks)
        atomic_write_json(paths["plan"], plan)
        if self.config.mode == "dry-run":
            repairs = self._empty_repairs()
            planned_conflicts = int(
                tasks.loc[
                    tasks["reason"].eq("material_source_conflict"),
                    "conflict_date_count",
                ].sum()
                if not tasks.empty else 0
            )
            repair_summary = self._repair_summary(
                repairs,
                attempted_conflict_count=0,
                status="dry_run",
            )
            repair_summary["planned_conflict_count"] = planned_conflicts
            repair_summary["still_conflicting_count"] = planned_conflicts
            summary = self._refresh_summary(
                status="dry_run",
                tasks=tasks,
                query_results=[],
                repair_summary=repair_summary,
                provider_stats={},
            )
            atomic_write_csv(paths["repairs"], repairs)
            atomic_write_json(paths["repair_summary"], repair_summary)
            atomic_write_json(paths["summary"], summary)
            return {
                "task_matrix": tasks,
                "plan": plan,
                "repairs": repairs,
                "repair_summary": repair_summary,
                "summary": summary,
            }
        return self._execute(tasks, plan, paths)

    def _validate_only(self, paths: dict[str, Path]) -> dict[str, Any]:
        tasks = pd.DataFrame(columns=TASK_COLUMNS)
        plan = self._build_plan(
            tasks,
            {
                "validation_only": True,
                "canonical_cache": str(self.canonical_dir),
            },
        )
        repairs = self._empty_repairs()
        repair_summary = self._repair_summary(
            repairs,
            attempted_conflict_count=0,
            status="validate",
        )
        summary = self._refresh_summary(
            status="completed",
            tasks=tasks,
            query_results=[],
            repair_summary=repair_summary,
            provider_stats={},
            validate_all=True,
        )
        atomic_write_csv(paths["task_matrix"], tasks)
        atomic_write_json(paths["plan"], plan)
        atomic_write_csv(paths["repairs"], repairs)
        atomic_write_json(paths["repair_summary"], repair_summary)
        atomic_write_json(paths["summary"], summary)
        return {
            "task_matrix": tasks,
            "plan": plan,
            "repairs": repairs,
            "repair_summary": repair_summary,
            "summary": summary,
        }

    def build_task_matrix(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        plan = self._read_json(self.config.plan_path)
        coverage_summary = self._read_json(self.config.coverage_summary_path)
        coverage_index = self._read_csv(self.config.coverage_index_path)
        conflict_details = self._read_csv(self.config.conflict_details_path)
        oof = self._read_csv(self.config.oof_path)
        symbols = self._requested_symbols(oof, coverage_summary, plan)
        expected_dates = self._oof_dates(oof)
        recent_start = plan.get("missing_start_date")
        rows: list[dict[str, Any]] = []

        per_symbol = {
            str(record.get("symbol", "")).upper(): record
            for record in coverage_summary.get(
                "per_symbol_date_coverage", []
            )
        }
        global_missing = list(
            plan.get("all_missing_trading_dates")
            or plan.get("missing_trading_dates")
            or []
        )
        for symbol in symbols:
            record = per_symbol.get(symbol, {})
            missing = list(record.get("missing_trading_dates") or global_missing)
            recent = [
                value
                for value in missing
                if recent_start is not None and str(value) >= str(recent_start)
            ]
            historical = [
                value
                for value in missing
                if recent_start is None or str(value) < str(recent_start)
            ]
            rows.extend(
                self._range_tasks(
                    symbol,
                    recent,
                    "missing_recent_range",
                    expected_dates,
                )
            )
            rows.extend(
                self._range_tasks(
                    symbol,
                    historical,
                    "historical_gap",
                    expected_dates,
                )
            )

        if self.config.repair_conflicts and not conflict_details.empty:
            classification = conflict_details.get(
                "conflict_classification",
                pd.Series("", index=conflict_details.index),
            ).astype(str)
            conflict_details = conflict_details.loc[
                classification.isin(
                    {"material_price_conflict", "schema_conflict"}
                )
            ].copy()
            conflict_details["symbol"] = (
                conflict_details["symbol"].astype(str).str.upper()
            )
            conflict_details = conflict_details.loc[
                conflict_details["symbol"].isin(symbols)
            ]
            for symbol, group in conflict_details.groupby("symbol", sort=True):
                for classification_name, reason in (
                    ("material_price_conflict", "material_source_conflict"),
                    ("schema_conflict", "schema_conflict"),
                ):
                    dates = sorted(
                        group.loc[
                            group["conflict_classification"].eq(
                                classification_name
                            ),
                            "trade_date",
                        ].dropna().astype(str).str[:10].unique()
                    )
                    if dates:
                        rows.append(
                            self._task(
                                symbol,
                                min(dates),
                                max(dates),
                                reason,
                                conflict_date_count=len(dates),
                                conflict_dates=dates,
                            )
                        )

        if self.config.start and self.config.end:
            for symbol in symbols:
                rows.append(
                    self._task(
                        symbol,
                        self.config.start,
                        self.config.end,
                        "manual_request",
                    )
                )

        if not coverage_index.empty:
            canonical = str(self.canonical_dir).replace("\\", "/").lower()
            source_root = coverage_index.get(
                "source_root",
                pd.Series("", index=coverage_index.index),
            ).astype(str).str.replace("\\", "/", regex=False).str.lower()
            canonical_rows = coverage_index.loc[
                source_root.eq(canonical)
                & coverage_index["symbol"].astype(str).str.upper().isin(symbols)
            ]
            for record in canonical_rows.to_dict(orient="records"):
                if str(record.get("manifest_status")) == "available":
                    continue
                start = record.get("start_date")
                end = record.get("end_date")
                if start and end:
                    rows.append(
                        self._task(
                            str(record["symbol"]).upper(),
                            str(start)[:10],
                            str(end)[:10],
                            "manifest_missing",
                            network_required=False,
                        )
                    )

        tasks = pd.DataFrame(rows, columns=TASK_COLUMNS)
        if not tasks.empty:
            tasks = (
                tasks.drop_duplicates(
                    ["symbol", "requested_start", "requested_end", "reason"],
                    keep="first",
                )
                .sort_values(
                    ["symbol", "requested_start", "reason"],
                    kind="stable",
                )
                .reset_index(drop=True)
            )
        context = {
            "source_plan": plan,
            "coverage_summary_available": bool(coverage_summary),
            "coverage_index_row_count": int(len(coverage_index)),
            "conflict_detail_row_count": int(len(conflict_details)),
            "oof_row_count": int(len(oof)),
            "oof_date_count": len(expected_dates),
            "requested_symbols": symbols,
        }
        return tasks, context

    def _build_plan(
        self,
        tasks: pd.DataFrame,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        batches = self._network_batches(tasks)
        distribution = (
            tasks["reason"].value_counts().sort_index().astype(int).to_dict()
            if not tasks.empty
            else {}
        )
        destinations = sorted(
            tasks["canonical_destination"].unique()
            if not tasks.empty
            else []
        )
        material = (
            tasks.loc[tasks["reason"].eq("material_source_conflict")]
            if not tasks.empty
            else pd.DataFrame()
        )
        material_dates = {
            value
            for text in material.get(
                "conflict_dates", pd.Series(dtype=str)
            ).fillna("").astype(str)
            for value in text.split("|")
            if value
        }
        return {
            "plan_version": REFRESH_VERSION,
            "mode": self.config.mode,
            "task_count": int(len(tasks)),
            "symbol_count": int(
                tasks["symbol"].nunique() if not tasks.empty else 0
            ),
            "requested_row_ranges": tasks[
                [
                    "symbol",
                    "requested_start",
                    "requested_end",
                    "reason",
                    "network_required",
                ]
            ].to_dict(orient="records"),
            "reason_distribution": distribution,
            "estimated_provider_queries": len(batches),
            "material_conflict_symbol_count": int(
                material["symbol"].nunique() if not material.empty else 0
            ),
            "material_conflict_symbol_date_count": int(
                pd.to_numeric(
                    material.get(
                        "conflict_date_count",
                        pd.Series(dtype=float),
                    ),
                    errors="coerce",
                ).fillna(0).sum()
            ),
            "material_conflict_unique_date_count": len(material_dates),
            "canonical_destination": str(self.canonical_dir),
            "would_modify_files": destinations,
            "would_create_manifests": [
                value + ".manifest.json" for value in destinations
            ],
            "network_required": bool(batches),
            "command_executed": self.config.mode == "execute",
            "provider": self.config.provider,
            "frequency": self.config.frequency,
            "adjustment": self.config.adjustment,
            "requested_fields": list(REQUESTED_FIELDS),
            "session_strategy": "one provider session for all provider queries",
            "legacy_sources_are_read_only": True,
            "context": context,
        }

    def _execute(
        self,
        tasks: pd.DataFrame,
        plan: dict[str, Any],
        paths: dict[str, Path],
    ) -> dict[str, Any]:
        provider = self._provider
        if provider is None:
            provider = self._provider_factory(
                self.config.provider,
                cache_dir=str(self.config.cache_dir),
                use_cache=False,
            )
        batches = self._network_batches(tasks)
        query_results: list[dict[str, Any]] = []
        repair_rows: list[dict[str, Any]] = []
        completed_symbols: set[str] = set()
        session = (
            provider.session()
            if hasattr(provider, "session")
            else nullcontext(provider)
        )
        with session:
            for batch in batches:
                result, repairs = self._execute_batch(provider, batch)
                query_results.append(result)
                repair_rows.extend(repairs)
                if result["status"] == "completed":
                    completed_symbols.add(batch["symbol"])

        self._write_local_manifests(tasks, completed_symbols)
        repairs = (
            pd.DataFrame(repair_rows)
            if repair_rows
            else self._empty_repairs()
        )
        attempted = int(
            tasks.loc[
                tasks["reason"].eq("material_source_conflict"),
                "conflict_date_count",
            ].sum()
            if not tasks.empty
            else 0
        )
        failed = [item for item in query_results if item["status"] == "failed"]
        missing = [
            item for item in query_results
            if item["status"] == "provider_missing"
        ]
        status = (
            "failed"
            if batches and len(failed) == len(batches)
            else "completed_partial"
            if failed or missing
            else "completed"
        )
        repair_summary = self._repair_summary(
            repairs,
            attempted_conflict_count=attempted,
            status=status,
        )
        provider_stats = (
            provider.session_stats()
            if hasattr(provider, "session_stats")
            else {}
        )
        summary = self._refresh_summary(
            status=status,
            tasks=tasks,
            query_results=query_results,
            repair_summary=repair_summary,
            provider_stats=provider_stats,
        )
        atomic_write_csv(paths["repairs"], repairs)
        atomic_write_json(paths["repair_summary"], repair_summary)
        atomic_write_json(paths["summary"], summary)
        return {
            "task_matrix": tasks,
            "plan": plan,
            "repairs": repairs,
            "repair_summary": repair_summary,
            "summary": summary,
        }

    def _execute_batch(
        self,
        provider: Any,
        batch: dict[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        symbol = batch["symbol"]
        start = datetime.fromisoformat(batch["requested_start"])
        end = datetime.fromisoformat(batch["requested_end"])
        path = self._canonical_path(symbol)
        old_hash = file_sha256(path) if path.exists() else None
        existing = self._load_canonical(path, symbol)
        try:
            bundle = provider.get_bars(
                symbol,
                start,
                end,
                frequency=self.config.frequency,
                adjust_type=self.config.adjustment,
            )
            fetched = self._bundle_to_frame(bundle)
            if fetched.empty:
                return ({
                    **batch,
                    "status": "provider_missing",
                    "returned_row_count": 0,
                    "old_source_hash": old_hash,
                    "new_source_hash": old_hash,
                    "error": None,
                }, [])
            merged = self._merge(existing, fetched)
            manifest = self._manifest_payload(
                symbol,
                merged,
                fetch_start=batch["requested_start"],
                fetch_end=batch["requested_end"],
                source_request_hash=self._request_hash(batch),
            )
            new_hash = self._atomic_commit(path, merged, manifest)
            repairs = self._conflict_repairs(
                batch,
                existing,
                fetched,
                old_hash=old_hash,
                new_hash=new_hash,
            )
            return ({
                **batch,
                "status": "completed",
                "returned_row_count": int(len(fetched)),
                "old_source_hash": old_hash,
                "new_source_hash": new_hash,
                "error": None,
            }, repairs)
        except Exception as exc:
            return ({
                **batch,
                "status": "failed",
                "returned_row_count": 0,
                "old_source_hash": old_hash,
                "new_source_hash": (
                    file_sha256(path) if path.exists() else None
                ),
                "error": f"{type(exc).__name__}: {exc}",
            }, [])

    def _bundle_to_frame(self, bundle: MarketDataBundle) -> pd.DataFrame:
        records: list[dict[str, Any]] = []
        for bar in bundle.bars:
            raw = dict(bar.raw or {})
            missing = sorted(set(REQUESTED_FIELDS).difference(raw))
            if missing:
                raise ValueError(
                    f"provider response missing requested fields: {missing}"
                )
            record = bar.model_dump(mode="json")
            record.update({
                "date": raw.get("date"),
                "code": raw.get("code"),
                "preclose": raw.get("preclose"),
                "adjustflag": raw.get("adjustflag"),
                "turn": raw.get("turn"),
                "tradestatus": raw.get("tradestatus"),
                "pctChg": raw.get("pctChg"),
                "isST": raw.get("isST"),
            })
            records.append(record)
        frame = pd.DataFrame(records)
        if frame.empty:
            return frame
        return self._normalize_frame(frame, bundle.symbol)

    def _merge(
        self,
        existing: pd.DataFrame,
        fetched: pd.DataFrame,
    ) -> pd.DataFrame:
        combined = pd.concat([existing, fetched], ignore_index=True, sort=False)
        combined = self._normalize_frame(
            combined,
            str(fetched["symbol"].iloc[0]),
        )
        combined = (
            combined.sort_values("trade_time", kind="stable")
            .drop_duplicates(["symbol", "trade_time"], keep="last")
            .reset_index(drop=True)
        )
        duplicate_count = int(
            combined.duplicated(["symbol", "trade_time"], keep=False).sum()
        )
        if duplicate_count:
            raise ValueError("canonical merge produced duplicate trade dates")
        missing = sorted(set(NORMALIZED_REQUIRED_FIELDS).difference(combined))
        if missing:
            raise ValueError(f"canonical schema missing fields: {missing}")
        combined["trade_time"] = pd.to_datetime(
            combined["trade_time"]
        ).map(lambda value: value.isoformat())
        return combined

    def _normalize_frame(
        self,
        frame: pd.DataFrame,
        symbol: str,
    ) -> pd.DataFrame:
        result = frame.copy()
        if "symbol" not in result:
            result["symbol"] = symbol
        if "code" not in result:
            result["code"] = result.get("raw_symbol")
        if "adjustflag" not in result:
            result["adjustflag"] = {
                "qfq": "2",
                "hfq": "1",
                "none": "3",
            }[self.config.adjustment]
        if "frequency" not in result:
            result["frequency"] = self.config.frequency
        if "adjust_type" not in result:
            result["adjust_type"] = self.config.adjustment
        if "provider" not in result:
            result["provider"] = self.config.provider
        if "raw_symbol" not in result:
            result["raw_symbol"] = result["code"]
        if "fetched_at" not in result:
            result["fetched_at"] = None
        result = normalize_market_cache_frame(
            result,
            fallback_symbol=symbol,
        )
        result["trade_time"] = result["trade_date"]
        if "date" not in result:
            result["date"] = result["trade_date"]
        for source, target in {
            "preclose": "pre_close",
            "turn": "turnover_rate",
            "pctChg": "pct_chg",
            "tradestatus": "trade_status",
            "isST": "is_st",
        }.items():
            if source not in result and target in result:
                result[source] = result[target]
        for field, expected in (
            ("symbol", symbol.upper()),
            ("frequency", self.config.frequency),
            ("adjust_type", self.config.adjustment),
            ("provider", self.config.provider),
        ):
            values = set(result[field].dropna().astype(str).str.lower())
            if field == "symbol":
                expected_value = expected.lower()
            else:
                expected_value = str(expected).lower()
            if values and values != {expected_value}:
                raise ValueError(f"canonical identity mismatch: {field}")
        return result

    def _load_canonical(self, path: Path, symbol: str) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        frame = pd.read_csv(path, low_memory=False)
        return self._normalize_frame(frame, symbol)

    def _atomic_commit(
        self,
        path: Path,
        frame: pd.DataFrame,
        manifest: dict[str, Any],
    ) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path = path.with_suffix(path.suffix + ".manifest.json")
        old_csv = path.read_bytes() if path.exists() else None
        old_manifest = (
            manifest_path.read_bytes() if manifest_path.exists() else None
        )
        csv_payload = frame.to_csv(index=False).encode("utf-8-sig")
        csv_hash = hashlib.sha256(csv_payload).hexdigest()
        manifest = {**manifest, "file_sha256": csv_hash}
        manifest_payload = (
            json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
        csv_temp = self._stage_bytes(path, csv_payload)
        manifest_temp = self._stage_bytes(manifest_path, manifest_payload)
        try:
            self._replace_func(csv_temp, path)
            self._replace_func(manifest_temp, manifest_path)
        except Exception:
            Path(csv_temp).unlink(missing_ok=True)
            Path(manifest_temp).unlink(missing_ok=True)
            self._restore(path, old_csv)
            self._restore(manifest_path, old_manifest)
            raise
        return csv_hash

    @staticmethod
    def _stage_bytes(path: Path, payload: bytes) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            return Path(handle.name)

    def _restore(self, path: Path, payload: bytes | None) -> None:
        if payload is None:
            path.unlink(missing_ok=True)
            return
        temp = self._stage_bytes(path, payload)
        os.replace(temp, path)

    def _manifest_payload(
        self,
        symbol: str,
        frame: pd.DataFrame,
        *,
        fetch_start: str,
        fetch_end: str,
        source_request_hash: str,
    ) -> dict[str, Any]:
        dates = pd.to_datetime(frame["trade_time"], errors="coerce")
        return {
            "cache_name": "market_data_csv",
            "provider": self.config.provider,
            "frequency": self.config.frequency,
            "adjustment": self.config.adjustment,
            "symbols": [symbol],
            "symbol_count": 1,
            "requested_fields": list(REQUESTED_FIELDS),
            "schema_version": CACHE_SCHEMA_VERSION,
            "fetch_start": fetch_start,
            "fetch_end": fetch_end,
            "actual_min_date": dates.min().date().isoformat(),
            "actual_max_date": dates.max().date().isoformat(),
            "start_date": dates.min().date().isoformat(),
            "end_date": dates.max().date().isoformat(),
            "row_count": int(len(frame)),
            "duplicate_key_count": int(
                frame.duplicated(["symbol", "trade_time"], keep=False).sum()
            ),
            "fetched_at": datetime.now().astimezone().isoformat(),
            "source_request_hash": source_request_hash,
            "available_fields": [str(value) for value in frame.columns],
        }

    def _write_local_manifests(
        self,
        tasks: pd.DataFrame,
        completed_symbols: set[str],
    ) -> None:
        if tasks.empty:
            return
        local = tasks.loc[tasks["reason"].eq("manifest_missing")]
        for record in local.to_dict(orient="records"):
            symbol = record["symbol"]
            if symbol in completed_symbols:
                continue
            path = self._canonical_path(symbol)
            manifest_path = path.with_suffix(path.suffix + ".manifest.json")
            if (
                manifest_path.exists()
                and not self.config.overwrite_manifest
            ):
                continue
            if not path.exists():
                continue
            frame = self._load_canonical(path, symbol)
            missing = sorted(
                set(NORMALIZED_REQUIRED_FIELDS).difference(frame.columns)
            )
            if missing:
                continue
            manifest = self._manifest_payload(
                symbol,
                frame,
                fetch_start=record["requested_start"],
                fetch_end=record["requested_end"],
                source_request_hash=self._request_hash(record),
            )
            manifest["file_sha256"] = file_sha256(path)
            atomic_write_json(manifest_path, manifest)

    def _conflict_repairs(
        self,
        batch: dict[str, Any],
        existing: pd.DataFrame,
        fetched: pd.DataFrame,
        *,
        old_hash: str | None,
        new_hash: str,
    ) -> list[dict[str, Any]]:
        if not any("conflict" in value for value in batch["reasons"]):
            return []
        old = existing.copy()
        if old.empty:
            old["trade_date"] = pd.Series(dtype=object)
        else:
            old["trade_date"] = pd.to_datetime(
                old["trade_time"]
            ).dt.date
        fresh = fetched.copy()
        fresh["trade_date"] = pd.to_datetime(fresh["trade_time"]).dt.date
        old_index = old.set_index("trade_date", drop=False)
        fresh_index = fresh.set_index("trade_date", drop=False)
        conflict_dates = {
            pd.Timestamp(value).date()
            for value in batch.get("conflict_dates", [])
        }
        rows: list[dict[str, Any]] = []
        available_conflict_dates = set(
            fresh_index.index.unique()
        ).intersection(conflict_dates)
        for trade_date in sorted(conflict_dates.difference(
            available_conflict_dates
        )):
            rows.append({
                "symbol": batch["symbol"],
                "trade_date": trade_date.isoformat(),
                "field": "*",
                "before_value": None,
                "provider_value": None,
                "after_value": None,
                "selected_resolution": "provider_missing",
                "old_source_hash": old_hash,
                "new_source_hash": new_hash,
            })
        for trade_date in sorted(available_conflict_dates):
            provider_row = fresh_index.loc[trade_date]
            if isinstance(provider_row, pd.DataFrame):
                provider_row = provider_row.iloc[-1]
            previous = (
                old_index.loc[trade_date]
                if trade_date in old_index.index
                else pd.Series(dtype=object)
            )
            if isinstance(previous, pd.DataFrame):
                previous = previous.iloc[-1]
            for field in ("open", "high", "low", "close", "pre_close"):
                provider_value = provider_row.get(field)
                old_value = previous.get(field)
                if pd.isna(provider_value):
                    resolution = "provider_missing"
                else:
                    resolution = "provider_refresh"
                rows.append({
                    "symbol": batch["symbol"],
                    "trade_date": trade_date.isoformat(),
                    "field": field,
                    "before_value": self._json_value(old_value),
                    "provider_value": self._json_value(provider_value),
                    "after_value": self._json_value(provider_value),
                    "selected_resolution": resolution,
                    "old_source_hash": old_hash,
                    "new_source_hash": new_hash,
                })
        return rows

    @staticmethod
    def _empty_repairs() -> pd.DataFrame:
        return pd.DataFrame(columns=[
            "symbol",
            "trade_date",
            "field",
            "before_value",
            "provider_value",
            "after_value",
            "selected_resolution",
            "old_source_hash",
            "new_source_hash",
        ])

    def _repair_summary(
        self,
        repairs: pd.DataFrame,
        *,
        attempted_conflict_count: int,
        status: str,
    ) -> dict[str, Any]:
        resolved = repairs.get(
            "selected_resolution", pd.Series(dtype=str)
        ).eq("provider_refresh")
        missing = repairs.get(
            "selected_resolution", pd.Series(dtype=str)
        ).eq("provider_missing")
        differences = (
            (
                pd.to_numeric(repairs.get("after_value"), errors="coerce")
                - pd.to_numeric(repairs.get("before_value"), errors="coerce")
            ).abs()
            if not repairs.empty
            else pd.Series(dtype=float)
        )
        return {
            "refresh_version": REFRESH_VERSION,
            "status": status,
            "attempted_conflict_count": int(attempted_conflict_count),
            "resolved_by_provider_count": int(
                repairs.loc[resolved, ["symbol", "trade_date"]]
                .drop_duplicates()
                .shape[0]
                if not repairs.empty else 0
            ),
            "resolved_conflict_field_count": int(resolved.sum()),
            "provider_missing_count": int(
                repairs.loc[missing, ["symbol", "trade_date"]]
                .drop_duplicates()
                .shape[0]
                if not repairs.empty else 0
            ),
            "still_conflicting_count": int(
                repairs.loc[missing, ["symbol", "trade_date"]]
                .drop_duplicates()
                .shape[0]
                if not repairs.empty else 0
            ),
            "symbols_repaired": int(
                repairs.loc[resolved, "symbol"].nunique()
                if not repairs.empty else 0
            ),
            "dates_repaired": int(
                repairs.loc[resolved, "trade_date"].nunique()
                if not repairs.empty else 0
            ),
            "max_price_change": (
                None if differences.dropna().empty else float(differences.max())
            ),
            "old_source_hash": sorted(
                repairs["old_source_hash"].dropna().astype(str).unique()
                if not repairs.empty else []
            ),
            "new_source_hash": sorted(
                repairs["new_source_hash"].dropna().astype(str).unique()
                if not repairs.empty else []
            ),
            "selected_resolution": "provider_refresh",
            "directory_priority_does_not_mark_conflicts_resolved": True,
        }

    def _refresh_summary(
        self,
        *,
        status: str,
        tasks: pd.DataFrame,
        query_results: list[dict[str, Any]],
        repair_summary: dict[str, Any],
        provider_stats: dict[str, Any],
        validate_all: bool = False,
    ) -> dict[str, Any]:
        result_statuses = Counter(
            str(item["status"]) for item in query_results
        )
        validation = self._validate_updated_canonical(
            query_results,
            repair_summary,
            symbols=(
                ()
                if tasks.empty or status == "dry_run"
                else tuple(tasks["symbol"].dropna().astype(str).unique())
            ),
            validate_all=validate_all,
        )
        effective_status = status
        if validation["reader_contract_invalid_symbol_count"]:
            if status == "completed":
                effective_status = (
                    "failed" if validate_all else "completed_partial"
                )
        return {
            "refresh_version": REFRESH_VERSION,
            "status": effective_status,
            "mode": self.config.mode,
            "canonical_cache": str(self.canonical_dir),
            "task_count": int(len(tasks)),
            "symbol_count": int(
                tasks["symbol"].nunique() if not tasks.empty else 0
            ),
            "provider_query_count": len(query_results),
            "query_status_distribution": dict(sorted(result_statuses.items())),
            "provider_session_stats": provider_stats,
            "requested_fields": list(REQUESTED_FIELDS),
            "repair_summary": repair_summary,
            "validation": validation,
            "reader_contract_version": validation[
                "reader_contract_version"
            ],
            "reader_contract_valid_symbol_count": validation[
                "reader_contract_valid_symbol_count"
            ],
            "reader_contract_invalid_symbol_count": validation[
                "reader_contract_invalid_symbol_count"
            ],
            "reader_contract_failures": validation[
                "reader_contract_failures"
            ],
            "network_access_used": bool(query_results),
            "legacy_cache_modified": False,
        }

    def _validate_updated_canonical(
        self,
        query_results: Sequence[dict[str, Any]],
        repair_summary: dict[str, Any],
        *,
        symbols: Sequence[str] = (),
        validate_all: bool = False,
    ) -> dict[str, Any]:
        canonical_files = (
            sorted(self.canonical_dir.glob("*.csv"))
            if self.canonical_dir.exists()
            else []
        )
        updated_symbols = {
            str(item["symbol"])
            for item in query_results
            if item.get("status") == "completed"
        }
        updated_symbols.update(str(value) for value in symbols)
        if validate_all:
            updated_symbols = {
                path.stem.replace("_", ".").upper()
                for path in canonical_files
            }
        updated_symbols = sorted(updated_symbols)
        duplicate_count = 0
        schema_missing_files: list[str] = []
        latest_dates: list[pd.Timestamp] = []
        completeness = Counter()
        row_count = 0
        manifest_hash_mismatch_count = 0
        reader_contract_failures: list[dict[str, Any]] = []
        reader_contract_valid_symbol_count = 0
        available_manifest_count = 0
        for symbol in updated_symbols:
            path = self._canonical_path(symbol)
            if not path.exists():
                schema_missing_files.append(str(path))
                reader_contract_failures.append({
                    "symbol": symbol,
                    "source_path": str(path),
                    "failures": ["cache_file_missing"],
                })
                continue
            inspection, frame = inspect_market_cache_file(
                path,
                fallback_symbol=symbol,
                expected_provider=self.config.provider,
                expected_frequency=self.config.frequency,
                expected_adjustment=self.config.adjustment,
                required_fields=NORMALIZED_REQUIRED_FIELDS,
                require_manifest=True,
            )
            if not inspection["reader_contract_valid"]:
                failures = list(inspection["validation_failures"])
                reader_contract_failures.append({
                    "symbol": symbol,
                    "source_path": str(path),
                    "failures": failures,
                })
                missing = [
                    value
                    for value in failures
                    if value.startswith("missing_required_fields:")
                ]
                schema_missing_files.extend(
                    f"{path}:{value}" for value in missing
                )
            else:
                reader_contract_valid_symbol_count += 1
            if inspection["manifest_status"] == "available":
                available_manifest_count += 1
            if any(
                "file_sha256" in value
                for value in inspection["validation_failures"]
            ):
                manifest_hash_mismatch_count += 1
            if frame is None:
                continue
            dates = frame["trade_date"]
            if dates.notna().any():
                latest_dates.append(dates.max())
            duplicate_count += int(inspection["duplicate_key_count"])
            row_count += len(frame)
            for field in ("pre_close", "trade_status", "is_st"):
                if field in frame:
                    completeness[field] += int(frame[field].notna().sum())
        return {
            "reader_contract_version": MARKET_CACHE_READER_CONTRACT_VERSION,
            "reader_contract_valid_symbol_count": (
                reader_contract_valid_symbol_count
            ),
            "reader_contract_invalid_symbol_count": len(
                reader_contract_failures
            ),
            "reader_contract_failures": reader_contract_failures,
            "canonical_symbol_count": len(canonical_files),
            "updated_symbol_count": len(updated_symbols),
            "latest_date": (
                None
                if not latest_dates
                else max(latest_dates).date().isoformat()
            ),
            "remaining_failed_or_missing_query_count": int(sum(
                item.get("status") in {"failed", "provider_missing"}
                for item in query_results
            )),
            "duplicate_key_count": duplicate_count,
            "schema_missing_file_count": len(schema_missing_files),
            "schema_missing_files": schema_missing_files,
            "preclose_complete_rate": (
                None
                if row_count == 0
                else float(completeness["pre_close"] / row_count)
            ),
            "tradestatus_complete_rate": (
                None
                if row_count == 0
                else float(completeness["trade_status"] / row_count)
            ),
            "is_st_complete_rate": (
                None
                if row_count == 0
                else float(completeness["is_st"] / row_count)
            ),
            "material_conflict_remaining_count": repair_summary.get(
                "still_conflicting_count", 0
            ),
            "coverage_manifest_count": len(
                list(self.canonical_dir.glob("*.csv.manifest.json"))
            ) if self.canonical_dir.exists() else 0,
            "available_manifest_count": available_manifest_count,
            "manifest_hash_mismatch_count": manifest_hash_mismatch_count,
            "executable_audit_readiness": (
                "requires separate local Executable audit"
            ),
        }

    def _network_batches(self, tasks: pd.DataFrame) -> list[dict[str, Any]]:
        if tasks.empty:
            return []
        network = tasks.loc[tasks["network_required"].fillna(False)].copy()
        batches: list[dict[str, Any]] = []
        for symbol, group in network.groupby("symbol", sort=True):
            intervals = sorted(
                (
                    pd.Timestamp(row["requested_start"]).date(),
                    pd.Timestamp(row["requested_end"]).date(),
                    str(row["reason"]),
                    tuple(
                        value
                        for value in str(
                            row.get("conflict_dates") or ""
                        ).split("|")
                        if value
                    ),
                )
                for row in group.to_dict(orient="records")
            )
            merged: list[dict[str, Any]] = []
            for start, end, reason, conflict_dates in intervals:
                if merged and start <= merged[-1]["end"] + timedelta(days=1):
                    merged[-1]["end"] = max(merged[-1]["end"], end)
                    merged[-1]["reasons"].add(reason)
                    merged[-1]["conflict_dates"].update(conflict_dates)
                else:
                    merged.append({
                        "start": start,
                        "end": end,
                        "reasons": {reason},
                        "conflict_dates": set(conflict_dates),
                    })
            for item in merged:
                reasons = sorted(
                    item["reasons"],
                    key=lambda value: REASON_PRIORITY[value],
                )
                batch = {
                    "symbol": symbol,
                    "requested_start": item["start"].isoformat(),
                    "requested_end": item["end"].isoformat(),
                    "reason": reasons[0],
                    "reasons": reasons,
                    "conflict_dates": sorted(item["conflict_dates"]),
                }
                if self.config.resume and self._batch_already_completed(batch):
                    continue
                batches.append(batch)
        return batches

    def _batch_already_completed(self, batch: dict[str, Any]) -> bool:
        manifest_path = self._canonical_path(batch["symbol"]).with_suffix(
            ".csv.manifest.json"
        )
        if not manifest_path.exists():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            manifest.get("source_request_hash")
            == self._request_hash(batch)
            and manifest.get("file_sha256")
            == (
                file_sha256(self._canonical_path(batch["symbol"]))
                if self._canonical_path(batch["symbol"]).exists()
                else None
            )
        )

    def _requested_symbols(
        self,
        oof: pd.DataFrame,
        coverage_summary: dict[str, Any],
        plan: dict[str, Any],
    ) -> list[str]:
        explicit = {
            str(value).strip().upper()
            for value in self.config.symbols
            if str(value).strip()
        }
        if explicit:
            symbols = sorted(explicit)
        elif not oof.empty and (
            self.config.symbols_from_oof or "symbol" in oof
        ):
            symbols = sorted(oof["symbol"].dropna().astype(str).str.upper().unique())
        else:
            symbols = sorted({
                str(record.get("symbol", "")).upper()
                for record in coverage_summary.get(
                    "per_symbol_date_coverage", []
                )
                if record.get("symbol")
            })
        expected_count = plan.get("symbol_count")
        if not symbols and expected_count:
            raise ValueError(
                "update plan has a symbol count but no symbol identities"
            )
        if self.config.max_symbols is not None:
            symbols = symbols[: self.config.max_symbols]
        return symbols

    @staticmethod
    def _oof_dates(oof: pd.DataFrame) -> list[str]:
        if oof.empty or "prediction_date" not in oof:
            return []
        return sorted(
            pd.to_datetime(oof["prediction_date"], errors="coerce")
            .dropna()
            .dt.date.astype(str)
            .unique()
        )

    def _range_tasks(
        self,
        symbol: str,
        dates: Iterable[str],
        reason: str,
        expected_dates: Sequence[str],
    ) -> list[dict[str, Any]]:
        values = sorted(set(str(value)[:10] for value in dates if value))
        if not values:
            return []
        positions = {value: index for index, value in enumerate(expected_dates)}
        groups: list[list[str]] = []
        for value in values:
            if (
                groups
                and value in positions
                and groups[-1][-1] in positions
                and positions[value] == positions[groups[-1][-1]] + 1
            ):
                groups[-1].append(value)
            else:
                groups.append([value])
        return [
            self._task(symbol, min(group), max(group), reason)
            for group in groups
        ]

    def _task(
        self,
        symbol: str,
        start: str,
        end: str,
        reason: str,
        *,
        network_required: bool | None = None,
        conflict_date_count: int = 0,
        conflict_dates: Sequence[str] = (),
    ) -> dict[str, Any]:
        destination = self._canonical_path(symbol)
        identity = "|".join(
            (symbol, str(start)[:10], str(end)[:10], reason)
        )
        return {
            "task_id": hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20],
            "symbol": symbol,
            "requested_start": str(start)[:10],
            "requested_end": str(end)[:10],
            "reason": reason,
            "network_required": (
                reason in NETWORK_REASONS
                if network_required is None
                else network_required
            ),
            "conflict_date_count": int(conflict_date_count),
            "conflict_dates": "|".join(
                sorted(set(str(value)[:10] for value in conflict_dates))
            ),
            "canonical_destination": str(destination),
        }

    def _canonical_path(self, symbol: str) -> Path:
        return self.canonical_dir / f"{symbol.replace('.', '_')}.csv"

    def _request_hash(self, record: dict[str, Any]) -> str:
        payload = {
            "symbol": record["symbol"],
            "requested_start": record["requested_start"],
            "requested_end": record["requested_end"],
            "provider": self.config.provider,
            "frequency": self.config.frequency,
            "adjustment": self.config.adjustment,
            "requested_fields": list(REQUESTED_FIELDS),
        }
        serialized = json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @staticmethod
    def _read_json(path: str | Path) -> dict[str, Any]:
        source = Path(path)
        if not source.exists():
            return {}
        return json.loads(source.read_text(encoding="utf-8"))

    @staticmethod
    def _read_csv(path: str | Path) -> pd.DataFrame:
        source = Path(path)
        if not source.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(source, low_memory=False)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    @staticmethod
    def _json_value(value: Any) -> Any:
        if value is None or pd.isna(value):
            return None
        return value.item() if hasattr(value, "item") else value
