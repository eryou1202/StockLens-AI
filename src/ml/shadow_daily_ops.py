"""Contract-first daily operations for the research-only ML Shadow.

This module is intentionally an orchestrator, not another market downloader,
dataset builder, model, or outcome engine.  It orders the existing components,
records their contracts, and stops before a successor phase when a predecessor
cannot establish a valid state.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.data.local_market_cache_refresh import (
    LocalMarketCacheRefreshService,
    LocalMarketRefreshConfig,
)
from src.data.market_cache_contract import (
    inspect_market_cache_file,
    normalize_market_symbol,
)
from src.ml.daily_dataset_refresh import (
    DailyDatasetRefreshConfig,
    DailyDatasetRefreshService,
    confirmed_non_trading_by_date_from_cache_frames,
    inspect_label_support,
    read_dataset,
    validate_daily_dataset,
)
from src.ml.shadow_manifest import atomic_write_json, file_sha256


HORIZONS = (1, 3, 5, 10)
DAILY_DATASET_PREFIX = "ml_research_dataset_liquid500_context_relative_daily_"
DEFAULT_PROTECTED_ARTIFACT_PATHS = (
    "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv",
    "data/ml/evaluation/unified_oof_predictions.csv",
    "data/ml/evaluation/unified_model_evaluation_summary.json",
    "data/ml/evaluation/unified_model_evaluation_metadata.json",
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_contract_manifest.json",
    "data/ml/exposure_research/opportunity_gate_v1/opportunity_gate_summary.json",
    "data/research_state/opportunity_gate_v1_closeout_manifest.json",
    "data/research_state/july_2026_research_archive_manifest.json",
)
JULY_ARCHIVE_CLOSEOUT_EXPECTED_SHA256 = (
    "81d94d18c9a3b99a826e732a4739f28842ef98b40f41012f8b7a03b8eb03d724"
)


class ShadowDailyOpsError(RuntimeError):
    """Raised for an invalid or ambiguous research-only Shadow state."""


@dataclass(frozen=True)
class ShadowDailyOpsConfig:
    mode: str = "plan"
    target_date: str | None = None
    cache_dir: str | Path = "data/ml/cache"
    daily_dataset_dir: str | Path = "data/ml/daily_refresh"
    shadow_dir: str | Path = "data/ml/shadow_mode"
    source_dataset: str | Path = (
        "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv"
    )
    data_quality_dir: str | Path = "data/data_quality"
    material_conflict_summary: str | Path = (
        "data/data_quality/local_market_conflict_repair_summary.json"
    )
    provider: str = "baostock"
    frequency: str = "1d"
    adjustment: str = "qfq"
    expected_symbol_count: int = 500
    protected_artifact_paths: tuple[str | Path, ...] | None = None

    def validate(self) -> None:
        if self.mode not in {"plan", "execute", "validate"}:
            raise ShadowDailyOpsError("mode must be plan, execute, or validate")
        if self.target_date is not None:
            try:
                pd.Timestamp(self.target_date)
            except (TypeError, ValueError) as exc:
                raise ShadowDailyOpsError("target_date must be YYYY-MM-DD") from exc


@dataclass
class ShadowDailyOpsDependencies:
    cache_refresh: Callable[[ShadowDailyOpsConfig, list[str], str], dict[str, Any]] | None = None
    dataset_refresh: Callable[[ShadowDailyOpsConfig, str], dict[str, Any]] | None = None
    signal_runner: Callable[[ShadowDailyOpsConfig, str, str, str, str | None], dict[str, Any]] | None = None
    outcome_runner: Callable[[ShadowDailyOpsConfig, str], dict[str, Any]] | None = None
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ShadowDailyOpsError(f"invalid JSON: {path}: {type(exc).__name__}") from exc
    if not isinstance(payload, dict):
        raise ShadowDailyOpsError(f"JSON object required: {path}")
    return payload


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False, dtype="string")


def _date_text(value: Any) -> str | None:
    parsed = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(parsed) else parsed.date().isoformat()


def _canonical_timestamp(date_text: str) -> str:
    return f"{date_text}T16:00:00+08:00"


def _blank(value: Any) -> bool:
    return value is None or pd.isna(value) or not str(value).strip()


def _manifested(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or not {"manifest_id", "shadow_batch_id"}.issubset(frame.columns):
        return pd.DataFrame(columns=frame.columns)
    result = frame.copy()
    mask = (
        result["manifest_id"].fillna("").astype(str).str.strip().ne("")
        & result["shadow_batch_id"].fillna("").astype(str).str.strip().ne("")
        & result["manifest_id"].astype(str).ne("legacy_unknown")
        & result["shadow_batch_id"].astype(str).ne("legacy_unknown")
    )
    return result.loc[mask].copy()


def _legacy_unmanaged(frame: pd.DataFrame) -> pd.DataFrame:
    """Return rows excluded by the manifested identity contract without mutating them."""
    managed = _manifested(frame)
    return frame.loc[~frame.index.isin(managed.index)].copy()


def _dedupe_dates(values: list[str | None]) -> list[str]:
    return sorted({value for value in values if value})


def shadow_frontend_status(
    latest_frame: pd.DataFrame,
    history_frame: pd.DataFrame,
    outcome_summary: dict[str, Any] | None,
    reconciliation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return display-safe Shadow status without treating pending as performance."""
    latest_date = _date_text(latest_frame["as_of_date"].max()) if "as_of_date" in latest_frame else None
    history_date = _date_text(history_frame["as_of_date"].max()) if "as_of_date" in history_frame else None
    summary = outcome_summary or {}
    completed_dates = {
        str(horizon): summary.get(f"latest_completed_{horizon}d_date")
        for horizon in HORIZONS
    }
    pending = {
        str(horizon): int(summary.get(f"pending_{horizon}d_count") or 0)
        for horizon in HORIZONS
    }
    warnings: list[str] = []
    if latest_date != history_date:
        warnings.append("latest_history_date_mismatch")
    if reconciliation and reconciliation.get("blockers"):
        warnings.append("history_manifest_unreconciled")
    return {
        "research_only": True,
        "latest_signal_date": latest_date,
        "history_max_date": history_date,
        "latest_managed_outcome_signal_date": summary.get(
            "latest_managed_outcome_signal_date"
        ),
        "legacy_outcome_row_count": int(summary.get("legacy_outcome_row_count") or 0),
        "dataset_label_frontier_by_horizon": summary.get(
            "dataset_label_actual_frontier_by_horizon", {}
        ),
        "latest_completed_date_by_horizon": completed_dates,
        "pending_count_by_horizon": pending,
        "warnings": warnings,
    }


class ShadowDailyOps:
    """Run or audit the ordered Cache -> Dataset -> Shadow -> Outcome workflow."""

    def __init__(
        self,
        config: ShadowDailyOpsConfig | None = None,
        *,
        dependencies: ShadowDailyOpsDependencies | None = None,
    ) -> None:
        self.config = config or ShadowDailyOpsConfig()
        self.config.validate()
        self.dependencies = dependencies or ShadowDailyOpsDependencies()

    @property
    def canonical_cache_dir(self) -> Path:
        base = Path(self.config.cache_dir)
        expected = (self.config.provider, self.config.frequency, self.config.adjustment)
        if tuple(part.lower() for part in base.parts[-3:]) == expected:
            return base
        return base / self.config.provider / self.config.frequency / self.config.adjustment

    @property
    def shadow_dir(self) -> Path:
        return Path(self.config.shadow_dir)

    def run(self) -> dict[str, Any]:
        target = self.config.target_date or self._derive_target_date()
        if self.config.mode == "plan":
            snapshot = self._snapshot(target)
            return self._write_plan(target, snapshot)
        if self.config.mode == "validate":
            snapshot = self._snapshot(target)
            return self._validation_result(target, snapshot)
        return self._execute(target)

    def _execute(self, target: str) -> dict[str, Any]:
        run_started = self.dependencies.clock().astimezone(timezone.utc)
        stages: list[dict[str, Any]] = []
        protected_before = self._protected_state()
        snapshot = self._snapshot(target)
        try:
            self._stage(stages, "preflight_contract_validation", "started")
            preflight_blockers = sorted(set(
                protected_before["hard_blockers"]
                + snapshot["dataset_state"]["hard_blockers"]
            ))
            if preflight_blockers:
                raise ShadowDailyOpsError(
                    "immutable workflow contract failed: " + ", ".join(preflight_blockers)
                )
            self._stage(stages, "preflight_contract_validation", "completed")
            self._stage(stages, "cache_validation", "started")
            cache = snapshot["cache_state"]
            if not cache["ready"]:
                recoverable = cache["target_missing_symbols"]
                nonrecoverable = cache["blocking_failures"]
                if nonrecoverable or not recoverable:
                    raise ShadowDailyOpsError(
                        "cache contract failed: " + ", ".join(nonrecoverable or ["target_not_covered"])
                    )
                self._stage(stages, "cache_refresh", "started")
                refresh = self._cache_refresh(recoverable, target)
                self._stage(stages, "cache_refresh", "completed", refresh)
                snapshot = self._snapshot(target)
                if not snapshot["cache_state"]["ready"]:
                    raise ShadowDailyOpsError("cache refresh completed but target cache contract still fails")
            self._stage(stages, "cache_validation", "completed", snapshot["cache_state"])

            self._stage(stages, "dataset_refresh", "started")
            if snapshot["dataset_state"]["ready"]:
                self._stage(stages, "dataset_refresh", "skipped", snapshot["dataset_state"])
            else:
                refreshed = self._dataset_refresh(target)
                snapshot = self._snapshot(target)
                if not snapshot["dataset_state"]["ready"]:
                    raise ShadowDailyOpsError("daily dataset refresh did not satisfy its target contract")
                self._stage(stages, "dataset_refresh", "completed", refreshed)

            self._stage(stages, "shadow_reconciliation", "started")
            reconciliation = snapshot["shadow_state"]
            if reconciliation["hard_blockers"]:
                raise ShadowDailyOpsError(
                    "shadow reconciliation blocked: "
                    + ", ".join(reconciliation["hard_blockers"])
                )
            self._stage(stages, "shadow_reconciliation", "completed", reconciliation)

            daily_path = snapshot["dataset_state"]["dataset_path"]
            for replay_date in reconciliation["historical_replay_dates"]:
                self._stage(stages, f"signal_historical_replay_{replay_date}", "started")
                result = self._signal_runner(
                    daily_path,
                    replay_date,
                    "historical_replay",
                    _canonical_timestamp(replay_date),
                )
                self._stage(stages, f"signal_historical_replay_{replay_date}", "completed", result)

            if reconciliation["target_live_generation_required"]:
                self._stage(stages, "signal_live_shadow", "started")
                result = self._signal_runner(daily_path, target, "live_shadow", None)
                self._stage(stages, "signal_live_shadow", "completed", result)
            else:
                self._stage(stages, "signal_live_shadow", "skipped")

            snapshot = self._snapshot(target)
            final_shadow = snapshot["shadow_state"]
            if final_shadow["hard_blockers"] or final_shadow["target_live_generation_required"]:
                raise ShadowDailyOpsError("signal validation did not produce one reconciled live target batch")
            self._stage(stages, "signal_validation", "completed", final_shadow)

            self._stage(stages, "outcome_update", "started")
            outcome_result = self._outcome_runner(daily_path)
            self._stage(stages, "outcome_update", "completed", outcome_result)
            snapshot = self._snapshot(target)
            protected_after = self._protected_state()
            protected_changed = self._protected_changes(protected_before, protected_after)
            self._stage(stages, "final_validation", "started")
            final = self._validation_result(
                target,
                snapshot,
                protected_artifact_changes=protected_changed,
            )
            if not final["workflow_ready"]:
                raise ShadowDailyOpsError("final consistency validation failed")
            self._stage(stages, "final_validation", "completed", final)
            status = "completed"
            blockers: list[str] = []
        except Exception as exc:
            stage = stages[-1]["name"] if stages else "initialization"
            stages[-1]["status"] = "failed" if stages else "failed"
            stages[-1]["error"] = f"{type(exc).__name__}: {exc}" if stages else None
            for later in ("signal_validation", "outcome_update", "final_validation"):
                if not any(item["name"] == later for item in stages):
                    self._stage(stages, later, "blocked", {"blocked_by": stage})
            snapshot = self._snapshot(target)
            status = "blocked"
            blockers = [f"{type(exc).__name__}: {exc}"]

        run_finished = self.dependencies.clock().astimezone(timezone.utc)
        protected_after = locals().get("protected_after") or self._protected_state()
        protected_changed = self._protected_changes(protected_before, protected_after)
        if protected_changed:
            status = "blocked"
            blockers = sorted(set(blockers + ["protected_artifact_changed_during_run"]))
            self._stage(stages, "protected_artifact_validation", "failed", {
                "changed_paths": protected_changed,
            })
        else:
            self._stage(stages, "protected_artifact_validation", "completed")
        summary = {
            "workflow": "ml_shadow_daily_ops_v1",
            "mode": "execute",
            "target_date": target,
            "status": status,
            "stages": stages,
            "blockers": blockers,
            "cache_state": snapshot["cache_state"],
            "dataset_state": snapshot["dataset_state"],
            "historical_feature_stability_checked": snapshot["dataset_state"].get(
                "historical_feature_stability_checked"
            ),
            "historical_feature_stability_ready": snapshot["dataset_state"].get(
                "historical_feature_stability_ready"
            ),
            "historical_feature_mismatch_rows": snapshot["dataset_state"].get(
                "historical_feature_mismatch_rows"
            ),
            "historical_feature_mismatch_columns": snapshot["dataset_state"].get(
                "historical_feature_mismatch_columns", []
            ),
            "shadow_state": snapshot["shadow_state"],
            "outcome_state": snapshot["outcome_state"],
            "protected_hashes_before": protected_before,
            "protected_hashes_after": protected_after,
            "protected_artifact_changes": protected_changed,
            "protected_state_warning": protected_after["warnings"],
            "started_at": run_started.isoformat(),
            "finished_at": run_finished.isoformat(),
            "research_only": True,
            "model_registry_write_performed": False,
            "production_write_performed": False,
            "recommendation_write_performed": False,
            "position_write_performed": False,
            "workflow_ready": status == "completed" and not blockers,
        }
        run_dir = self._run_dir(target, run_finished)
        atomic_write_json(run_dir / "daily_ops_run_summary.json", summary)
        summary["run_summary"] = str(run_dir / "daily_ops_run_summary.json")
        return summary

    def _snapshot(self, target: str) -> dict[str, Any]:
        frozen_universe = self._frozen_universe_state()
        cache = self._cache_state(target, frozen_universe)
        dataset = self._dataset_state(target, frozen_universe, cache)
        eligible_dates = [
            value for value in cache["common_trading_dates"]
            if dataset["seed_max_date"] and value > dataset["seed_max_date"] and value <= target
        ]
        shadow = self._shadow_state(target, eligible_dates)
        outcome = self._outcome_state(shadow, dataset)
        return {
            "target_date": target,
            "cache_state": cache,
            "dataset_state": dataset,
            "shadow_state": shadow,
            "outcome_state": outcome,
            "protected_state": self._protected_state(),
            "frozen_universe_state": frozen_universe,
        }

    def _protected_paths(self) -> tuple[Path, ...]:
        configured = self.config.protected_artifact_paths
        paths = DEFAULT_PROTECTED_ARTIFACT_PATHS if configured is None else configured
        return tuple(Path(value) for value in paths)

    def _protected_state(self) -> dict[str, Any]:
        files: list[dict[str, Any]] = []
        warnings: list[dict[str, str]] = []
        hard_blockers: list[str] = []
        for path in self._protected_paths():
            entry: dict[str, Any] = {"path": str(path), "exists": path.exists(), "sha256": None}
            if path.exists():
                entry["sha256"] = file_sha256(path)
            else:
                hard_blockers.append(f"protected_artifact_missing:{path}")
            files.append(entry)
            if (
                path.name == "july_2026_research_archive_manifest.json"
                and entry["sha256"]
                and entry["sha256"] != JULY_ARCHIVE_CLOSEOUT_EXPECTED_SHA256
            ):
                warnings.append({
                    "code": "protected_state_warning",
                    "path": str(path),
                    "historical_expected_sha256": JULY_ARCHIVE_CLOSEOUT_EXPECTED_SHA256,
                    "observed_sha256": entry["sha256"],
                })
        return {
            "files": files,
            "warnings": warnings,
            "hard_blockers": sorted(set(hard_blockers)),
        }

    @staticmethod
    def _protected_changes(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
        before_by_path = {str(item["path"]): item for item in before.get("files", [])}
        after_by_path = {str(item["path"]): item for item in after.get("files", [])}
        changed: list[str] = []
        for path in sorted(set(before_by_path).union(after_by_path)):
            if before_by_path.get(path) != after_by_path.get(path):
                changed.append(path)
        return changed

    def _derive_target_date(self) -> str:
        cache = self._cache_state(None, self._frozen_universe_state())
        if cache["blocking_failures"]:
            raise ShadowDailyOpsError(
                "cannot derive target date: " + ", ".join(cache["blocking_failures"])
            )
        dates = cache["common_trading_dates"]
        if not dates:
            raise ShadowDailyOpsError("cannot derive target date from validated canonical cache")
        return dates[-1]

    def _frozen_universe_state(self) -> dict[str, Any]:
        source = Path(self.config.source_dataset)
        hard_blockers: list[str] = []
        error: str | None = None
        symbols: set[str] = set()
        max_date: str | None = None
        if not source.exists():
            hard_blockers.append("frozen_source_dataset_missing")
            error = f"source dataset not found: {source}"
        else:
            try:
                frame = read_dataset(source)
                required_columns = {"symbol", "as_of_date"}
                missing = sorted(required_columns.difference(frame.columns))
                if missing:
                    raise ShadowDailyOpsError(
                        f"frozen source dataset missing columns: {missing}"
                    )
                raw_symbols = frame["symbol"].astype("string")
                if raw_symbols.isna().any() or raw_symbols.str.strip().eq("").any():
                    raise ShadowDailyOpsError("frozen source dataset contains empty symbol values")
                dates = pd.to_datetime(frame["as_of_date"], errors="coerce")
                if dates.isna().any():
                    raise ShadowDailyOpsError("frozen source dataset contains invalid as_of_date values")
                symbols = {str(value).strip().upper() for value in raw_symbols}
                if not symbols:
                    raise ShadowDailyOpsError("frozen source dataset contains no symbols")
                max_date = dates.max().date().isoformat()
            except Exception as exc:
                hard_blockers.append("frozen_source_dataset_invalid")
                error = f"{type(exc).__name__}: {exc}"
        if len(symbols) != self.config.expected_symbol_count:
            hard_blockers.append("fixed_universe_symbol_count_mismatch")
        return {
            "source_dataset": str(source),
            "frozen_universe_ready": not hard_blockers,
            "frozen_universe_symbol_count": len(symbols),
            "frozen_universe_error": error,
            "symbols": sorted(symbols),
            "max_date": max_date,
            "hard_blockers": sorted(set(hard_blockers)),
        }

    def _expected_symbols(self) -> set[str]:
        """Return only the frozen source universe; dated datasets are never authoritative."""
        return set(self._frozen_universe_state()["symbols"])

    def _cache_state(
        self,
        target: str | None,
        frozen_universe: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        frozen = frozen_universe or self._frozen_universe_state()
        expected_symbols = set(frozen["symbols"])
        records: list[dict[str, Any]] = []
        dates_by_symbol: dict[str, set[str]] = {}
        frames_by_symbol: dict[str, pd.DataFrame] = {}
        for path in sorted(self.canonical_cache_dir.glob("*.csv")):
            fallback = normalize_market_symbol(path.stem.replace("_", "."))
            record, frame = inspect_market_cache_file(
                path,
                fallback_symbol=fallback,
                expected_provider=self.config.provider,
                expected_frequency=self.config.frequency,
                expected_adjustment=self.config.adjustment,
                required_fields=("open", "close", "pre_close", "trade_status", "is_st"),
                require_manifest=True,
            )
            record["source_path"] = str(path)
            records.append(record)
            if frame is not None and record["reader_contract_valid"]:
                symbol = str(record["symbol"]).upper()
                dates_by_symbol[symbol] = {
                    value.date().isoformat() for value in frame["trade_date"]
                }
                frames_by_symbol[symbol] = frame
        actual_symbols = set(dates_by_symbol)
        required = expected_symbols
        common = sorted(set.intersection(*(dates_by_symbol[item] for item in required))) if required and required.issubset(actual_symbols) else []
        reader_invalid = [record["symbol"] for record in records if not record["reader_contract_valid"]]
        manifest_invalid = [record["symbol"] for record in records if record["manifest_status"] != "available"]
        missing_symbols = sorted(required.difference(actual_symbols))
        target_missing = (
            sorted(symbol for symbol in required if target not in dates_by_symbol.get(symbol, set()))
            if target else []
        )
        target_covered = sorted(required.difference(target_missing)) if target else []
        latest_date_by_symbol = {
            symbol: max(dates)
            for symbol, dates in dates_by_symbol.items()
            if dates
        }
        latest_date_distribution: dict[str, int] = {}
        for value in latest_date_by_symbol.values():
            latest_date_distribution[value] = latest_date_distribution.get(value, 0) + 1
        confirmed_non_trading_by_date = (
            confirmed_non_trading_by_date_from_cache_frames(
                frames_by_symbol,
                required,
            )
        )
        target_confirmed_non_trading = (
            confirmed_non_trading_by_date.get(target, []) if target else []
        )
        systemic_cache_stale = bool(
            target
            and required
            and not target_covered
            and required.issubset(latest_date_by_symbol)
            and len(latest_date_by_symbol) == len(required)
            and all(
                value < target
                for symbol, value in latest_date_by_symbol.items()
                if symbol in required
            )
        )
        failures: list[str] = list(frozen["hard_blockers"])
        if len(required) != self.config.expected_symbol_count:
            failures.append("fixed_universe_symbol_count_mismatch")
        if missing_symbols:
            failures.append("canonical_symbol_coverage_incomplete")
        if reader_invalid:
            failures.append("reader_contract_invalid")
        if manifest_invalid:
            failures.append("manifest_contract_invalid")
        duplicate_count = int(sum(int(record["duplicate_key_count"]) for record in records))
        material_conflict_count = self._material_conflict_count()
        if duplicate_count:
            failures.append("duplicate_market_keys")
        if material_conflict_count:
            failures.append("material_source_conflict_remaining")
        if target and target_missing:
            failures.append("target_date_not_covered")
        if systemic_cache_stale:
            failures.append("systemic_cache_stale")
        return {
            "canonical_cache_dir": str(self.canonical_cache_dir),
            "target_date": target,
            "frozen_universe_ready": frozen["frozen_universe_ready"],
            "frozen_universe_symbol_count": frozen["frozen_universe_symbol_count"],
            "frozen_universe_error": frozen["frozen_universe_error"],
            "expected_symbol_count": len(required),
            "canonical_symbol_count": len(actual_symbols),
            "missing_symbols": missing_symbols,
            "target_missing_symbols": target_missing,
            "target_symbol_count": len(required),
            "target_covered_symbol_count": len(target_covered),
            "target_missing_symbol_count": len(target_missing),
            "confirmed_non_trading_by_date": confirmed_non_trading_by_date,
            "target_confirmed_non_trading_count": len(target_confirmed_non_trading),
            "target_confirmed_non_trading_symbols": target_confirmed_non_trading,
            "confirmed_non_trading_missing_count": 0,
            "unknown_missing_count": len(target_missing),
            "unknown_missing_symbols": target_missing,
            "cache_latest_date_distribution": dict(
                sorted(latest_date_distribution.items())
            ),
            "systemic_cache_stale": systemic_cache_stale,
            "latest_common_date": common[-1] if common else None,
            "common_trading_dates": common,
            "duplicate_key_count": duplicate_count,
            "reader_contract_invalid_count": len(reader_invalid),
            "manifest_hash_mismatch_count": len(manifest_invalid),
            "material_conflict_remaining_count": material_conflict_count,
            # Missing canonical symbols are refreshable for an explicit target:
            # the existing cache refresh service can create those exact files.
            # They remain a hard error when deriving a target from cache alone.
            "blocking_failures": [
                value for value in failures
                if value not in {
                    "target_date_not_covered",
                    *( {"canonical_symbol_coverage_incomplete"} if target else set() ),
                }
            ],
            "recoverable_failures": [
                value for value in failures
                if value in {"target_date_not_covered", "canonical_symbol_coverage_incomplete"}
            ],
            "ready": not failures and (target is None or target in common),
            "file_records": records,
        }

    def _material_conflict_count(self) -> int:
        path = Path(self.config.material_conflict_summary)
        payload = _read_json(path)
        value = payload.get("still_conflicting_count", 0)
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _dataset_path(self, target: str) -> Path:
        stamp = pd.Timestamp(target).strftime("%Y%m%d")
        return Path(self.config.daily_dataset_dir) / f"{DAILY_DATASET_PREFIX}{stamp}.csv"

    def _dataset_state(
        self,
        target: str,
        frozen_universe: dict[str, Any] | None = None,
        cache_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        source = Path(self.config.source_dataset)
        frozen = frozen_universe or self._frozen_universe_state()
        seed_max = frozen["max_date"]
        expected_symbols = set(frozen["symbols"])
        path = self._dataset_path(target)
        cache = cache_state or self._cache_state(target, frozen)
        support = inspect_label_support(cache["common_trading_dates"], target)
        hard_blockers = list(frozen["hard_blockers"])
        # A target-complete cache may still be too shallow to derive the expected
        # label frontiers. It is not a stale-dataset condition and cannot be
        # repaired by rebuilding the dataset.
        if cache["ready"] and not support["label_support_ready"]:
            hard_blockers.append("label_cache_support_incomplete")
        status: dict[str, Any] = {
            "dataset_path": str(path),
            "exists": path.exists(),
            "ready": False,
            "structural_ready": False,
            "label_maturity_ready": False,
            "recent_dataset_calendar_ready": False,
            "historical_feature_stability_checked": False,
            "historical_feature_stability_ready": False,
            "historical_feature_mismatch_rows": 0,
            "historical_feature_mismatch_columns": [],
            "label_support_ready": support["label_support_ready"],
            "label_support_blockers": support["label_support_blockers"],
            "seed_path": str(source),
            "seed_max_date": seed_max,
            "source_error": frozen["frozen_universe_error"],
            "frozen_universe_ready": frozen["frozen_universe_ready"],
            "frozen_universe_symbol_count": frozen["frozen_universe_symbol_count"],
            "frozen_universe_error": frozen["frozen_universe_error"],
            "hard_blockers": sorted(set(hard_blockers)),
        }
        if path.exists() and frozen["frozen_universe_ready"]:
            try:
                # The frozen source is the only authoritative reference for
                # historical signal-time fields. A dated working Dataset must
                # never validate its own historical inputs.
                frozen_reference = read_dataset(source)
            except Exception as exc:
                status["error"] = f"{type(exc).__name__}: {exc}"
                status["frozen_universe_error"] = status["error"]
                status["hard_blockers"] = sorted(set(
                    status["hard_blockers"] + ["frozen_source_dataset_invalid"]
                ))
            else:
                try:
                    frame = read_dataset(path)
                    status.update(validate_daily_dataset(
                        frame,
                        target,
                        expected_symbols,
                        self.config.expected_symbol_count,
                        maturity_calendar=cache["common_trading_dates"],
                        immutable_feature_reference=frozen_reference,
                        confirmed_non_trading_by_date=cache[
                            "confirmed_non_trading_by_date"
                        ],
                    ))
                    status["structural_ready"] = bool(status["structural_valid"])
                    status["ready"] = bool(
                        status["structural_ready"]
                        and status["label_maturity_ready"]
                        and status["recent_dataset_calendar_ready"]
                        and status["label_support_ready"]
                        and status["historical_feature_stability_ready"]
                    )
                except Exception as exc:
                    status["error"] = f"{type(exc).__name__}: {exc}"
        return status

    def _shadow_state(self, target: str, eligible_dates: list[str]) -> dict[str, Any]:
        history = _read_csv(self.shadow_dir / "ml_shadow_history.csv")
        manifest_history = _read_csv(self.shadow_dir / "ml_shadow_manifest_history.csv")
        latest = _read_csv(self.shadow_dir / "ml_shadow_latest.csv")
        managed_history = _manifested(history)
        managed_manifests = _manifested(manifest_history)
        required_history = {"as_of_date", "symbol", "shadow_batch_id", "manifest_id"}
        required_manifest = {"prediction_date", "shadow_batch_id", "manifest_id", "generation_mode"}
        blockers: list[str] = []
        if not history.empty and not required_history.issubset(history.columns):
            blockers.append("shadow_history_schema_incomplete")
        if not manifest_history.empty and not required_manifest.issubset(manifest_history.columns):
            blockers.append("manifest_history_schema_incomplete")
        history_pairs = {
            (str(row.shadow_batch_id), str(row.manifest_id))
            for row in managed_history.reindex(columns=["shadow_batch_id", "manifest_id"]).itertuples(index=False)
        }
        manifest_pairs = {
            (str(row.shadow_batch_id), str(row.manifest_id))
            for row in managed_manifests.reindex(columns=["shadow_batch_id", "manifest_id"]).itertuples(index=False)
        }
        unresolved_history = sorted(history_pairs.difference(manifest_pairs))
        orphan_manifests = sorted(manifest_pairs.difference(history_pairs))
        if unresolved_history:
            blockers.append("history_manifest_link_missing")
        if orphan_manifests:
            blockers.append("manifest_history_without_shadow_rows")
        duplicate_signal_keys = int(
            managed_history.duplicated(["shadow_batch_id", "symbol"]).sum()
        ) if {"shadow_batch_id", "symbol"}.issubset(managed_history.columns) else 0
        if duplicate_signal_keys:
            blockers.append("duplicate_shadow_batch_symbol")
        manifest_by_pair = {
            (str(row.shadow_batch_id), str(row.manifest_id)): row._asdict()
            for row in managed_manifests.reindex(columns=[
                "shadow_batch_id", "manifest_id", "prediction_date", "generation_mode"
            ]).itertuples(index=False)
        }
        history_dates: dict[str, set[tuple[str, str]]] = {}
        for row in managed_history.reindex(columns=["as_of_date", "shadow_batch_id", "manifest_id"]).itertuples(index=False):
            date = _date_text(row.as_of_date)
            if date:
                history_dates.setdefault(date, set()).add((str(row.shadow_batch_id), str(row.manifest_id)))
        ambiguous_dates = sorted(date for date, pairs in history_dates.items() if len(pairs) > 1)
        relevant_ambiguities = sorted(set(eligible_dates + [target]).intersection(ambiguous_dates))
        if relevant_ambiguities:
            blockers.append("ambiguous_operational_batch")
        missing_historical = [
            value for value in eligible_dates if value < target and not history_dates.get(value)
        ]
        target_pairs = history_dates.get(target, set())
        target_live_pairs = [
            pair for pair in target_pairs
            if manifest_by_pair.get(pair, {}).get("generation_mode") == "live_shadow"
        ]
        if len(target_live_pairs) > 1:
            blockers.append("ambiguous_live_target_batch")
        target_live_needed = len(target_live_pairs) == 0 and not relevant_ambiguities
        latest_date = _date_text(latest["as_of_date"].max()) if "as_of_date" in latest.columns else None
        latest_pairs = {
            (str(row.shadow_batch_id), str(row.manifest_id))
            for row in _manifested(latest).reindex(columns=["shadow_batch_id", "manifest_id"]).itertuples(index=False)
        }
        if not latest.empty and not latest_pairs:
            blockers.append("latest_manifest_identity_missing")
        if latest_pairs and not latest_pairs.issubset(history_pairs):
            blockers.append("latest_batch_missing_from_history")
        latest_missing_with_history = bool(history_pairs and latest.empty)
        if latest_missing_with_history:
            blockers.append("latest_missing_with_history")
        if latest_date and latest_date > target:
            blockers.append("latest_date_after_target")
        manifest_dates = _dedupe_dates([
            _date_text(row.prediction_date)
            for row in managed_manifests.reindex(columns=["prediction_date"]).itertuples(index=False)
        ])
        return {
            "history_path": str(self.shadow_dir / "ml_shadow_history.csv"),
            "manifest_history_path": str(self.shadow_dir / "ml_shadow_manifest_history.csv"),
            "latest_path": str(self.shadow_dir / "ml_shadow_latest.csv"),
            "history_max_date": max(history_dates) if history_dates else None,
            "manifest_history_max_date": max(manifest_dates) if manifest_dates else None,
            "latest_signal_date": latest_date,
            "history_dates": sorted(history_dates),
            "manifest_dates": manifest_dates,
            "eligible_dates": eligible_dates,
            "historical_replay_dates": missing_historical,
            "target_live_generation_required": target_live_needed,
            "ambiguous_dates": relevant_ambiguities,
            "unresolved_history_pair_count": len(unresolved_history),
            "orphan_manifest_pair_count": len(orphan_manifests),
            "duplicate_shadow_batch_symbol_count": duplicate_signal_keys,
            "latest_missing_with_history": latest_missing_with_history,
            "blockers": sorted(set(blockers)),
            "hard_blockers": sorted(set(
                value for value in blockers
                if value != "latest_missing_with_history" or not target_live_needed
            )),
        }

    def _outcome_state(
        self,
        shadow: dict[str, Any] | None = None,
        dataset: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        path = self.shadow_dir / "ml_shadow_outcome_summary.json"
        summary = _read_json(path)
        history = _read_csv(self.shadow_dir / "ml_shadow_history.csv")
        outcomes = _read_csv(self.shadow_dir / "ml_shadow_outcomes.csv")
        identity_columns = ("as_of_date", "symbol", "shadow_batch_id", "manifest_id")
        managed_history = _manifested(history)
        managed_outcomes = _manifested(outcomes)
        legacy_history = _legacy_unmanaged(history)
        legacy_outcomes = _legacy_unmanaged(outcomes)
        blockers: list[str] = []
        history_identity_schema_valid = (
            managed_history.empty or set(identity_columns).issubset(managed_history.columns)
        )
        # Rows without a complete Manifest identity are legacy_unmanaged by
        # definition. They must not be promoted into strict reconciliation.
        outcome_identity_schema_valid = True
        if not history_identity_schema_valid:
            blockers.append("history_outcome_identity_schema_incomplete")
        if not outcome_identity_schema_valid:
            blockers.append("outcome_identity_schema_incomplete")

        def identities(frame: pd.DataFrame) -> set[tuple[str, str, str, str]]:
            if frame.empty or not set(identity_columns).issubset(frame.columns):
                return set()
            values: set[tuple[str, str, str, str]] = set()
            for row in frame.reindex(columns=list(identity_columns)).itertuples(index=False):
                date = _date_text(row.as_of_date)
                if date and not any(_blank(value) for value in row[1:]):
                    values.add((date, *(str(value).strip() for value in row[1:])))
            return values

        history_identities = identities(managed_history)
        outcome_identities = identities(managed_outcomes)
        history_duplicate_count = int(
            managed_history.duplicated(list(identity_columns)).sum()
        ) if history_identity_schema_valid else 0
        outcome_duplicate_count = int(
            managed_outcomes.duplicated(list(identity_columns)).sum()
        ) if outcome_identity_schema_valid else 0
        if history_duplicate_count:
            blockers.append("duplicate_history_outcome_identity")
        if outcome_duplicate_count:
            blockers.append("duplicate_outcome_identity")
        missing_outcomes = history_identities.difference(outcome_identities)
        orphan_outcomes = outcome_identities.difference(history_identities)
        if missing_outcomes:
            blockers.append("outcome_missing_history_signal")
        if orphan_outcomes:
            blockers.append("outcome_orphan_row")
        completed_dates: dict[str, str | None] = {}
        pending_counts: dict[str, int] = {}
        completed_counts: dict[str, int] = {}
        horizon_status: dict[str, dict[str, int]] = {}
        for horizon in HORIZONS:
            column = f"future_return_{horizon}d"
            completed = (
                managed_outcomes.loc[
                    pd.to_numeric(managed_outcomes[column], errors="coerce").notna()
                ]
                if column in managed_outcomes else pd.DataFrame()
            )
            completed_dates[str(horizon)] = (
                _date_text(completed["as_of_date"].max())
                if not completed.empty and "as_of_date" in completed else None
            )
            completed_counts[str(horizon)] = int(len(completed))
            pending_counts[str(horizon)] = int(max(0, len(managed_outcomes) - len(completed)))
            # Horizon maturity is determined by the horizon return itself. The
            # legacy outcome_status is 5D-oriented and cannot define 1D/3D/10D.
            horizon_status[str(horizon)] = {
                "completed_count": completed_counts[str(horizon)],
                "pending_count": pending_counts[str(horizon)],
            }
        latest_all_outcome_date = (
            _date_text(outcomes["as_of_date"].max())
            if "as_of_date" in outcomes else None
        )
        latest_managed_outcome_date = (
            _date_text(managed_outcomes["as_of_date"].max())
            if "as_of_date" in managed_outcomes else None
        )
        history_dates = _dedupe_dates([
            _date_text(value) for value in managed_history.get("as_of_date", [])
        ])
        history_max = shadow.get("history_max_date") if shadow else (
            history_dates[-1] if history_dates else None
        )
        if history_identities and latest_managed_outcome_date != history_max:
            blockers.append("latest_outcome_signal_date_not_at_history_max")

        frontier_status: dict[str, dict[str, Any]] = {}
        frontier_blockers: list[str] = []
        actual_frontiers = (dataset or {}).get("actual_frontier_by_horizon", {})
        for horizon in HORIZONS:
            key = str(horizon)
            frontier = actual_frontiers.get(key)
            eligible_history = managed_history.loc[
                pd.to_datetime(managed_history.get("as_of_date"), errors="coerce")
                .dt.normalize()
                .le(pd.Timestamp(frontier))
            ] if frontier and "as_of_date" in managed_history else managed_history.iloc[0:0]
            eligible_ids = identities(eligible_history)
            completed_ids = identities(
                managed_outcomes.loc[
                    pd.to_numeric(
                        managed_outcomes.get(f"future_return_{horizon}d"),
                        errors="coerce",
                    ).notna()
                ] if f"future_return_{horizon}d" in managed_outcomes else managed_outcomes.iloc[0:0]
            )
            missing_completed = eligible_ids.difference(completed_ids)
            frontier_status[key] = {
                "dataset_frontier": frontier,
                "eligible_managed_history_count": len(eligible_ids),
                "completed_managed_outcome_count": len(eligible_ids.intersection(completed_ids)),
                "missing_completed_outcome_count": len(missing_completed),
                "ready": not missing_completed,
            }
            if missing_completed:
                frontier_blockers.append(f"outcome_frontier_lags_dataset_{horizon}d")
        warnings: list[str] = []
        if not legacy_outcomes.empty:
            warnings.append("legacy_outcome_unmanaged")
        return {
            "summary_path": str(path),
            "outcomes_path": str(self.shadow_dir / "ml_shadow_outcomes.csv"),
            "outcome_row_count": int(len(outcomes)),
            "history_signal_row_count": int(len(history)),
            "managed_history_row_count": int(len(managed_history)),
            "managed_outcome_row_count": int(len(managed_outcomes)),
            "legacy_history_row_count": int(len(legacy_history)),
            "legacy_outcome_row_count": int(len(legacy_outcomes)),
            "legacy_history_date_count": len(_dedupe_dates([
                _date_text(value) for value in legacy_history.get("as_of_date", [])
            ])),
            "legacy_outcome_date_count": len(_dedupe_dates([
                _date_text(value) for value in legacy_outcomes.get("as_of_date", [])
            ])),
            "legacy_history_dates": _dedupe_dates([
                _date_text(value) for value in legacy_history.get("as_of_date", [])
            ]),
            "legacy_outcome_dates": _dedupe_dates([
                _date_text(value) for value in legacy_outcomes.get("as_of_date", [])
            ]),
            "history_identity_count": int(len(history_identities)),
            "outcome_identity_count": int(len(outcome_identities)),
            "missing_history_outcome_count": int(len(missing_outcomes)),
            "orphan_outcome_count": int(len(orphan_outcomes)),
            "history_identity_duplicate_count": history_duplicate_count,
            "outcome_identity_duplicate_count": outcome_duplicate_count,
            "latest_outcome_signal_date": latest_all_outcome_date,
            "latest_managed_outcome_signal_date": latest_managed_outcome_date,
            "latest_completed_date_by_horizon": completed_dates,
            "completed_count_by_horizon": completed_counts,
            "pending_count_by_horizon": pending_counts,
            "horizon_status": horizon_status,
            "frontier_status_by_horizon": frontier_status,
            "frontier_blockers": frontier_blockers,
            "reconciliation_blockers": sorted(set(blockers)),
            "reconciliation_warnings": warnings,
            "outcome_update_required": bool(
                history_identities and (
                    missing_outcomes
                    or orphan_outcomes
                    or any(pending_counts.values())
                )
            ),
            "possible_new_maturity_refresh": bool(
                history_identities and any(pending_counts.values())
            ),
            "summary": summary,
        }

    def _validation_result(
        self,
        target: str,
        snapshot: dict[str, Any],
        *,
        protected_artifact_changes: list[str] | None = None,
    ) -> dict[str, Any]:
        cache = snapshot["cache_state"]
        dataset = snapshot["dataset_state"]
        shadow = snapshot["shadow_state"]
        outcome = snapshot["outcome_state"]
        blockers: list[str] = []
        blockers.extend(snapshot["protected_state"]["hard_blockers"])
        blockers.extend(dataset["hard_blockers"])
        if not cache["ready"]:
            blockers.append("cache_not_ready")
        if not dataset["ready"]:
            blockers.append("daily_dataset_not_ready")
        if shadow["hard_blockers"]:
            blockers.extend(shadow["hard_blockers"])
        if shadow["target_live_generation_required"]:
            blockers.append("target_live_shadow_missing")
        if shadow["history_max_date"] != target:
            blockers.append("history_not_at_target")
        if shadow["latest_signal_date"] != target:
            blockers.append("latest_not_at_target")
        blockers.extend(outcome["reconciliation_blockers"])
        blockers.extend(outcome["frontier_blockers"])
        if protected_artifact_changes:
            blockers.append("protected_artifact_changed_during_run")
        return {
            "workflow": "ml_shadow_daily_ops_v1",
            "mode": "validate",
            "target_date": target,
            "cache_ready": cache["ready"],
            "dataset_ready": dataset["ready"],
            "shadow_ready": not blockers,
            "workflow_ready": not blockers,
            "blockers": sorted(set(blockers)),
            "outcome_maturity": outcome,
            "outcome_reconciliation": {
                "history_signal_row_count": outcome["history_signal_row_count"],
                "outcome_row_count": outcome["outcome_row_count"],
                "managed_history_row_count": outcome["managed_history_row_count"],
                "managed_outcome_row_count": outcome["managed_outcome_row_count"],
                "legacy_history_row_count": outcome["legacy_history_row_count"],
                "legacy_outcome_row_count": outcome["legacy_outcome_row_count"],
                "missing_history_outcome_count": outcome["missing_history_outcome_count"],
                "orphan_outcome_count": outcome["orphan_outcome_count"],
                "latest_outcome_signal_date": outcome["latest_outcome_signal_date"],
                "latest_managed_outcome_signal_date": outcome[
                    "latest_managed_outcome_signal_date"
                ],
                "warnings": outcome["reconciliation_warnings"],
            },
            "outcome_frontier_reconciliation": outcome["frontier_status_by_horizon"],
            "dataset_label_maturity": {
                "expected_frontier_by_horizon": dataset.get(
                    "expected_frontier_by_horizon", {}
                ),
                "actual_frontier_by_horizon": dataset.get(
                    "actual_frontier_by_horizon", {}
                ),
                "future_top30_5d_actual_frontier": dataset.get(
                    "future_top30_5d_actual_frontier"
                ),
                "label_support_ready": dataset.get("label_support_ready"),
            },
            "historical_feature_stability_checked": dataset.get(
                "historical_feature_stability_checked"
            ),
            "historical_feature_stability_ready": dataset.get(
                "historical_feature_stability_ready"
            ),
            "historical_feature_mismatch_rows": dataset.get(
                "historical_feature_mismatch_rows"
            ),
            "historical_feature_mismatch_columns": dataset.get(
                "historical_feature_mismatch_columns", []
            ),
            "research_only": True,
        }

    def _write_plan(self, target: str, snapshot: dict[str, Any]) -> dict[str, Any]:
        cache = snapshot["cache_state"]
        dataset = snapshot["dataset_state"]
        shadow = snapshot["shadow_state"]
        outcome = snapshot["outcome_state"]
        hard_blockers = list(cache["blocking_failures"])
        hard_blockers.extend(dataset["hard_blockers"])
        hard_blockers.extend(shadow["hard_blockers"])
        hard_blockers.extend(snapshot["protected_state"]["hard_blockers"])
        actions: list[str] = []
        if cache["target_missing_symbols"]:
            actions.append("refresh_target_cache")
        if not dataset["ready"]:
            if dataset.get("historical_feature_stability_checked") and not dataset.get(
                "historical_feature_stability_ready"
            ):
                actions.append("repair_daily_dataset_historical_features")
            elif dataset.get("structural_ready") and (
                not dataset.get("label_maturity_ready")
                or not dataset.get("recent_dataset_calendar_ready")
            ):
                actions.append("refresh_daily_dataset_labels")
            else:
                actions.append("build_daily_dataset")
        actions.extend(f"historical_replay:{date}" for date in shadow["historical_replay_dates"])
        if shadow["target_live_generation_required"]:
            actions.append("generate_target_live_shadow")
        if outcome["outcome_update_required"] or actions:
            actions.append("update_outcomes")
        plan = {
            "workflow": "ml_shadow_daily_ops_v1",
            "mode": "plan",
            "target_date": target,
            "cache_ready": snapshot["cache_state"]["ready"],
            "dataset_ready": snapshot["dataset_state"]["ready"],
            "shadow_ready": not shadow["hard_blockers"] and not shadow["target_live_generation_required"],
            "missing_shadow_dates": shadow["historical_replay_dates"],
            "historical_replay_dates": shadow["historical_replay_dates"],
            "target_live_generation_required": shadow["target_live_generation_required"],
            "outcome_update_required": outcome["outcome_update_required"],
            "hard_blockers": sorted(set(hard_blockers)),
            "planned_actions": actions,
            "workflow_ready": not hard_blockers,
            "blockers": sorted(set(hard_blockers)),
            "protected_state_warning": snapshot["protected_state"]["warnings"],
            "research_only": True,
        }
        output = Path(self.config.data_quality_dir) / f"shadow_daily_ops_{target}_plan"
        atomic_write_json(output / "shadow_daily_ops_plan.json", plan)
        atomic_write_json(output / "shadow_state_before.json", snapshot["shadow_state"])
        atomic_write_json(output / "dataset_state_before.json", snapshot["dataset_state"])
        atomic_write_json(output / "cache_state.json", snapshot["cache_state"])
        plan["output_dir"] = str(output)
        return plan

    def _cache_refresh(self, symbols: list[str], target: str) -> dict[str, Any]:
        runner = self.dependencies.cache_refresh or self._default_cache_refresh
        return runner(self.config, symbols, target)

    def _dataset_refresh(self, target: str) -> dict[str, Any]:
        runner = self.dependencies.dataset_refresh or self._default_dataset_refresh
        return runner(self.config, target)

    def _signal_runner(
        self,
        dataset_path: str,
        as_of_date: str,
        generation_mode: str,
        generated_at: str | None,
    ) -> dict[str, Any]:
        if generation_mode == "historical_replay" and not generated_at:
            raise ShadowDailyOpsError(
                "historical replay requires a pinned generated_at for batch idempotency"
            )
        runner = self.dependencies.signal_runner or self._default_signal_runner
        return runner(self.config, dataset_path, as_of_date, generation_mode, generated_at)

    def _outcome_runner(self, dataset_path: str) -> dict[str, Any]:
        runner = self.dependencies.outcome_runner or self._default_outcome_runner
        return runner(self.config, dataset_path)

    @staticmethod
    def _default_cache_refresh(
        config: ShadowDailyOpsConfig, symbols: list[str], target: str
    ) -> dict[str, Any]:
        service = LocalMarketCacheRefreshService(LocalMarketRefreshConfig(
            cache_dir=config.cache_dir,
            provider=config.provider,
            frequency=config.frequency,
            adjustment=config.adjustment,
            mode="execute",
            start=target,
            end=target,
            symbols=tuple(symbols),
            output_dir=Path(config.data_quality_dir) / f"shadow_daily_ops_{target}_cache_refresh",
        ))
        result = service.run()
        return result["summary"]

    @staticmethod
    def _default_dataset_refresh(
        config: ShadowDailyOpsConfig, target: str
    ) -> dict[str, Any]:
        ops = ShadowDailyOps(config)
        frozen = ops._frozen_universe_state()
        cache = ops._cache_state(target, frozen)
        return DailyDatasetRefreshService(DailyDatasetRefreshConfig(
            target_date=target,
            daily_dataset_dir=config.daily_dataset_dir,
            source_dataset=config.source_dataset,
            immutable_feature_reference=config.source_dataset,
            cache_dir=config.cache_dir,
            expected_symbol_count=config.expected_symbol_count,
            maturity_calendar=tuple(cache["common_trading_dates"]),
            confirmed_non_trading_by_date=cache[
                "confirmed_non_trading_by_date"
            ],
        )).run()

    @staticmethod
    def _run_command(command: list[str]) -> dict[str, Any]:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        payload = {
            "command": command,
            "returncode": result.returncode,
            "stdout": result.stdout[-4000:],
            "stderr": result.stderr[-4000:],
        }
        if result.returncode:
            raise ShadowDailyOpsError(
                f"command failed ({result.returncode}): {' '.join(command)}\n{result.stderr[-1000:]}"
            )
        return payload

    @classmethod
    def _default_signal_runner(
        cls,
        config: ShadowDailyOpsConfig,
        dataset_path: str,
        as_of_date: str,
        generation_mode: str,
        generated_at: str | None,
    ) -> dict[str, Any]:
        command = [
            sys.executable, "-m", "scripts.generate_ml_shadow_signals",
            "--dataset", dataset_path,
            "--as-of-date", as_of_date,
            "--target", "future_top30_5d",
            "--model", "logistic",
            "--output-dir", str(config.shadow_dir),
            "--generation-mode", generation_mode,
        ]
        if generated_at is not None:
            command.extend(["--generated-at", generated_at])
        return cls._run_command(command)

    @classmethod
    def _default_outcome_runner(
        cls, config: ShadowDailyOpsConfig, dataset_path: str
    ) -> dict[str, Any]:
        return cls._run_command([
            sys.executable, "-m", "scripts.update_ml_shadow_outcomes",
            "--history-file", str(Path(config.shadow_dir) / "ml_shadow_history.csv"),
            "--dataset", dataset_path,
            "--output-dir", str(config.shadow_dir),
            "--source-dataset", str(config.source_dataset),
            "--cache-dir", str(config.cache_dir),
            "--provider", config.provider,
            "--frequency", config.frequency,
            "--adjustment", config.adjustment,
        ])

    def _run_dir(self, target: str, timestamp: datetime) -> Path:
        stamp = timestamp.strftime("%Y%m%dT%H%M%SZ")
        return Path(self.config.data_quality_dir) / f"shadow_daily_ops_{target}_{stamp}"

    @staticmethod
    def _stage(
        stages: list[dict[str, Any]], name: str, status: str, detail: dict[str, Any] | None = None
    ) -> None:
        record: dict[str, Any] = {"name": name, "status": status}
        if detail is not None:
            record["detail"] = detail
        stages.append(record)
