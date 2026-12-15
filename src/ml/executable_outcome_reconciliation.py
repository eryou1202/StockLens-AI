from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.data.market_cache_contract import (
    MARKET_CACHE_READER_CONTRACT_VERSION,
)
from src.ml.executable_evaluation import (
    EXECUTABLE_EVALUATION_VERSION,
    ExecutableCostConfig,
    ExecutableEvaluationConfig,
    ExecutableEvaluator,
    LocalMarketDataRepository,
)
from src.ml.shadow_manifest import (
    atomic_write_csv,
    atomic_write_json,
    file_sha256,
)
from src.market.a_share_tradability import AShareTradabilityRuleService


RECONCILIATION_VERSION = "executable_outcome_contract_reconciliation_v1"
FROZEN_CONTRACT_VERSION = "executable_outcome_frozen_contract_v1"
SOURCE_CONTRACT_VERSION = "executable_market_source_contract_v1"
OUTCOME_KEY_COLUMNS = (
    "prediction_date",
    "symbol",
    "prediction_timing",
    "horizon",
)
DATE_FIELDS = ("entry_date", "exit_date")
NUMERIC_FIELDS = ("entry_price", "exit_price", "gross_return")
TEXT_FIELDS = ("outcome_status", "execution_reason")
BOOLEAN_FIELDS = ("validated_rule_executable",)
EQUIVALENT_TOLERANCE = 1e-10
SERIALIZATION_TOLERANCE = 1e-8

REQUIRED_REPLAY_METADATA_FIELDS = (
    "evaluation_version",
    "mode",
    "entry_price",
    "prediction_timing",
    "cost_config",
    "provider",
    "frequency",
    "adjustment",
    "authoritative_research_execution_tier",
    "tradability_rule_version",
    "limit_detection_mode",
    "market_data_hash",
    "primary_portfolio_policy",
    "reader_contract_version",
    "market_source_selection_contract",
)


class FrozenOutcomeContractError(RuntimeError):
    pass


@dataclass(frozen=True)
class EvaluatorReplayBundle:
    evaluator: ExecutableEvaluator
    provider: str
    frequency: str
    adjustment: str
    market_source_roots: tuple[str, ...]
    report: dict[str, Any]


def stable_payload_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_evaluator_from_metadata(
    metadata: dict[str, Any],
    *,
    allow_legacy_best_effort: bool = True,
) -> EvaluatorReplayBundle:
    """Rebuild an evaluator while keeping legacy inference non-authoritative."""
    missing = [
        name
        for name in REQUIRED_REPLAY_METADATA_FIELDS
        if metadata.get(name) in (None, "", {})
    ]
    entry_price = metadata.get("entry_price")
    legacy_inferences: dict[str, Any] = {}
    if entry_price in (None, "") and allow_legacy_best_effort:
        semantics = str(metadata.get("entry_semantics", "")).lower()
        if "open" in semantics:
            entry_price = "open"
            legacy_inferences["entry_price"] = "entry_semantics"

    provider = str(metadata.get("provider") or "baostock").lower()
    frequency = str(metadata.get("frequency") or "1d").lower()
    adjustment = str(metadata.get("adjustment") or "qfq").lower()
    for name, value in (
        ("provider", provider),
        ("frequency", frequency),
        ("adjustment", adjustment),
    ):
        if metadata.get(name) in (None, "") and allow_legacy_best_effort:
            legacy_inferences[name] = "legacy_project_default"

    cost_payload = metadata.get("cost_config")
    cost_missing: list[str] = []
    cost_values: dict[str, Any] = {}
    if isinstance(cost_payload, dict):
        for item in fields(ExecutableCostConfig):
            if item.name in cost_payload:
                cost_values[item.name] = cost_payload[item.name]
            else:
                cost_missing.append(item.name)
    else:
        cost_missing = [item.name for item in fields(ExecutableCostConfig)]
    if cost_missing and allow_legacy_best_effort:
        defaults = asdict(ExecutableCostConfig())
        for name in cost_missing:
            cost_values[name] = defaults[name]
            legacy_inferences[f"cost_config.{name}"] = "evaluator_default"
    cost = ExecutableCostConfig(**cost_values)
    config = ExecutableEvaluationConfig(
        mode=str(metadata.get("mode") or "audit"),
        entry_price=str(entry_price or "open"),
        cost=cost,
    )
    evaluator = ExecutableEvaluator(config)

    rule_service = AShareTradabilityRuleService()
    checks = {
        "evaluation_version_match": (
            metadata.get("evaluation_version") == EXECUTABLE_EVALUATION_VERSION
        ),
        "prediction_timing_match": (
            metadata.get("prediction_timing") == "after_close"
        ),
        "entry_price_match": entry_price == "open",
        "tradability_rule_version_match": (
            metadata.get("tradability_rule_version")
            == rule_service.schema_version
        ),
        "limit_detection_mode_match": (
            metadata.get("limit_detection_mode")
            == "validated_point_in_time_rule"
        ),
        "authoritative_tier_match": (
            metadata.get("authoritative_research_execution_tier")
            == "validated_rule"
        ),
        "portfolio_policy_match": (
            metadata.get("primary_portfolio_policy")
            == "no_replacement_cash"
        ),
        "reader_contract_version_match": (
            metadata.get("reader_contract_version")
            == MARKET_CACHE_READER_CONTRACT_VERSION
        ),
    }
    cost_config_match = bool(
        isinstance(cost_payload, dict)
        and not cost_missing
        and all(
            _values_equal(cost_payload.get(name), value)
            for name, value in asdict(cost).items()
        )
    )
    checks["cost_config_match"] = cost_config_match
    source_contract = metadata.get("market_source_selection_contract")
    source_roots = (
        tuple(str(value) for value in source_contract.get("source_roots", []))
        if isinstance(source_contract, dict)
        else ()
    )
    checks["market_source_selection_contract_match"] = bool(
        isinstance(source_contract, dict)
        and source_contract.get("version") == "local_market_coverage_v1"
        and source_roots
    )
    replayable = bool(not missing and not cost_missing and all(checks.values()))
    report = {
        "stored_contract_replayable": replayable,
        "missing_replay_contract_fields": sorted(set(missing)),
        "missing_cost_config_fields": sorted(cost_missing),
        "legacy_best_effort_inferences": legacy_inferences,
        "replay_checks": checks,
        "evaluator_config": {
            "mode": config.mode,
            "entry_price": config.entry_price,
            "prediction_timing": "after_close",
            "cost_config": asdict(cost),
            "provider": provider,
            "frequency": frequency,
            "adjustment": adjustment,
            "tradability_rule_version": rule_service.schema_version,
            "reader_contract_version": MARKET_CACHE_READER_CONTRACT_VERSION,
            "market_source_roots": list(source_roots),
        },
        "best_effort_only": not replayable,
    }
    return EvaluatorReplayBundle(
        evaluator=evaluator,
        provider=provider,
        frequency=frequency,
        adjustment=adjustment,
        market_source_roots=source_roots,
        report=report,
    )


def build_market_snapshot_contract(
    oof: pd.DataFrame,
    market_data_path: str | Path | Sequence[str | Path] | None,
    *,
    provider: str,
    frequency: str,
    adjustment: str,
    stored_market_data_hash: str | None,
    market_end_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    symbols = sorted(oof["symbol"].astype(str).str.upper().unique())
    prediction_dates = pd.to_datetime(
        oof["prediction_date"], errors="raise"
    ).dt.normalize()
    prediction_min = prediction_dates.min().date().isoformat()
    prediction_max = prediction_dates.max().date().isoformat()
    requested_market_end = (
        prediction_max
        if market_end_date is None
        else pd.Timestamp(market_end_date).date().isoformat()
    )
    if pd.Timestamp(requested_market_end) < pd.Timestamp(prediction_max):
        raise ValueError("market_end_date must not precede the OOF prediction maximum")
    repository = LocalMarketDataRepository(
        market_data_path,
        provider=provider,
        frequency=frequency,
        adjustment=adjustment,
    )
    coverage_index, coverage_summary = repository.build_coverage_index(
        symbols,
        start_date=prediction_min,
        end_date=requested_market_end,
        expected_trading_dates=[
            value.date().isoformat()
            for value in sorted(prediction_dates.unique())
        ],
    )
    coverage_end = pd.to_datetime(
        coverage_index.get("end_date", pd.Series(dtype="string")),
        errors="coerce",
    ).max()
    market_end = (
        requested_market_end
        if pd.isna(coverage_end)
        else pd.Timestamp(coverage_end).date().isoformat()
    )
    market = repository.load_combined(symbols, prediction_min, market_end)
    current_hash = ExecutableEvaluator._combined_source_hash(coverage_index)
    source_manifest = _selected_source_manifest(
        coverage_index,
        coverage_summary.get("per_symbol_selected_sources", {}),
    )
    selected_hash = stable_payload_hash(
        source_manifest.fillna("").to_dict(orient="records")
    )
    contract = {
        "source_contract_version": SOURCE_CONTRACT_VERSION,
        "reader_contract_version": MARKET_CACHE_READER_CONTRACT_VERSION,
        "provider": provider,
        "frequency": frequency,
        "adjustment": adjustment,
        "prediction_date_min": prediction_min,
        "prediction_date_max": prediction_max,
        "requested_market_end": requested_market_end,
        "market_load_end": market_end,
        "stored_market_data_hash": stored_market_data_hash,
        "current_market_data_hash": current_hash,
        "market_data_hash_match": bool(
            stored_market_data_hash
            and stored_market_data_hash == current_hash
        ),
        "coverage_index_row_count": int(len(coverage_index)),
        "selected_source_row_count": int(len(source_manifest)),
        "selected_source_manifest_content_hash": selected_hash,
        "loaded_market_row_count": int(len(market)),
        "loaded_market_symbol_count": int(
            market["symbol"].nunique() if not market.empty else 0
        ),
        "source_selection_contract": "combined_local_market_coverage",
        "source_roots": [str(value) for value in repository.discover()],
        "network_access_used": False,
    }
    return market, source_manifest, contract, coverage_summary


def compare_outcomes_detailed(
    stored: pd.DataFrame,
    recomputed: pd.DataFrame,
    *,
    context: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    context = context or {}
    required = {
        *OUTCOME_KEY_COLUMNS,
        *DATE_FIELDS,
        *NUMERIC_FIELDS,
        *TEXT_FIELDS,
        *BOOLEAN_FIELDS,
    }
    missing_stored_columns = sorted(required.difference(stored.columns))
    missing_recomputed_columns = sorted(required.difference(recomputed.columns))
    base = {
        "stored_outcome_row_count": int(len(stored)),
        "recomputed_outcome_row_count": int(len(recomputed)),
        "missing_stored_columns": missing_stored_columns,
        "missing_recomputed_columns": missing_recomputed_columns,
        "stored_duplicate_key_count": 0,
        "recomputed_duplicate_key_count": 0,
        "key_match": False,
        "missing_stored_key_count": 0,
        "missing_recomputed_key_count": 0,
        "status_mismatch_count": 0,
        "tradability_mismatch_count": 0,
        "entry_date_mismatch_count": 0,
        "exit_date_mismatch_count": 0,
        "entry_price_mismatch_count": 0,
        "exit_price_mismatch_count": 0,
        "price_mismatch_count": 0,
        "gross_return_mismatch_count": 0,
        "execution_reason_mismatch_count": 0,
        "serialization_only_row_count": 0,
        "material_numeric_mismatch_row_count": 0,
        "mismatch_row_count": 0,
        "outcome_contract_parity": "failed",
    }
    if missing_stored_columns or missing_recomputed_columns:
        return base, pd.DataFrame()

    left = _normalize_outcomes(stored)
    right = _normalize_outcomes(recomputed)
    base["stored_duplicate_key_count"] = int(
        left.duplicated(list(OUTCOME_KEY_COLUMNS)).sum()
    )
    base["recomputed_duplicate_key_count"] = int(
        right.duplicated(list(OUTCOME_KEY_COLUMNS)).sum()
    )
    if base["stored_duplicate_key_count"] or base["recomputed_duplicate_key_count"]:
        return base, pd.DataFrame()

    merged = left.merge(
        right,
        on=list(OUTCOME_KEY_COLUMNS),
        how="outer",
        suffixes=("_stored", "_recomputed"),
        indicator=True,
        validate="one_to_one",
    )
    base["missing_stored_key_count"] = int(merged["_merge"].eq("right_only").sum())
    base["missing_recomputed_key_count"] = int(merged["_merge"].eq("left_only").sum())
    base["key_match"] = bool(
        not base["missing_stored_key_count"]
        and not base["missing_recomputed_key_count"]
        and len(left) == len(right)
    )

    for field in TEXT_FIELDS:
        merged[f"{_flag_name(field)}"] = ~_missing_equal_text(
            merged[f"{field}_stored"], merged[f"{field}_recomputed"]
        )
    for field in DATE_FIELDS:
        merged[f"{field}_mismatch"] = ~_missing_equal_text(
            merged[f"{field}_stored"], merged[f"{field}_recomputed"]
        )
    merged["tradability_mismatch"] = ~_missing_equal_boolean(
        merged["validated_rule_executable_stored"],
        merged["validated_rule_executable_recomputed"],
    )

    numeric_classes: list[str] = []
    for field in NUMERIC_FIELDS:
        classification, absolute, relative = _numeric_difference(
            merged[f"{field}_stored"], merged[f"{field}_recomputed"]
        )
        merged[f"{field}_difference_class"] = classification
        merged[f"absolute_{field}_difference"] = absolute
        merged[f"relative_{field}_difference"] = relative
        merged[f"{field}_mismatch"] = classification.ne("equivalent")
        numeric_classes.append(f"{field}_difference_class")

    flag_columns = [
        "status_mismatch",
        "tradability_mismatch",
        "entry_date_mismatch",
        "exit_date_mismatch",
        "entry_price_mismatch",
        "exit_price_mismatch",
        "gross_return_mismatch",
        "execution_reason_mismatch",
    ]
    merged["missing_key_mismatch"] = merged["_merge"].ne("both")
    merged["any_mismatch"] = merged[flag_columns].any(axis=1) | merged[
        "missing_key_mismatch"
    ]
    merged["serialization_only"] = (
        merged[numeric_classes].eq("serialization_only").any(axis=1)
        & ~merged[numeric_classes].eq("material").any(axis=1)
        & ~merged[[
            "status_mismatch",
            "tradability_mismatch",
            "entry_date_mismatch",
            "exit_date_mismatch",
            "execution_reason_mismatch",
            "missing_key_mismatch",
        ]].any(axis=1)
    )
    merged["material_numeric_mismatch"] = merged[numeric_classes].eq(
        "material"
    ).any(axis=1)
    mismatch = merged.loc[merged["any_mismatch"]].copy()
    mismatch["root_cause"] = mismatch.apply(
        lambda row: _classify_root_cause(row, context), axis=1
    )

    base.update({
        "status_mismatch_count": int(merged["status_mismatch"].sum()),
        "tradability_mismatch_count": int(merged["tradability_mismatch"].sum()),
        "entry_date_mismatch_count": int(merged["entry_date_mismatch"].sum()),
        "exit_date_mismatch_count": int(merged["exit_date_mismatch"].sum()),
        "entry_price_mismatch_count": int(merged["entry_price_mismatch"].sum()),
        "exit_price_mismatch_count": int(merged["exit_price_mismatch"].sum()),
        "price_mismatch_count": int(
            (merged["entry_price_mismatch"] | merged["exit_price_mismatch"]).sum()
        ),
        "gross_return_mismatch_count": int(merged["gross_return_mismatch"].sum()),
        "execution_reason_mismatch_count": int(
            merged["execution_reason_mismatch"].sum()
        ),
        "serialization_only_row_count": int(merged["serialization_only"].sum()),
        "material_numeric_mismatch_row_count": int(
            merged["material_numeric_mismatch"].sum()
        ),
        "mismatch_row_count": int(len(mismatch)),
        "equivalent_absolute_or_relative_tolerance": EQUIVALENT_TOLERANCE,
        "serialization_only_tolerance": SERIALIZATION_TOLERANCE,
    })
    blocking = [
        key for key in base if key.endswith("_mismatch_count")
    ] + [
        "missing_stored_key_count",
        "missing_recomputed_key_count",
        "stored_duplicate_key_count",
        "recomputed_duplicate_key_count",
    ]
    if base["key_match"] and not any(int(base[key]) for key in blocking):
        base["outcome_contract_parity"] = "passed"

    output_columns = [
        *OUTCOME_KEY_COLUMNS,
        "outcome_status_stored",
        "outcome_status_recomputed",
        "validated_rule_executable_stored",
        "validated_rule_executable_recomputed",
        "entry_date_stored",
        "entry_date_recomputed",
        "exit_date_stored",
        "exit_date_recomputed",
        "entry_price_stored",
        "entry_price_recomputed",
        "exit_price_stored",
        "exit_price_recomputed",
        "gross_return_stored",
        "gross_return_recomputed",
        "execution_reason_stored",
        "execution_reason_recomputed",
        *flag_columns,
        "absolute_entry_price_difference",
        "relative_entry_price_difference",
        "absolute_exit_price_difference",
        "relative_exit_price_difference",
        "absolute_gross_return_difference",
        "relative_gross_return_difference",
        "entry_price_difference_class",
        "exit_price_difference_class",
        "gross_return_difference_class",
        "serialization_only",
        "material_numeric_mismatch",
        "root_cause",
        "_merge",
    ]
    return base, mismatch.reindex(columns=output_columns).reset_index(drop=True)


def aggregate_mismatches(
    mismatch: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    flags = [
        "status_mismatch",
        "tradability_mismatch",
        "entry_date_mismatch",
        "exit_date_mismatch",
        "entry_price_mismatch",
        "exit_price_mismatch",
        "gross_return_mismatch",
        "execution_reason_mismatch",
    ]

    def grouped(columns: list[str]) -> pd.DataFrame:
        if mismatch.empty:
            return pd.DataFrame(columns=[*columns, "mismatch_count", *flags])
        return (
            mismatch.groupby(columns, dropna=False, sort=True)
            .agg(mismatch_count=("symbol", "size"), **{
                flag: (flag, "sum") for flag in flags
            })
            .reset_index()
        )

    by_date = grouped(["prediction_date"])
    by_horizon = grouped(["horizon"])
    by_symbol = grouped(["symbol"])
    reason_pairs = []
    if not mismatch.empty:
        reason_pairs = (
            mismatch.groupby(
                ["execution_reason_stored", "execution_reason_recomputed"],
                dropna=False,
                sort=True,
            )
            .size()
            .rename("mismatch_count")
            .reset_index()
            .to_dict(orient="records")
        )
    root_counts = (
        {}
        if mismatch.empty
        else {
            str(key): int(value)
            for key, value in mismatch["root_cause"].value_counts().sort_index().items()
        }
    )
    reason_summary = {
        "mismatch_count_by_root_cause": root_counts,
        "mismatch_count_by_stored_recomputed_reason_pair": reason_pairs,
    }
    return by_date, by_horizon, by_symbol, reason_summary


def validate_frozen_contract_manifest(
    manifest_path: str | Path | None,
    *,
    outcomes_path: str | Path,
    metadata_path: str | Path,
    audit_path: str | Path,
    baseline_oof_path: str | Path,
    current_market_data_hash: str | None = None,
) -> dict[str, Any]:
    report = {
        "contract_manifest_present": False,
        "frozen_outcomes_contract_valid": False,
        "outcomes_hash_match": False,
        "metadata_hash_match": False,
        "audit_hash_match": False,
        "baseline_oof_hash_match": False,
        "market_data_hash_match": False,
        "tradability_rule_version_match": False,
        "cost_config_match": False,
        "contract_version_match": False,
        "market_source_manifest_hash_match": False,
        "evaluation_code_version_match": False,
        "reader_contract_version_match": False,
        "row_count_match": False,
        "duplicate_key_count_match": False,
        "validation_errors": [],
    }
    if manifest_path is None or not Path(manifest_path).exists():
        report["validation_errors"].append("missing_executable_contract_manifest")
        return report
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    report["contract_manifest_present"] = True
    checks = {
        "outcomes_hash_match": (
            manifest.get("outcomes_sha256") == file_sha256(outcomes_path)
        ),
        "metadata_hash_match": (
            manifest.get("metadata_sha256") == file_sha256(metadata_path)
        ),
        "audit_hash_match": (
            manifest.get("audit_sha256") == file_sha256(audit_path)
        ),
        "baseline_oof_hash_match": (
            manifest.get("baseline_oof_sha256") == file_sha256(baseline_oof_path)
        ),
        "market_data_hash_match": bool(
            current_market_data_hash
            and manifest.get("market_data_hash") == current_market_data_hash
        ),
    }
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    source_manifest_path = Path(manifest_path).with_name(
        "executable_market_source_manifest.csv"
    )
    outcomes = pd.read_csv(outcomes_path, low_memory=False)
    checks["contract_version_match"] = (
        manifest.get("contract_version") == FROZEN_CONTRACT_VERSION
    )
    checks["market_source_manifest_hash_match"] = bool(
        source_manifest_path.exists()
        and manifest.get("market_source_manifest_hash")
        == file_sha256(source_manifest_path)
    )
    checks["evaluation_code_version_match"] = (
        manifest.get("evaluation_code_version")
        == metadata.get("evaluation_version")
    )
    checks["reader_contract_version_match"] = (
        manifest.get("reader_contract_version")
        == metadata.get("reader_contract_version")
    )
    checks["row_count_match"] = int(manifest.get("row_count", -1)) == len(
        outcomes
    )
    duplicate_count = (
        int(outcomes.duplicated(list(OUTCOME_KEY_COLUMNS)).sum())
        if set(OUTCOME_KEY_COLUMNS).issubset(outcomes.columns)
        else -1
    )
    checks["duplicate_key_count_match"] = (
        int(manifest.get("duplicate_key_count", -2)) == duplicate_count == 0
    )
    checks["tradability_rule_version_match"] = (
        manifest.get("tradability_rule_version")
        == metadata.get("tradability_rule_version")
    )
    checks["cost_config_match"] = (
        manifest.get("cost_config_hash")
        == stable_payload_hash(metadata.get("cost_config"))
    )
    report.update(checks)
    report["manifest"] = manifest
    report["validation_errors"] = [
        name for name, passed in checks.items() if not passed
    ]
    report["frozen_outcomes_contract_valid"] = bool(all(checks.values()))
    return report


def build_frozen_contract_manifest(
    *,
    outcomes_path: str | Path,
    metadata_path: str | Path,
    audit_path: str | Path,
    baseline_oof_path: str | Path,
    market_source_manifest_path: str | Path,
    metadata: dict[str, Any],
    outcomes: pd.DataFrame,
    generated_at: str,
) -> dict[str, Any]:
    dates = pd.to_datetime(outcomes["prediction_date"], errors="coerce")
    return {
        "contract_version": FROZEN_CONTRACT_VERSION,
        "outcomes_sha256": file_sha256(outcomes_path),
        "metadata_sha256": file_sha256(metadata_path),
        "audit_sha256": file_sha256(audit_path),
        "baseline_oof_sha256": file_sha256(baseline_oof_path),
        "market_data_hash": metadata.get("market_data_hash"),
        "market_source_manifest_hash": file_sha256(market_source_manifest_path),
        "evaluation_code_version": metadata.get("evaluation_version"),
        "tradability_rule_version": metadata.get("tradability_rule_version"),
        "cost_config_hash": stable_payload_hash(metadata.get("cost_config")),
        "reader_contract_version": metadata.get("reader_contract_version"),
        "generated_at": generated_at,
        "prediction_date_min": (
            None if dates.isna().all() else dates.min().date().isoformat()
        ),
        "prediction_date_max": (
            None if dates.isna().all() else dates.max().date().isoformat()
        ),
        "row_count": int(len(outcomes)),
        "duplicate_key_count": int(
            outcomes.duplicated(list(OUTCOME_KEY_COLUMNS)).sum()
        ),
    }


def unique_contract_directory(root: str | Path, name: str) -> Path:
    root_path = Path(root)
    candidate = root_path / name
    suffix = 2
    while candidate.exists():
        candidate = root_path / f"{name}_{suffix:02d}"
        suffix += 1
    return candidate


class ExecutableOutcomeContractReconciler:
    OUTPUT_NAMES = {
        "market_sources": "outcome_parity_market_sources.csv",
        "market_contract": "outcome_parity_market_contract.json",
        "mismatches": "executable_outcome_parity_mismatches.csv",
        "by_date": "executable_outcome_parity_by_date.csv",
        "by_horizon": "executable_outcome_parity_by_horizon.csv",
        "by_symbol": "executable_outcome_parity_by_symbol.csv",
        "by_reason": "executable_outcome_parity_by_reason.json",
        "summary": "executable_outcome_reconciliation_summary.json",
        "migration": "old_vs_current_contract_migration_report.json",
    }

    def run(
        self,
        *,
        executable_outcomes_path: str | Path,
        executable_metadata_path: str | Path,
        executable_audit_path: str | Path,
        market_data_path: str | Path | Sequence[str | Path] | None,
        baseline_oof_path: str | Path,
        output_dir: str | Path,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        output = Path(output_dir)
        paths = {key: output / value for key, value in self.OUTPUT_NAMES.items()}
        if not overwrite and any(path.exists() for path in paths.values()):
            raise FileExistsError(f"reconciliation outputs already exist: {output}")
        protected = [
            Path(executable_outcomes_path),
            Path(executable_metadata_path),
            Path(executable_audit_path),
            Path(baseline_oof_path),
            Path(baseline_oof_path).with_name(
                "unified_model_evaluation_metadata.json"
            ),
            Path(baseline_oof_path).with_name(
                "unified_model_evaluation_summary.json"
            ),
        ]
        before = {
            str(path): file_sha256(path) for path in protected if path.exists()
        }
        metadata = json.loads(
            Path(executable_metadata_path).read_text(encoding="utf-8")
        )
        audit = json.loads(Path(executable_audit_path).read_text(encoding="utf-8"))
        oof = pd.read_csv(baseline_oof_path, low_memory=False)
        stored = pd.read_csv(executable_outcomes_path, low_memory=False)
        replay = build_evaluator_from_metadata(metadata)
        market, sources, market_contract, coverage = build_market_snapshot_contract(
            oof,
            (
                market_data_path
                if market_data_path is not None
                else replay.market_source_roots or None
            ),
            provider=replay.provider,
            frequency=replay.frequency,
            adjustment=replay.adjustment,
            stored_market_data_hash=metadata.get("market_data_hash"),
        )
        recomputed = replay.evaluator.evaluate_symbol_outcomes(oof, market)
        context = {
            "market_data_hash_match": market_contract["market_data_hash_match"],
            "tradability_rule_version_match": replay.report["replay_checks"][
                "tradability_rule_version_match"
            ],
            "evaluator_config_match": replay.report["stored_contract_replayable"],
            "source_selection_contract_match": None,
        }
        parity, mismatch = compare_outcomes_detailed(
            stored, recomputed, context=context
        )
        by_date, by_horizon, by_symbol, by_reason = aggregate_mismatches(mismatch)

        if not replay.report["stored_contract_replayable"]:
            replay_status = "blocked_by_incomplete_stored_contract"
        elif not market_contract["market_data_hash_match"]:
            replay_status = "blocked_by_market_snapshot_drift"
        elif parity["outcome_contract_parity"] == "passed":
            replay_status = "passed"
        else:
            replay_status = "failed_same_contract_replay"
        exact_parity = bool(replay_status == "passed")
        parity["outcome_contract_parity"] = "passed" if exact_parity else "failed"

        conflict_symbols, conflict_source = self._historical_conflict_symbols()
        focus = self._focus_summary(
            mismatch,
            by_date,
            by_horizon,
            historical_conflict_symbols=conflict_symbols,
            historical_conflict_source=conflict_source,
        )
        migration = {
            "migration_mode": "dry_run_plan_only",
            "legacy_outcomes_path": str(executable_outcomes_path),
            "legacy_outcomes_immutable": True,
            "legacy_outcomes_sha256": before.get(str(Path(executable_outcomes_path))),
            "stored_contract_replayable": replay.report[
                "stored_contract_replayable"
            ],
            "market_data_hash_match": market_contract["market_data_hash_match"],
            "recommended_action": (
                "retain_stored_outcomes"
                if exact_parity
                else "generate_new_frozen_contract_in_unique_directory"
            ),
            "suggested_output_root": "data/ml/executable_evaluation_runs",
            "suggested_contract_name": "contract_reconciled_current",
            "replacement_or_overwrite_performed": False,
            "required_new_contract_files": [
                "executable_symbol_outcomes.csv",
                "executable_evaluation_metadata.json",
                "executable_data_audit.json",
                "executable_market_source_manifest.csv",
                "executable_contract_manifest.json",
            ],
            "required_determinism_check": (
                "two independent recomputations must match on keys, status, "
                "dates, prices, and returns"
            ),
        }
        environment = self.environment_status()
        summary = {
            "reconciliation_version": RECONCILIATION_VERSION,
            "parity_replay_status": replay_status,
            "outcome_contract_parity": parity["outcome_contract_parity"],
            "stored_contract": replay.report,
            "market_contract": market_contract,
            "input_hashes": {
                "stored_outcomes_sha256": file_sha256(executable_outcomes_path),
                "stored_metadata_sha256": file_sha256(executable_metadata_path),
                "stored_audit_sha256": file_sha256(executable_audit_path),
                "baseline_oof_sha256": file_sha256(baseline_oof_path),
            },
            "parity": parity,
            "focus_analysis": focus,
            "environment": environment,
            "counterfactual_allowed": bool(exact_parity),
            "legacy_audit_only": not exact_parity,
            "network_access_used": False,
            "model_training_performed": False,
            "coverage_summary": coverage,
            "stored_audit_version": audit.get("audit_version"),
        }
        atomic_write_csv(paths["market_sources"], sources)
        market_contract["market_source_manifest_sha256"] = file_sha256(
            paths["market_sources"]
        )
        atomic_write_json(paths["market_contract"], market_contract)
        atomic_write_csv(paths["mismatches"], mismatch)
        atomic_write_csv(paths["by_date"], by_date)
        atomic_write_csv(paths["by_horizon"], by_horizon)
        atomic_write_csv(paths["by_symbol"], by_symbol)
        atomic_write_json(paths["by_reason"], by_reason)
        atomic_write_json(paths["migration"], migration)
        atomic_write_json(paths["summary"], summary)
        after = {
            str(path): file_sha256(path) for path in protected if path.exists()
        }
        if before != after:
            raise RuntimeError("protected Baseline or Executable artifact changed")
        summary["protected_hashes_before"] = before
        summary["protected_hashes_after"] = after
        summary["protected_files_unchanged"] = True
        atomic_write_json(paths["summary"], summary)
        return {
            "summary": summary,
            "market_contract": market_contract,
            "mismatches": mismatch,
            "by_date": by_date,
            "by_horizon": by_horizon,
            "by_symbol": by_symbol,
            "by_reason": by_reason,
            "migration": migration,
            "recomputed_outcomes": recomputed,
        }

    @staticmethod
    def environment_status() -> dict[str, Any]:
        try:
            sklearn_available = importlib.util.find_spec("sklearn") is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            sklearn_available = False
        return {
            "required_python_packages": [
                "numpy",
                "pandas",
                "scikit-learn",
            ],
            "detected_python_executable": sys.executable,
            "sklearn_available": sklearn_available,
            "environment_ready_for_counterfactual": sklearn_available,
        }

    @staticmethod
    def _focus_summary(
        mismatch: pd.DataFrame,
        by_date: pd.DataFrame,
        by_horizon: pd.DataFrame,
        *,
        historical_conflict_symbols: set[str] | None = None,
        historical_conflict_source: str | None = None,
    ) -> dict[str, Any]:
        conflict_symbols = historical_conflict_symbols or set()
        if mismatch.empty:
            return {
                "latest_13_prediction_dates": [],
                "latest_13_mismatch_count": 0,
                "rule_transition_window_mismatch_count": 0,
                "calendar_mismatch_count": 0,
                "material_conflict_symbol_count": len(conflict_symbols),
                "material_conflict_symbol_overlap_count": 0,
            }
        dates = sorted(pd.to_datetime(mismatch["prediction_date"], errors="coerce").dropna().unique())
        latest = dates[-13:]
        date_values = pd.to_datetime(mismatch["prediction_date"], errors="coerce")
        transition = date_values.between("2026-07-01", "2026-07-10")
        calendar = mismatch["entry_date_mismatch"] | mismatch["exit_date_mismatch"]
        conflict_mask = mismatch["symbol"].astype(str).isin(conflict_symbols)
        mismatch_symbol_count = int(mismatch["symbol"].nunique())
        baseline_symbol_share = (
            None
            if not mismatch_symbol_count
            else len(conflict_symbols) / mismatch_symbol_count
        )
        mismatch_share = float(conflict_mask.mean())
        return {
            "latest_13_prediction_dates": [pd.Timestamp(value).date().isoformat() for value in latest],
            "latest_13_mismatch_count": int(date_values.isin(latest).sum()),
            "latest_13_mismatch_share": float(date_values.isin(latest).mean()),
            "rule_transition_window_mismatch_count": int(transition.sum()),
            "calendar_mismatch_count": int(calendar.sum()),
            "mismatch_prediction_date_count": int(date_values.nunique()),
            "mismatch_symbol_count": mismatch_symbol_count,
            "mismatch_horizon_distribution": (
                by_horizon[["horizon", "mismatch_count"]].to_dict(orient="records")
            ),
            "top_mismatch_dates": (
                by_date.sort_values("mismatch_count", ascending=False)
                .head(20)[["prediction_date", "mismatch_count"]]
                .to_dict(orient="records")
            ),
            "material_conflict_symbol_source": historical_conflict_source,
            "material_conflict_symbol_count": len(conflict_symbols),
            "material_conflict_symbol_overlap_count": int(
                mismatch.loc[conflict_mask, "symbol"].nunique()
            ),
            "material_conflict_symbol_mismatch_row_count": int(
                conflict_mask.sum()
            ),
            "material_conflict_symbol_mismatch_share": mismatch_share,
            "material_conflict_symbol_baseline_share": baseline_symbol_share,
            "material_conflict_concentration_multiple": (
                None
                if not baseline_symbol_share
                else mismatch_share / baseline_symbol_share
            ),
            "mismatches_concentrated_in_material_conflict_symbols": bool(
                baseline_symbol_share
                and mismatch_share >= baseline_symbol_share * 2.0
            ),
        }

    @staticmethod
    def _historical_conflict_symbols() -> tuple[set[str], str | None]:
        path = Path(
            "data/data_quality/local_market_refresh_task_matrix.csv"
        )
        if not path.exists():
            return set(), None
        try:
            frame = pd.read_csv(path, low_memory=False)
        except (OSError, pd.errors.ParserError):
            return set(), str(path)
        if not {"symbol", "reason"}.issubset(frame.columns):
            return set(), str(path)
        symbols = set(
            frame.loc[
                frame["reason"].astype(str).eq("material_source_conflict"),
                "symbol",
            ].dropna().astype(str).str.upper()
        )
        return symbols, str(path)


def _selected_source_manifest(
    coverage: pd.DataFrame,
    selected: dict[str, list[str]],
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    if coverage.empty:
        return pd.DataFrame(columns=[
            "symbol",
            "selected_source_order",
            "source_path",
            "source_file_sha256",
            "manifest_sha256",
            "provider",
            "frequency",
            "adjustment",
            "min_date",
            "max_date",
            "row_count",
            "reader_contract_version",
        ])
    lookup = {
        (str(row.symbol), str(row.source_path)): row
        for row in coverage.itertuples(index=False)
    }
    for symbol in sorted(selected):
        for order, source_text in enumerate(selected[symbol], 1):
            source = Path(source_text)
            row = lookup.get((str(symbol), str(source_text)))
            manifest = source.with_suffix(source.suffix + ".manifest.json")
            records.append({
                "symbol": symbol,
                "selected_source_order": order,
                "source_path": str(source),
                "source_file_sha256": file_sha256(source) if source.exists() else None,
                "manifest_sha256": file_sha256(manifest) if manifest.exists() else None,
                "provider": getattr(row, "provider", None),
                "frequency": getattr(row, "frequency", None),
                "adjustment": getattr(row, "adjustment", None),
                "min_date": getattr(row, "start_date", None),
                "max_date": getattr(row, "end_date", None),
                "row_count": getattr(row, "row_count", None),
                "reader_contract_version": getattr(
                    row,
                    "reader_contract_version",
                    MARKET_CACHE_READER_CONTRACT_VERSION,
                ),
            })
    return pd.DataFrame(records)


def _normalize_outcomes(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.loc[:, [
        *OUTCOME_KEY_COLUMNS,
        *DATE_FIELDS,
        *NUMERIC_FIELDS,
        *TEXT_FIELDS,
        *BOOLEAN_FIELDS,
    ]].copy()
    result["prediction_date"] = _normalized_date_text(result["prediction_date"])
    result["symbol"] = result["symbol"].astype("string").str.upper()
    result["prediction_timing"] = result["prediction_timing"].astype("string")
    result["horizon"] = pd.to_numeric(result["horizon"], errors="raise").astype(int)
    for field in DATE_FIELDS:
        result[field] = _normalized_date_text(result[field])
    for field in NUMERIC_FIELDS:
        result[field] = pd.to_numeric(result[field], errors="coerce")
    for field in TEXT_FIELDS:
        result[field] = result[field].astype("string").str.strip()
    for field in BOOLEAN_FIELDS:
        result[field] = _boolean_series(result[field])
    return result.sort_values(list(OUTCOME_KEY_COLUMNS), kind="stable").reset_index(drop=True)


def _normalized_date_text(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values.replace("", pd.NA), errors="coerce").dt.normalize()
    return parsed.dt.strftime("%Y-%m-%d").astype("string")


def _boolean_series(values: pd.Series) -> pd.Series:
    mapping = {
        "true": True,
        "1": True,
        "1.0": True,
        "yes": True,
        "false": False,
        "0": False,
        "0.0": False,
        "no": False,
    }
    text = values.astype("string").str.strip().str.lower()
    return text.map(mapping).astype("boolean")


def _missing_equal_text(left: pd.Series, right: pd.Series) -> pd.Series:
    both_missing = left.isna() & right.isna()
    return both_missing | left.fillna("").eq(right.fillna(""))


def _missing_equal_boolean(left: pd.Series, right: pd.Series) -> pd.Series:
    both_missing = left.isna() & right.isna()
    return both_missing | left.fillna(False).eq(right.fillna(False))


def _numeric_difference(
    left: pd.Series,
    right: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    left_num = pd.to_numeric(left, errors="coerce")
    right_num = pd.to_numeric(right, errors="coerce")
    absolute = (left_num - right_num).abs()
    denominator = pd.concat(
        [left_num.abs(), right_num.abs()], axis=1
    ).max(axis=1).clip(lower=np.finfo(float).eps)
    relative = absolute / denominator
    both_missing = left_num.isna() & right_num.isna()
    both_present = left_num.notna() & right_num.notna()
    equivalent = both_missing | (
        both_present
        & (
            absolute.le(EQUIVALENT_TOLERANCE)
            | relative.le(EQUIVALENT_TOLERANCE)
        )
    )
    serialization = (
        both_present
        & ~equivalent
        & (
            absolute.le(SERIALIZATION_TOLERANCE)
            | relative.le(SERIALIZATION_TOLERANCE)
        )
    )
    classification = pd.Series("material", index=left.index, dtype="string")
    classification.loc[equivalent] = "equivalent"
    classification.loc[serialization] = "serialization_only"
    return classification, absolute, relative


def _flag_name(field: str) -> str:
    if field == "outcome_status":
        return "status_mismatch"
    if field == "execution_reason":
        return "execution_reason_mismatch"
    return f"{field}_mismatch"


def _classify_root_cause(row: pd.Series, context: dict[str, Any]) -> str:
    if bool(row.get("serialization_only")):
        return "serialization_only"
    if bool(row.get("entry_date_mismatch")) or bool(row.get("exit_date_mismatch")):
        return "calendar_contract_drift"
    if not context.get("tradability_rule_version_match", True) and (
        bool(row.get("tradability_mismatch"))
        or bool(row.get("execution_reason_mismatch"))
    ):
        return "tradability_rule_drift"
    if context.get("source_selection_contract_match") is False:
        return "source_selection_drift"
    if context.get("market_data_hash_match") is False:
        return "market_snapshot_drift"
    if context.get("evaluator_config_match") is False:
        return "evaluator_config_drift"
    stored_status = str(row.get("outcome_status_stored") or "")
    recomputed_status = str(row.get("outcome_status_recomputed") or "")
    if stored_status in {"pending", "missing_market_data"} and recomputed_status == "completed":
        return "stored_output_stale"
    return "unknown"


def _values_equal(left: Any, right: Any) -> bool:
    if left is None and right is None:
        return True
    if isinstance(left, (float, int)) and isinstance(right, (float, int)):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-15)
    return left == right
