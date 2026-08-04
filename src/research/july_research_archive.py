from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterator

from src.ml.shadow_manifest import atomic_write_json, file_sha256


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_NAME = "july_2026_research_phase_closeout_v1"
ARCHIVE_AS_OF_DATE = "2026-07-31"
ARCHIVE_MANIFEST = Path("data/research_state/july_2026_research_archive_manifest.json")
NEXT_OPERATIONAL_TRIGGER = (
    "等待2026-07-31之后至少5个新交易日，并形成至少一个新成熟5D cohort后，"
    "再统一刷新Dataset、Baseline OOF和Executable Outcomes。"
)

DATASET = Path("data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv")
BASELINE_OOF = Path("data/ml/evaluation/unified_oof_predictions.csv")
BASELINE_SUMMARY = Path("data/ml/evaluation/unified_model_evaluation_summary.json")
BASELINE_METADATA = Path("data/ml/evaluation/unified_model_evaluation_metadata.json")
EXECUTABLE_DIR = Path("data/ml/executable_evaluation_runs/month_end_20260731_contract_a")
TRAINING_MEMORY_DIR = Path("data/ml/challengers/training_memory_v1")
NONLINEAR_DIR = Path("data/ml/challengers/nonlinear_same_target_v1")
NONLINEAR_FAILURE_DIR = Path("data/ml/diagnostics/nonlinear_candidate_failure_v1")
BASELINE_FAILURE_DIR = Path("data/ml/diagnostics/baseline_failure_opportunity_v1")
REGIME_INTERACTION_DIR = Path("data/ml/challengers/regime_interaction")
BASELINE_FAILURE_PREFLIGHT = Path(
    "data/research_state/baseline_failure_opportunity_preflight.json"
)
CURRENT_STATE = Path("docs/current_research_state.md")

STATE_FACTS = {
    "july_phase_completed": "Gate v1 research line is closed",
    "baseline_unchanged": "Baseline remains unchanged.",
    "all_challengers_rejected": "All current challengers",
    "no_model_or_production_change_approved": (
        "No Shadow, Production, recommendation, position, acceptance, threshold,"
    ),
    "future_independent_data_trigger": (
        "future independent data"
    ),
}
MUTABLE_REFERENCE_PATHS = {CURRENT_STATE.as_posix()}
LIVE_STATE_MARKERS = (
    "Opportunity Gate v1 remains rejected",
    "13/15 Acceptance passed",
    "Failure Diagnostics completed with status `completed_read_only`",
    "primary conclusion `july_specific_protection_not_generalizable`",
    "No Shadow, Production, recommendation, position, acceptance, threshold,",
    "Gate v1 research line is closed",
    "future independent data",
)


def build_july_2026_research_archive_manifest(
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Build a deterministic archive manifest from existing frozen artifacts only."""

    root = Path(project_root).resolve()
    warnings: list[str] = []

    dataset_metadata = _read_json(root, BASELINE_METADATA, warnings, "Baseline metadata")
    baseline_summary = _read_json(root, BASELINE_SUMMARY, warnings, "Baseline summary")
    executable_metadata = _read_json(
        root,
        EXECUTABLE_DIR / "executable_evaluation_metadata.json",
        warnings,
        "Frozen Executable metadata",
    )
    executable_manifest = _read_json(
        root,
        EXECUTABLE_DIR / "executable_contract_manifest.json",
        warnings,
        "Frozen Executable contract manifest",
    )
    training_summary = _read_json(
        root,
        TRAINING_MEMORY_DIR / "training_memory_summary.json",
        warnings,
        "Training Memory summary",
    )
    nonlinear_summary = _read_json(
        root,
        NONLINEAR_DIR / "nonlinear_same_target_summary.json",
        warnings,
        "Nonlinear Same-Target summary",
    )
    nonlinear_failure_summary = _read_json(
        root,
        NONLINEAR_FAILURE_DIR / "diagnostic_summary.json",
        warnings,
        "Nonlinear failure diagnostic summary",
    )
    baseline_failure_summary = _read_json(
        root,
        BASELINE_FAILURE_DIR / "diagnostic_summary.json",
        warnings,
        "Baseline Failure/Opportunity summary",
    )
    baseline_failure_metadata = _read_json(
        root,
        BASELINE_FAILURE_DIR / "diagnostic_metadata.json",
        warnings,
        "Baseline Failure/Opportunity metadata",
    )
    regime_archive = _read_json(
        root,
        REGIME_INTERACTION_DIR / "ARCHIVED.json",
        warnings,
        "Regime-Interaction archive record",
    )
    parity = _read_json(
        root,
        TRAINING_MEMORY_DIR / "executable_outcome_parity.json",
        warnings,
        "Executable outcome parity",
    )
    preflight = _read_json(
        root,
        BASELINE_FAILURE_PREFLIGHT,
        warnings,
        "Baseline Failure/Opportunity Preflight",
    )

    dataset_profile = _csv_profile(root / DATASET, "as_of_date", warnings, "Dataset")
    oof_profile = _csv_profile(
        root / BASELINE_OOF,
        "prediction_date",
        warnings,
        "Baseline OOF",
    )
    july_diagnostic_counts = _july_diagnostic_counts(
        root / BASELINE_FAILURE_DIR / "daily_failure_classification.csv",
        warnings,
    )
    state_fact_checks = _state_fact_checks(root / CURRENT_STATE, warnings)
    keyed_alignment = _nested_get(
        preflight,
        "workflow_contract",
        "details",
        "outcome_contract",
    )
    if not isinstance(keyed_alignment, dict):
        warnings.append("missing keyed-alignment source in Baseline Failure/Opportunity Preflight")
        keyed_alignment = {}
    else:
        warnings.extend(str(value) for value in keyed_alignment.get("warnings", []))

    rolling_status = _nested_get(
        training_summary,
        "variant_acceptance",
        "rolling_126_equal_weight",
        "status",
    )
    exp63_status = _nested_get(
        training_summary,
        "variant_acceptance",
        "expanding_exponential_half_life_63",
        "status",
    )
    hgb_status = _mapping_value(nonlinear_summary, "candidate_status", warnings, "HGB candidate status")
    regime_status = _mapping_value(regime_archive, "status", warnings, "Regime-Interaction status")
    all_challengers_rejected = _all_equal(
        [regime_status, rolling_status, exp63_status, hgb_status],
        "rejected",
    )

    protected_baseline_flags = [
        _nested_get(training_summary, "protected_files_unchanged"),
        _nested_get(nonlinear_summary, "protected_files_unchanged"),
        _nested_get(baseline_failure_metadata, "protected_inputs_unchanged"),
    ]
    baseline_unchanged = _all_true(protected_baseline_flags)
    production_change_allowed = _mapping_value(
        baseline_failure_summary,
        "production_change_allowed",
        warnings,
        "Baseline Failure/Opportunity production-change boundary",
    )
    july_boundary = _nested_get(
        baseline_failure_summary,
        "independent_validation_boundary",
        "diagnostic_july_is_design_diagnostic_period",
    )
    future_validation = _nested_get(
        baseline_failure_summary,
        "independent_validation_boundary",
        "future_independent_evidence_required",
    )

    manifest = {
        "archive_identity": {
            "archive_name": ARCHIVE_NAME,
            "archive_as_of_date": ARCHIVE_AS_OF_DATE,
            "research_phase_status": "completed",
            "independent_validation_pending": True,
        },
        "dataset": {
            **_file_record(root, DATASET, warnings, "Dataset"),
            "row_count": dataset_profile["row_count"],
            "symbol_count": dataset_profile["symbol_count"],
            "min_date": dataset_profile["min_date"],
            "max_date": dataset_profile["max_date"],
            "feature_count": _mapping_value(
                dataset_metadata, "feature_count", warnings, "Dataset feature count"
            ),
            "target": _mapping_value(dataset_metadata, "target", warnings, "Dataset target"),
            "universe_mode": _mapping_value(
                dataset_metadata, "universe_mode", warnings, "Dataset universe mode"
            ),
        },
        "baseline": {
            "oof": {
                **_file_record(root, BASELINE_OOF, warnings, "Baseline OOF"),
                "row_count": oof_profile["row_count"],
                "prediction_date_count": oof_profile["date_count"],
                "max_prediction_date": oof_profile["max_date"],
            },
            "summary": _file_record(root, BASELINE_SUMMARY, warnings, "Baseline summary"),
            "metadata": _file_record(root, BASELINE_METADATA, warnings, "Baseline metadata"),
            "model_type": _mapping_value(dataset_metadata, "model_type", warnings, "Baseline model type"),
            "walk_forward_contract": _mapping_value(
                dataset_metadata, "walk_forward_method", warnings, "Baseline walk-forward contract"
            ),
            "prediction_timing": _mapping_value(
                dataset_metadata, "prediction_timing", warnings, "Baseline prediction timing"
            ),
            "summary_loaded": isinstance(baseline_summary, dict),
        },
        "frozen_executable_contract_a": {
            "directory": _directory_record(root, EXECUTABLE_DIR, warnings, "Frozen Executable directory"),
            "outcomes": _file_record(
                root,
                EXECUTABLE_DIR / "executable_symbol_outcomes.csv",
                warnings,
                "Frozen Executable outcomes",
            ),
            "metadata": _file_record(
                root,
                EXECUTABLE_DIR / "executable_evaluation_metadata.json",
                warnings,
                "Frozen Executable metadata",
            ),
            "audit": _file_record(
                root,
                EXECUTABLE_DIR / "executable_data_audit.json",
                warnings,
                "Frozen Executable audit",
            ),
            "manifest": _file_record(
                root,
                EXECUTABLE_DIR / "executable_contract_manifest.json",
                warnings,
                "Frozen Executable contract manifest",
            ),
            "outcome_parity_source": _file_record(
                root,
                TRAINING_MEMORY_DIR / "executable_outcome_parity.json",
                warnings,
                "Executable outcome parity",
            ),
            "keyed_alignment_source": _file_record(
                root,
                BASELINE_FAILURE_PREFLIGHT,
                warnings,
                "Baseline Failure/Opportunity Preflight",
            ),
            "outcome_contract_parity": _mapping_value(
                parity, "outcome_contract_parity", warnings, "Frozen Executable outcome parity"
            ),
            "market_data_hash_match": _nested_get(
                parity, "market_contract", "market_data_hash_match"
            ),
            "frozen_outcomes_contract_valid": _nested_get(
                parity, "frozen_contract_validation", "frozen_outcomes_contract_valid"
            ),
            "keyed_alignment": {
                "strictly_aligned": keyed_alignment.get("strictly_aligned"),
                "alignment_semantics": keyed_alignment.get("alignment_semantics"),
                "warnings": keyed_alignment.get("warnings", []),
            },
            "contract_version": _mapping_value(
                executable_manifest, "contract_version", warnings, "Frozen Executable contract version"
            ),
            "evaluation_version": _mapping_value(
                executable_metadata, "evaluation_version", warnings, "Frozen Executable evaluation version"
            ),
        },
        "regime_interaction_logistic": {
            "directory": _directory_record(root, REGIME_INTERACTION_DIR, warnings, "Regime-Interaction directory"),
            "archive_record": _file_record(
                root,
                REGIME_INTERACTION_DIR / "ARCHIVED.json",
                warnings,
                "Regime-Interaction archive record",
            ),
            "summary": _file_record(
                root,
                REGIME_INTERACTION_DIR / "regime_interaction_summary.json",
                warnings,
                "Regime-Interaction summary",
            ),
            "status": regime_status,
        },
        "training_memory": {
            "directory": _directory_record(root, TRAINING_MEMORY_DIR, warnings, "Training Memory directory"),
            "summary": _file_record(
                root,
                TRAINING_MEMORY_DIR / "training_memory_summary.json",
                warnings,
                "Training Memory summary",
            ),
            "metadata": _file_record(
                root,
                TRAINING_MEMORY_DIR / "training_memory_metadata.json",
                warnings,
                "Training Memory metadata",
            ),
            "rolling126_status": rolling_status,
            "exp_half_life_63_status": exp63_status,
            "hypothesis_status": _mapping_value(
                training_summary,
                "training_memory_hypothesis_status",
                warnings,
                "Training Memory hypothesis status",
            ),
            "next_research_direction_recorded": _mapping_value(
                training_summary,
                "next_research_direction",
                warnings,
                "Training Memory next research direction",
            ),
        },
        "nonlinear_same_target": {
            "directory": _directory_record(root, NONLINEAR_DIR, warnings, "Nonlinear Same-Target directory"),
            "hgb_oof": _file_record(
                root,
                NONLINEAR_DIR / "hist_gradient_boosting_oof_predictions.csv",
                warnings,
                "HGB OOF",
            ),
            "summary": _file_record(
                root,
                NONLINEAR_DIR / "nonlinear_same_target_summary.json",
                warnings,
                "Nonlinear Same-Target summary",
            ),
            "metadata": _file_record(
                root,
                NONLINEAR_DIR / "nonlinear_same_target_metadata.json",
                warnings,
                "Nonlinear Same-Target metadata",
            ),
            "errata": _file_record(
                root,
                NONLINEAR_DIR / "nonlinear_same_target_result_errata.json",
                warnings,
                "Nonlinear Same-Target errata",
            ),
            "candidate_status": hgb_status,
            "acceptance_passed_rule_count": _nested_get(
                nonlinear_summary, "acceptance", "passed_rule_count"
            ),
            "acceptance_failed_rule_count": _nested_get(
                nonlinear_summary, "acceptance", "failed_rule_count"
            ),
            "formal_recommendation_allowed": _mapping_value(
                nonlinear_summary,
                "formal_recommendation_allowed",
                warnings,
                "HGB formal-recommendation flag",
            ),
            "model_registry_write_allowed": _mapping_value(
                nonlinear_summary,
                "model_registry_write_allowed",
                warnings,
                "HGB Model Registry flag",
            ),
            "champion_replacement_allowed": _mapping_value(
                nonlinear_summary,
                "champion_replacement_allowed",
                warnings,
                "HGB Champion replacement flag",
            ),
        },
        "nonlinear_failure_diagnostics": {
            "directory": _directory_record(root, NONLINEAR_FAILURE_DIR, warnings, "Nonlinear failure diagnostic directory"),
            "summary": _file_record(
                root,
                NONLINEAR_FAILURE_DIR / "diagnostic_summary.json",
                warnings,
                "Nonlinear failure diagnostic summary",
            ),
            "metadata": _file_record(
                root,
                NONLINEAR_FAILURE_DIR / "diagnostic_metadata.json",
                warnings,
                "Nonlinear failure diagnostic metadata",
            ),
            "decision_status": _mapping_value(
                nonlinear_failure_summary,
                "decision_status",
                warnings,
                "Nonlinear failure decision",
            ),
            "retraining_performed": _mapping_value(
                nonlinear_failure_summary,
                "retraining_performed",
                warnings,
                "Nonlinear failure retraining flag",
            ),
            "promotion_allowed": _mapping_value(
                nonlinear_failure_summary,
                "promotion_allowed",
                warnings,
                "Nonlinear failure promotion flag",
            ),
        },
        "baseline_failure_opportunity_diagnostics": {
            "directory": _directory_record(root, BASELINE_FAILURE_DIR, warnings, "Baseline Failure/Opportunity directory"),
            "summary": _file_record(
                root,
                BASELINE_FAILURE_DIR / "diagnostic_summary.json",
                warnings,
                "Baseline Failure/Opportunity summary",
            ),
            "metadata": _file_record(
                root,
                BASELINE_FAILURE_DIR / "diagnostic_metadata.json",
                warnings,
                "Baseline Failure/Opportunity metadata",
            ),
            "daily_classification": _file_record(
                root,
                BASELINE_FAILURE_DIR / "daily_failure_classification.csv",
                warnings,
                "Baseline Failure/Opportunity daily classification",
            ),
            "diagnostic_status": _mapping_value(
                baseline_failure_summary,
                "diagnostic_status",
                warnings,
                "Baseline Failure/Opportunity status",
            ),
            "primary_conclusion": _mapping_value(
                baseline_failure_summary,
                "conclusion",
                warnings,
                "Baseline Failure/Opportunity conclusion",
            ),
            **july_diagnostic_counts,
            "production_change_allowed": production_change_allowed,
        },
        "current_state_document": {
            **_mutable_file_record(root, CURRENT_STATE, warnings, "Current research state document"),
            "frozen_conclusion_checks": state_fact_checks,
        },
        "final_boundaries": {
            "baseline_unchanged": baseline_unchanged,
            "all_challengers_rejected": all_challengers_rejected,
            "new_model_approved": _false_when(
                all_challengers_rejected,
                state_fact_checks.get("no_model_or_production_change_approved"),
            ),
            "exposure_rule_approved": _false_when(
                production_change_allowed is False,
                state_fact_checks.get("no_model_or_production_change_approved"),
            ),
            "recommendation_count_change_approved": _false_when(
                production_change_allowed is False,
                state_fact_checks.get("no_model_or_production_change_approved"),
            ),
            "production_change_approved": _false_when(
                production_change_allowed is False,
                state_fact_checks.get("no_model_or_production_change_approved"),
            ),
            "july_is_design_and_diagnostic_period": july_boundary,
            "future_independent_validation_required": (
                True
                if future_validation is not None
                and state_fact_checks.get("future_independent_data_trigger")
                else None
            ),
        },
        "warnings": sorted(set(warnings)),
    }
    return manifest


def write_july_2026_research_archive_manifest(
    manifest: dict[str, Any],
    output_path: str | Path = ARCHIVE_MANIFEST,
    project_root: str | Path = PROJECT_ROOT,
) -> Path:
    root = Path(project_root).resolve()
    output = Path(output_path)
    destination = output if output.is_absolute() else root / output
    atomic_write_json(destination, manifest)
    return destination


def verify_july_2026_research_archive(
    manifest_path: str | Path = ARCHIVE_MANIFEST,
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Read-only validation of the archive manifest and its frozen boundaries."""

    root = Path(project_root).resolve()
    source = Path(manifest_path)
    path = source if source.is_absolute() else root / source
    if not path.is_file():
        return _verification_report(
            archive_ready=False,
            blocking_reasons=[f"archive manifest is missing: {path}"],
            warnings=[],
            checked_file_count=0,
            hash_match_count=0,
            hash_mismatch_count=0,
            immutable_checked_file_count=0,
            immutable_hash_match_count=0,
            immutable_hash_mismatch_count=0,
            mutable_reference_checked_count=0,
            mutable_reference_hash_match_count=0,
            research_phase_status=None,
        )
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return _verification_report(
            archive_ready=False,
            blocking_reasons=[f"archive manifest cannot be parsed: {error}"],
            warnings=[],
            checked_file_count=0,
            hash_match_count=0,
            hash_mismatch_count=0,
            immutable_checked_file_count=0,
            immutable_hash_match_count=0,
            immutable_hash_mismatch_count=0,
            mutable_reference_checked_count=0,
            mutable_reference_hash_match_count=0,
            research_phase_status=None,
        )

    blocking_reasons: list[str] = []
    warnings = [str(value) for value in manifest.get("warnings", [])]
    file_records = list(_iter_file_records(manifest))
    unique_records = {record["path"]: record for record in file_records if record.get("path")}
    hash_match_count = 0
    hash_mismatch_count = 0
    immutable_checked_file_count = 0
    immutable_hash_match_count = 0
    immutable_hash_mismatch_count = 0
    mutable_reference_checked_count = 0
    mutable_reference_hash_match_count = 0
    mutable_reference_drift: list[str] = []
    for relative_path, record in sorted(unique_records.items()):
        expected_hash = record.get("sha256")
        source_path = root / relative_path
        if not source_path.is_file():
            blocking_reasons.append(f"referenced file is missing: {relative_path}")
            continue
        if not isinstance(expected_hash, str) or not expected_hash:
            blocking_reasons.append(f"referenced file lacks SHA256: {relative_path}")
            continue
        actual_hash = file_sha256(source_path)
        is_mutable_reference = (
            relative_path in MUTABLE_REFERENCE_PATHS
            and record.get("reference_type") == "mutable_reference"
            and record.get("mutable_reference") is True
            and isinstance(record.get("original_expected_sha256"), str)
        )
        if is_mutable_reference:
            mutable_reference_checked_count += 1
        else:
            immutable_checked_file_count += 1
        if relative_path in MUTABLE_REFERENCE_PATHS and not is_mutable_reference:
            blocking_reasons.append(
                "current_research_state.md is not explicitly marked as mutable_reference"
            )
        comparison_hash = record.get("original_expected_sha256") if is_mutable_reference else expected_hash
        if actual_hash != comparison_hash and is_mutable_reference:
            mutable_reference_drift.append(relative_path)
        elif actual_hash != comparison_hash:
            hash_mismatch_count += 1
            immutable_hash_mismatch_count += 1
            blocking_reasons.append(f"SHA256 mismatch: {relative_path}")
        else:
            hash_match_count += 1
            if is_mutable_reference:
                mutable_reference_hash_match_count += 1
            else:
                immutable_hash_match_count += 1

    _check_required_values(manifest, blocking_reasons)
    _check_date_contract(manifest, blocking_reasons)
    _check_executable_contract(manifest, blocking_reasons)
    _check_challenger_statuses(manifest, blocking_reasons)
    _check_final_boundaries(manifest, blocking_reasons)
    _check_current_state(manifest, root, blocking_reasons)
    if mutable_reference_drift:
        warnings.extend(
            f"mutable reference drift: {relative_path}"
            for relative_path in mutable_reference_drift
        )

    return _verification_report(
        archive_ready=not blocking_reasons,
        blocking_reasons=blocking_reasons,
        warnings=sorted(set(warnings)),
        checked_file_count=len(unique_records),
        hash_match_count=hash_match_count,
        hash_mismatch_count=hash_mismatch_count,
        immutable_checked_file_count=immutable_checked_file_count,
        immutable_hash_match_count=immutable_hash_match_count,
        immutable_hash_mismatch_count=immutable_hash_mismatch_count,
        mutable_reference_checked_count=mutable_reference_checked_count,
        mutable_reference_hash_match_count=mutable_reference_hash_match_count,
        research_phase_status=_nested_get(manifest, "archive_identity", "research_phase_status"),
        mutable_reference_drift=mutable_reference_drift,
    )


def _file_record(
    root: Path,
    relative_path: Path,
    warnings: list[str],
    label: str,
) -> dict[str, str | None]:
    path = root / relative_path
    if not path.is_file():
        warnings.append(f"missing source file for {label}: {relative_path.as_posix()}")
        return {"path": relative_path.as_posix(), "sha256": None}
    return {"path": relative_path.as_posix(), "sha256": file_sha256(path)}


def _mutable_file_record(
    root: Path,
    relative_path: Path,
    warnings: list[str],
    label: str,
) -> dict[str, Any]:
    record = _file_record(root, relative_path, warnings, label)
    record.update({
        "reference_type": "mutable_reference",
        "mutable_reference": True,
        "live_reference": True,
        "original_expected_sha256": record.get("sha256"),
    })
    return record


def _directory_record(
    root: Path,
    relative_path: Path,
    warnings: list[str],
    label: str,
) -> str | None:
    if not (root / relative_path).is_dir():
        warnings.append(f"missing source directory for {label}: {relative_path.as_posix()}")
        return None
    return relative_path.as_posix()


def _read_json(
    root: Path,
    relative_path: Path,
    warnings: list[str],
    label: str,
) -> dict[str, Any] | None:
    path = root / relative_path
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        warnings.append(f"cannot read {label}: {error}")
        return None
    if not isinstance(payload, dict):
        warnings.append(f"{label} must contain a JSON object")
        return None
    return payload


def _csv_profile(
    path: Path,
    date_column: str,
    warnings: list[str],
    label: str,
) -> dict[str, int | str | None]:
    result: dict[str, int | str | None] = {
        "row_count": None,
        "symbol_count": None,
        "date_count": None,
        "min_date": None,
        "max_date": None,
    }
    if not path.is_file():
        return result
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or date_column not in reader.fieldnames:
                warnings.append(f"{label} lacks required column: {date_column}")
                return result
            symbols: set[str] = set()
            dates: set[str] = set()
            row_count = 0
            for row in reader:
                row_count += 1
                value = (row.get(date_column) or "").strip()
                if value:
                    dates.add(value)
                symbol = (row.get("symbol") or "").strip()
                if symbol:
                    symbols.add(symbol)
    except OSError as error:
        warnings.append(f"cannot profile {label}: {error}")
        return result
    result.update({
        "row_count": row_count,
        "symbol_count": len(symbols),
        "date_count": len(dates),
        "min_date": min(dates) if dates else None,
        "max_date": max(dates) if dates else None,
    })
    return result


def _july_diagnostic_counts(path: Path, warnings: list[str]) -> dict[str, int | float | None]:
    result: dict[str, int | float | None] = {
        "july_mature_5d_date_count": None,
        "opportunity_insufficient_date_count": None,
        "opportunity_insufficient_date_rate": None,
        "market_bad_ranking_bad_date_count": None,
        "market_bad_ranking_bad_date_rate": None,
    }
    if not path.is_file():
        return result
    required = {
        "prediction_date",
        "mature_5d",
        "insufficient_opportunity_signal",
        "primary_failure_classification",
    }
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                warnings.append("Baseline Failure/Opportunity daily classification lacks archive columns")
                return result
            mature_rows = []
            for row in reader:
                prediction_date = (row.get("prediction_date") or "").strip()
                if (
                    "2026-07-01" <= prediction_date <= "2026-07-24"
                    and _as_bool(row.get("mature_5d")) is True
                ):
                    mature_rows.append(row)
    except OSError as error:
        warnings.append(f"cannot read Baseline Failure/Opportunity daily classification: {error}")
        return result
    mature_count = len(mature_rows)
    if not mature_count:
        result.update({
            "july_mature_5d_date_count": 0,
            "opportunity_insufficient_date_count": 0,
            "opportunity_insufficient_date_rate": None,
            "market_bad_ranking_bad_date_count": 0,
            "market_bad_ranking_bad_date_rate": None,
        })
        return result
    insufficient_count = sum(
        _as_bool(row.get("insufficient_opportunity_signal")) is True
        for row in mature_rows
    )
    market_ranking_count = sum(
        row.get("primary_failure_classification") == "market_bad_ranking_bad"
        for row in mature_rows
    )
    result.update({
        "july_mature_5d_date_count": mature_count,
        "opportunity_insufficient_date_count": insufficient_count,
        "opportunity_insufficient_date_rate": insufficient_count / mature_count,
        "market_bad_ranking_bad_date_count": market_ranking_count,
        "market_bad_ranking_bad_date_rate": market_ranking_count / mature_count,
    })
    return result


def _state_fact_checks(path: Path, warnings: list[str]) -> dict[str, bool | None]:
    if not path.is_file():
        return {name: None for name in STATE_FACTS}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        warnings.append(f"cannot read current research state document: {error}")
        return {name: None for name in STATE_FACTS}
    return {name: phrase in text for name, phrase in STATE_FACTS.items()}


def _mapping_value(
    payload: dict[str, Any] | None,
    key: str,
    warnings: list[str],
    label: str,
) -> Any:
    if not isinstance(payload, dict) or key not in payload:
        warnings.append(f"missing source field for {label}: {key}")
        return None
    return payload[key]


def _nested_get(payload: Any, *keys: str) -> Any:
    value = payload
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _all_equal(values: list[Any], expected: Any) -> bool | None:
    return None if any(value is None for value in values) else all(value == expected for value in values)


def _all_true(values: list[Any]) -> bool | None:
    return None if any(value is None for value in values) else all(value is True for value in values)


def _false_when(*conditions: Any) -> bool | None:
    return False if all(condition is True for condition in conditions) else None


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1"}:
            return True
        if lowered in {"false", "0"}:
            return False
    return None


def _iter_file_records(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            yield value
            return
        for nested in value.values():
            yield from _iter_file_records(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _iter_file_records(nested)


def _check_required_values(manifest: dict[str, Any], reasons: list[str]) -> None:
    required = (
        ("archive_identity.archive_name", _nested_get(manifest, "archive_identity", "archive_name")),
        ("archive_identity.archive_as_of_date", _nested_get(manifest, "archive_identity", "archive_as_of_date")),
        ("dataset.row_count", _nested_get(manifest, "dataset", "row_count")),
        ("dataset.symbol_count", _nested_get(manifest, "dataset", "symbol_count")),
        ("dataset.min_date", _nested_get(manifest, "dataset", "min_date")),
        ("dataset.max_date", _nested_get(manifest, "dataset", "max_date")),
        ("dataset.feature_count", _nested_get(manifest, "dataset", "feature_count")),
        ("dataset.target", _nested_get(manifest, "dataset", "target")),
        ("baseline.oof.row_count", _nested_get(manifest, "baseline", "oof", "row_count")),
        ("baseline.oof.max_prediction_date", _nested_get(manifest, "baseline", "oof", "max_prediction_date")),
        ("baseline.model_type", _nested_get(manifest, "baseline", "model_type")),
        ("baseline.walk_forward_contract", _nested_get(manifest, "baseline", "walk_forward_contract")),
        ("baseline.prediction_timing", _nested_get(manifest, "baseline", "prediction_timing")),
    )
    for label, value in required:
        if value is None:
            reasons.append(f"required archive field is null: {label}")
    if _nested_get(manifest, "archive_identity", "archive_name") != ARCHIVE_NAME:
        reasons.append("archive name does not match July 2026 closeout contract")
    if _nested_get(manifest, "archive_identity", "research_phase_status") != "completed":
        reasons.append("research phase is not marked completed")
    if _nested_get(manifest, "archive_identity", "independent_validation_pending") is not True:
        reasons.append("independent validation pending boundary is absent")


def _check_date_contract(manifest: dict[str, Any], reasons: list[str]) -> None:
    archive_date = _nested_get(manifest, "archive_identity", "archive_as_of_date")
    dataset_date = _nested_get(manifest, "dataset", "max_date")
    baseline_date = _nested_get(manifest, "baseline", "oof", "max_prediction_date")
    if archive_date != ARCHIVE_AS_OF_DATE:
        reasons.append("archive as-of date does not match the frozen July closeout date")
    if dataset_date != ARCHIVE_AS_OF_DATE:
        reasons.append("Dataset max date does not match the frozen July closeout date")
    if baseline_date != ARCHIVE_AS_OF_DATE:
        reasons.append("Baseline OOF max prediction date does not match the frozen July closeout date")


def _check_executable_contract(manifest: dict[str, Any], reasons: list[str]) -> None:
    contract = manifest.get("frozen_executable_contract_a", {})
    if contract.get("outcome_contract_parity") != "passed":
        reasons.append("Frozen Executable outcome contract parity is not passed")
    if contract.get("market_data_hash_match") is not True:
        reasons.append("Frozen Executable market data hash does not match")
    if contract.get("frozen_outcomes_contract_valid") is not True:
        reasons.append("Frozen Executable contract is not valid")
    if _nested_get(contract, "keyed_alignment", "strictly_aligned") is not True:
        reasons.append("Frozen Executable keyed alignment is not strictly aligned")


def _check_challenger_statuses(manifest: dict[str, Any], reasons: list[str]) -> None:
    statuses = {
        "Regime-Interaction Logistic": _nested_get(manifest, "regime_interaction_logistic", "status"),
        "Rolling126": _nested_get(manifest, "training_memory", "rolling126_status"),
        "ExpHalfLife63": _nested_get(manifest, "training_memory", "exp_half_life_63_status"),
        "HistGradientBoosting": _nested_get(manifest, "nonlinear_same_target", "candidate_status"),
    }
    for label, status in statuses.items():
        if status != "rejected":
            reasons.append(f"challenger is not rejected: {label}={status!r}")


def _check_final_boundaries(manifest: dict[str, Any], reasons: list[str]) -> None:
    boundaries = manifest.get("final_boundaries", {})
    expected = {
        "baseline_unchanged": True,
        "all_challengers_rejected": True,
        "new_model_approved": False,
        "exposure_rule_approved": False,
        "recommendation_count_change_approved": False,
        "production_change_approved": False,
        "july_is_design_and_diagnostic_period": True,
        "future_independent_validation_required": True,
    }
    for field, expected_value in expected.items():
        if boundaries.get(field) != expected_value:
            reasons.append(f"final boundary is invalid: {field}={boundaries.get(field)!r}")


def _check_current_state(
    manifest: dict[str, Any],
    root: Path,
    reasons: list[str],
) -> None:
    facts = _nested_get(manifest, "current_state_document", "frozen_conclusion_checks")
    if not isinstance(facts, dict):
        reasons.append("current research state checks are missing")
    else:
        for fact, present in facts.items():
            if present is not True:
                reasons.append(f"current research state is missing frozen conclusion: {fact}")
    relative_path = _nested_get(manifest, "current_state_document", "path")
    if not isinstance(relative_path, str):
        reasons.append("current research state path is missing")
        return
    source_path = root / relative_path
    if not source_path.is_file():
        reasons.append("current research state document is missing")
        return
    try:
        text = " ".join(source_path.read_text(encoding="utf-8").split())
    except OSError as error:
        reasons.append(f"current research state document cannot be read: {error}")
        return
    for marker in LIVE_STATE_MARKERS:
        if marker not in text:
            reasons.append(f"current research state is missing live conclusion marker: {marker}")


def _verification_report(
    *,
    archive_ready: bool,
    blocking_reasons: list[str],
    warnings: list[str],
    checked_file_count: int,
    hash_match_count: int,
    hash_mismatch_count: int,
    immutable_checked_file_count: int,
    immutable_hash_match_count: int,
    immutable_hash_mismatch_count: int,
    mutable_reference_checked_count: int,
    mutable_reference_hash_match_count: int,
    research_phase_status: str | None,
    mutable_reference_drift: list[str] | None = None,
) -> dict[str, Any]:
    drift = sorted(set(mutable_reference_drift or []))
    return {
        "archive_ready": archive_ready,
        "blocking_reasons": blocking_reasons,
        "warnings": warnings,
        "checked_file_count": checked_file_count,
        "hash_match_count": hash_match_count,
        "hash_mismatch_count": hash_mismatch_count,
        "immutable_checked_file_count": immutable_checked_file_count,
        "immutable_hash_match_count": immutable_hash_match_count,
        "immutable_hash_mismatch_count": immutable_hash_mismatch_count,
        "mutable_reference_checked_count": mutable_reference_checked_count,
        "mutable_reference_hash_match_count": mutable_reference_hash_match_count,
        "mutable_reference_drift_count": len(drift),
        "mutable_reference_drift": drift,
        "research_phase_status": research_phase_status,
        "next_operational_trigger": NEXT_OPERATIONAL_TRIGGER,
    }
