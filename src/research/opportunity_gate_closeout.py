from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator, Mapping

from src.ml.shadow_manifest import atomic_write_json, file_sha256


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLOSEOUT_MANIFEST = Path("data/research_state/opportunity_gate_v1_closeout_manifest.json")
GATE_DIR = Path("data/ml/exposure_research/opportunity_gate_v1")
DIAGNOSTIC_DIR = Path("data/ml/exposure_research/opportunity_gate_v1_failure_diagnostics")
CURRENT_STATE = Path("docs/current_research_state.md")

EXPECTED_FAILED_RULES = {
    "pre_july_net_return_safety": {"threshold": -0.003, "value": -0.004396667773818728},
    "q2_net_return_safety": {"threshold": -0.005, "value": -0.010375682982281892},
}
EXPECTED_PRIMARY_CONCLUSION = "july_specific_protection_not_generalizable"
MUTABLE_REFERENCE_PATHS = {
    CURRENT_STATE.as_posix(),
    "data/research_state/july_2026_research_archive_manifest.json",
}
NEXT_OPERATIONAL_TRIGGER = (
    "等待2026-07-31之后的新独立数据成熟。不得根据July结果调节Gate v1；"
    "未来只能研究状态触发结构是否具有可迁移性，不得自动恢复Gate候选资格。"
)

GATE_OUTPUT_FILES = {
    "spec": "opportunity_gate_spec.json",
    "acceptance_spec": "acceptance_spec.json",
    "config_hash": "config_hash.json",
    "input_contract": "input_contract.json",
    "states": "gate_daily_states.csv",
    "by_date": "baseline_vs_gate_by_date.csv",
    "by_week": "baseline_vs_gate_by_week.csv",
    "by_period": "baseline_vs_gate_by_period.csv",
    "non_overlapping": "non_overlapping_5d_review.csv",
    "top10": "top10_sensitivity.csv",
    "threshold_audit": "training_or_threshold_audit.csv",
    "summary": "opportunity_gate_summary.json",
}

DIAGNOSTIC_OUTPUT_FILES = {
    "spec": "diagnostic_spec.json",
    "input_contract": "input_contract.json",
    "hashes_before": "input_hashes_before.json",
    "hashes_after": "input_hashes_after.json",
    "failed_rules": "failed_acceptance_rules.csv",
    "date_level": "date_level_failure_decomposition.csv",
    "period": "period_failure_summary.csv",
    "monthly": "monthly_failure_summary.csv",
    "state": "state_failure_summary.csv",
    "transition": "state_transition_cost_summary.csv",
    "flag": "flag_failure_summary.csv",
    "flag_count": "flag_count_matrix.csv",
    "reason": "reason_code_summary.csv",
    "concentration": "loss_concentration_summary.csv",
    "harmful_runs": "harmful_deleveraging_runs.csv",
    "july_comparison": "july_vs_pre_july_comparison.csv",
    "top10": "top10_sensitivity_diagnostics.csv",
    "summary": "opportunity_gate_v1_failure_summary.json",
}

STATE_FACTS = {
    "gate_v1_rejected": (
        "Opportunity Gate v1 remains rejected",
        "Opportunity Gate v1 is rejected",
    ),
    "gate_v1_research_line_closed": ("Gate v1 research line is closed",),
    "acceptance_13_of_15_passed": (
        "13/15 Acceptance passed",
        "13 / 15 Acceptance passed",
    ),
    "pre_july_safety_failed": (
        "pre-July and Q2 safety",
        "pre-July safety failed",
        "pre_july_net_return_safety",
    ),
    "q2_safety_failed": (
        "pre-July and Q2 safety",
        "Q2 safety failed",
        "q2_net_return_safety",
    ),
    "july_protection_not_generalizable": (
        "july_specific_protection_not_generalizable",
        "July protection strong but not generalizable",
    ),
    "no_gate_v2_threshold_or_exposure_retuning": (
        "No Shadow, Production, recommendation, position, acceptance, threshold, exposure-state, or Gate v2 change is approved",
        "No Gate v2 threshold or exposure retuning is approved",
    ),
    "no_gate_shadow_approval": (
        "No Shadow, Production, recommendation, position, acceptance, threshold, exposure-state, or Gate v2 change is approved",
        "No Gate Shadow approval",
    ),
    "no_production_approval": (
        "No Shadow, Production, recommendation, position, acceptance, threshold, exposure-state, or Gate v2 change is approved",
        "No Production approval",
    ),
    "future_independent_post_july_evidence_required": (
        "future independent data",
        "future independent post-July evidence",
    ),
    "gate_v1_cannot_regain_candidate_eligibility": (
        "does not restore Gate candidate eligibility",
        "must not automatically regain candidate eligibility",
    ),
}

STATE_REVERSAL_MARKERS = {
    "gate_v1_approved": (
        "Opportunity Gate v1 is approved",
        "Opportunity Gate v1 approved",
        "Opportunity Gate v1 has been approved",
        "Gate v1 is approved",
    ),
}


def build_opportunity_gate_v1_closeout_manifest(
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Build a deterministic, read-only closeout record from frozen Gate artifacts."""

    root = Path(project_root).resolve()
    warnings: list[str] = []
    gate_summary = _read_json(root, GATE_DIR / "opportunity_gate_summary.json", warnings, "Gate v1 summary")
    gate_metadata = _read_json(root, GATE_DIR / "opportunity_gate_metadata.json", warnings, "Gate v1 metadata")
    diagnostic_summary = _read_json(
        root,
        DIAGNOSTIC_DIR / "opportunity_gate_v1_failure_summary.json",
        warnings,
        "Failure Diagnostics summary",
    )
    diagnostic_metadata = _read_json(
        root,
        DIAGNOSTIC_DIR / "opportunity_gate_v1_failure_metadata.json",
        warnings,
        "Failure Diagnostics metadata",
    )

    acceptance = gate_summary.get("acceptance") if isinstance(gate_summary, dict) else None
    rules = list(acceptance.get("rules") or []) if isinstance(acceptance, dict) else []
    failed_rules = [rule for rule in rules if isinstance(rule, dict) and rule.get("passed") is False]
    diagnostic_before = _mapping(diagnostic_metadata.get("input_hashes_before"), warnings, "diagnostic input hashes before")
    diagnostic_after = _mapping(diagnostic_metadata.get("input_hashes_after"), warnings, "diagnostic input hashes after")
    protected_records = _hash_records(root, diagnostic_after, warnings)

    manifest = {
        "closeout_identity": {
            "closeout_name": "opportunity_gate_v1_research_closeout",
            "source_candidate_status": gate_summary.get("candidate_status") if isinstance(gate_summary, dict) else None,
            "research_phase_status": "completed",
            "independent_future_research_required": True,
        },
        "gate_v1": {
            "directory": _directory_record(root, GATE_DIR, warnings, "Gate v1 formal directory"),
            "summary": _file_record(root, GATE_DIR / "opportunity_gate_summary.json", warnings, "Gate v1 summary"),
            "metadata": _file_record(root, GATE_DIR / "opportunity_gate_metadata.json", warnings, "Gate v1 metadata"),
            "candidate_status": gate_summary.get("candidate_status") if isinstance(gate_summary, dict) else None,
            "acceptance": {
                "rule_count": len(rules),
                "passed_rule_count": acceptance.get("passed_rule_count") if isinstance(acceptance, dict) else None,
                "failed_rule_count": acceptance.get("failed_rule_count") if isinstance(acceptance, dict) else None,
                "inconclusive_rule_count": acceptance.get("inconclusive_rule_count") if isinstance(acceptance, dict) else None,
                "rules": rules,
            },
            "failed_rules": failed_rules,
            "output_hashes": _mapping(gate_metadata.get("output_hashes"), warnings, "Gate v1 output hashes"),
            "protected_input_hashes": {
                "before": _mapping(gate_metadata.get("input_hashes_before"), warnings, "Gate v1 input hashes before"),
                "after": _mapping(gate_metadata.get("input_hashes_after"), warnings, "Gate v1 input hashes after"),
            },
        },
        "failure_diagnostics": {
            "directory": _directory_record(root, DIAGNOSTIC_DIR, warnings, "Failure Diagnostics formal directory"),
            "summary": _file_record(
                root,
                DIAGNOSTIC_DIR / "opportunity_gate_v1_failure_summary.json",
                warnings,
                "Failure Diagnostics summary",
            ),
            "metadata": _file_record(
                root,
                DIAGNOSTIC_DIR / "opportunity_gate_v1_failure_metadata.json",
                warnings,
                "Failure Diagnostics metadata",
            ),
            "diagnostic_status": diagnostic_summary.get("diagnostic_status") if isinstance(diagnostic_summary, dict) else None,
            "primary_conclusion": diagnostic_summary.get("primary_conclusion") if isinstance(diagnostic_summary, dict) else None,
            "primary_conclusion_evidence": diagnostic_summary.get("primary_conclusion_evidence") if isinstance(diagnostic_summary, dict) else None,
            "output_hashes": _mapping(diagnostic_metadata.get("output_hashes"), warnings, "Failure Diagnostics output hashes"),
            "protected_input_hashes": {
                "before": diagnostic_before,
                "after": diagnostic_after,
            },
        },
        "protected_inputs": protected_records,
        "current_state_document": {
            **_file_record(root, CURRENT_STATE, warnings, "Current research state"),
            "required_conclusion_checks": _state_checks(root / CURRENT_STATE),
        },
        "final_boundaries": {
            "candidate_rejected": _equals(gate_summary, "candidate_status", "rejected"),
            "diagnostic_completed": _equals(diagnostic_summary, "diagnostic_status", "completed_read_only"),
            "shadow_allowed": _bool_value(diagnostic_summary, "shadow_write_performed"),
            "production_allowed": _bool_value(diagnostic_summary, "production_change_allowed"),
            "registry_write_allowed": _bool_value(diagnostic_summary, "registry_write_performed"),
            "v2_approved": _bool_value(diagnostic_summary, "v2_approved"),
            "threshold_retuning_allowed": _bool_value(diagnostic_summary, "threshold_change_performed"),
            "independent_future_research_required": True,
        },
        "warnings": sorted(set(warnings)),
    }
    return manifest


def write_opportunity_gate_v1_closeout_manifest(
    manifest: Mapping[str, Any],
    manifest_path: str | Path = CLOSEOUT_MANIFEST,
    project_root: str | Path = PROJECT_ROOT,
) -> Path:
    root = Path(project_root).resolve()
    target = Path(manifest_path)
    if not target.is_absolute():
        target = root / target
    atomic_write_json(target, dict(manifest))
    return target


def verify_opportunity_gate_v1_closeout(
    manifest_path: str | Path = CLOSEOUT_MANIFEST,
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    target = Path(manifest_path)
    if not target.is_absolute():
        target = root / target
    reasons: list[str] = []
    warnings: list[str] = []
    if not target.is_file():
        return _report(False, ["closeout manifest is missing"], warnings, 0, 0, 0, None, None, None)
    try:
        manifest = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _report(False, [f"closeout manifest cannot be read: {exc}"], warnings, 0, 0, 0, None, None, None)

    file_counts, file_warnings = _verify_file_records(root, manifest, reasons)
    warnings.extend(file_warnings)
    _check_directory_membership(root, manifest, reasons)
    _check_output_hashes(manifest, "gate_v1", GATE_OUTPUT_FILES, root, reasons)
    _check_output_hashes(manifest, "failure_diagnostics", DIAGNOSTIC_OUTPUT_FILES, root, reasons)
    _check_gate_contract(manifest, reasons)
    _check_diagnostic_contract(manifest, reasons)
    protected_warnings, protected_counts = _check_protected_hashes(
        manifest,
        root,
        reasons,
    )
    warnings.extend(protected_warnings)
    _check_boundaries(manifest, reasons)
    current_state_checks = _check_current_state(root, manifest, reasons)
    warnings.extend(str(item) for item in manifest.get("warnings", []) if isinstance(item, str))
    immutable_checked = (
        file_counts["immutable_checked_files"]
        + protected_counts["immutable_checked_files"]
    )
    immutable_matches = (
        file_counts["immutable_hash_matches"]
        + protected_counts["immutable_hash_matches"]
    )
    immutable_mismatches = (
        file_counts["immutable_hash_mismatches"]
        + protected_counts["immutable_hash_mismatches"]
    )
    mutable_checked = (
        file_counts["mutable_references_checked"]
        + protected_counts["mutable_references_checked"]
    )
    mutable_drifts = (
        file_counts["mutable_reference_drifts"]
        + protected_counts["mutable_reference_drifts"]
    )
    return _report(
        not reasons,
        reasons,
        sorted(set(warnings)),
        immutable_checked,
        immutable_matches,
        immutable_mismatches,
        _nested_get(manifest, "gate_v1", "candidate_status"),
        _nested_get(manifest, "failure_diagnostics", "diagnostic_status"),
        _nested_get(manifest, "failure_diagnostics", "primary_conclusion"),
        mutable_references_checked=mutable_checked,
        mutable_reference_drifts=mutable_drifts,
        current_state_gate_closure_checks=current_state_checks,
    )


def _read_json(root: Path, relative: Path, warnings: list[str], label: str) -> dict[str, Any]:
    path = root / relative
    if not path.is_file():
        warnings.append(f"missing {label}: {relative.as_posix()}")
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        warnings.append(f"cannot read {label}: {exc}")
        return {}
    if not isinstance(payload, dict):
        warnings.append(f"invalid {label}: expected JSON object")
        return {}
    return payload


def _file_record(root: Path, relative: Path, warnings: list[str], label: str) -> dict[str, Any]:
    path = root / relative
    if not path.is_file():
        warnings.append(f"missing {label}: {relative.as_posix()}")
        return {"path": relative.as_posix(), "sha256": None, "exists": False}
    return {"path": relative.as_posix(), "sha256": file_sha256(path), "exists": True}


def _directory_record(root: Path, relative: Path, warnings: list[str], label: str) -> dict[str, Any]:
    directory = root / relative
    if not directory.is_dir():
        warnings.append(f"missing {label}: {relative.as_posix()}")
        return {"path": relative.as_posix(), "exists": False, "file_count": None, "files": []}
    files = [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": file_sha256(path),
            "exists": True,
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    ]
    return {"path": relative.as_posix(), "exists": True, "file_count": len(files), "files": files}


def _mapping(value: Any, warnings: list[str], label: str) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    warnings.append(f"missing or invalid {label}")
    return {}


def _hash_records(root: Path, hashes: Mapping[str, Any], warnings: list[str]) -> list[dict[str, Any]]:
    records = []
    for raw_path, expected in sorted(hashes.items()):
        if not isinstance(raw_path, str) or not isinstance(expected, str):
            warnings.append("protected input hash entry is invalid")
            continue
        normalized = raw_path.replace("\\", "/")
        if normalized == CURRENT_STATE.as_posix():
            continue
        records.append({"path": normalized, "sha256": expected})
    return records


def _state_checks(path: Path) -> dict[str, bool]:
    if not path.is_file():
        return {name: False for name in STATE_FACTS}
    text = " ".join(path.read_text(encoding="utf-8").split()).casefold()
    return {
        name: any(phrase.casefold() in text for phrase in alternatives)
        for name, alternatives in STATE_FACTS.items()
    }


def _state_reversal_checks(path: Path) -> dict[str, bool]:
    if not path.is_file():
        return {name: False for name in STATE_REVERSAL_MARKERS}
    text = " ".join(path.read_text(encoding="utf-8").split()).casefold()
    return {
        name: any(phrase.casefold() in text for phrase in alternatives)
        for name, alternatives in STATE_REVERSAL_MARKERS.items()
    }


def _equals(payload: Any, key: str, value: Any) -> bool | None:
    if not isinstance(payload, dict) or key not in payload:
        return None
    return payload.get(key) == value


def _bool_value(payload: Any, key: str) -> bool | None:
    if not isinstance(payload, dict) or key not in payload:
        return None
    value = payload.get(key)
    return value if isinstance(value, bool) else None


def _iter_file_records(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        if {"path", "sha256"}.issubset(value):
            yield value
            return
        for child in value.values():
            yield from _iter_file_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_file_records(child)


def _verify_file_records(
    root: Path,
    manifest: Mapping[str, Any],
    reasons: list[str],
) -> tuple[dict[str, int], list[str]]:
    records = {}
    for record in _iter_file_records({
        "gate": manifest.get("gate_v1", {}),
        "diagnostic": manifest.get("failure_diagnostics", {}),
        "state": manifest.get("current_state_document", {}),
    }):
        path = record.get("path")
        if isinstance(path, str):
            records[path] = record
    counts = {
        "immutable_checked_files": 0,
        "immutable_hash_matches": 0,
        "immutable_hash_mismatches": 0,
        "mutable_references_checked": 0,
        "mutable_reference_drifts": 0,
    }
    warnings: list[str] = []
    for relative, record in sorted(records.items()):
        expected = record.get("sha256")
        path = root / relative
        mutable = relative in MUTABLE_REFERENCE_PATHS
        if mutable:
            counts["mutable_references_checked"] += 1
            if (
                expected is None
                or not path.is_file()
                or file_sha256(path) != expected
            ):
                counts["mutable_reference_drifts"] += 1
                warnings.append(_mutable_reference_warning(relative))
            continue
        counts["immutable_checked_files"] += 1
        if expected is None:
            counts["immutable_hash_mismatches"] += 1
            reasons.append(f"referenced file hash is null: {relative}")
        elif not path.is_file():
            counts["immutable_hash_mismatches"] += 1
            reasons.append(f"referenced file is missing: {relative}")
        elif file_sha256(path) != expected:
            counts["immutable_hash_mismatches"] += 1
            reasons.append(f"referenced file hash mismatch: {relative}")
        else:
            counts["immutable_hash_matches"] += 1
    return counts, warnings


def _check_directory_membership(root: Path, manifest: Mapping[str, Any], reasons: list[str]) -> None:
    for section in ("gate_v1", "failure_diagnostics"):
        directory = _nested_get(manifest, section, "directory")
        if not isinstance(directory, dict) or directory.get("exists") is not True:
            reasons.append(f"{section} formal directory is missing from closeout manifest")
            continue
        relative = directory.get("path")
        files = directory.get("files")
        if not isinstance(relative, str) or not isinstance(files, list):
            reasons.append(f"{section} formal directory record is invalid")
            continue
        actual = sorted(path.relative_to(root).as_posix() for path in (root / relative).rglob("*") if path.is_file())
        recorded = sorted(record.get("path") for record in files if isinstance(record, dict))
        if actual != recorded:
            reasons.append(f"{section} formal directory membership changed")


def _check_output_hashes(
    manifest: Mapping[str, Any],
    section: str,
    mapping: Mapping[str, str],
    root: Path,
    reasons: list[str],
) -> None:
    output_hashes = _nested_get(manifest, section, "output_hashes")
    directory = _nested_get(manifest, section, "directory", "path")
    if not isinstance(output_hashes, dict) or not isinstance(directory, str):
        reasons.append(f"{section} output hashes are missing")
        return
    for key, filename in mapping.items():
        expected = output_hashes.get(key)
        path = root / directory / filename
        if not isinstance(expected, str):
            reasons.append(f"{section} output hash is missing: {key}")
        elif not path.is_file() or file_sha256(path) != expected:
            reasons.append(f"{section} output hash mismatch: {key}")


def _check_gate_contract(manifest: Mapping[str, Any], reasons: list[str]) -> None:
    gate = manifest.get("gate_v1", {})
    acceptance = gate.get("acceptance", {}) if isinstance(gate, dict) else {}
    if gate.get("candidate_status") != "rejected":
        reasons.append("Gate v1 candidate status is not rejected")
    if acceptance.get("rule_count") != 15:
        reasons.append("Gate v1 acceptance rule count is not 15")
    if acceptance.get("passed_rule_count") != 13 or acceptance.get("failed_rule_count") != 2:
        reasons.append("Gate v1 acceptance passed/failed counts are not 13/2")
    if acceptance.get("inconclusive_rule_count") != 0:
        reasons.append("Gate v1 acceptance inconclusive count is not zero")
    failed = gate.get("failed_rules") if isinstance(gate, dict) else None
    if not isinstance(failed, list) or len(failed) != 2:
        reasons.append("Gate v1 does not contain exactly two failed acceptance rules")
        return
    actual = {rule.get("name"): rule for rule in failed if isinstance(rule, dict)}
    if set(actual) != set(EXPECTED_FAILED_RULES):
        reasons.append("Gate v1 failed acceptance rule names do not match the frozen contract")
        return
    for name, expected in EXPECTED_FAILED_RULES.items():
        rule = actual[name]
        if not _close(rule.get("threshold"), expected["threshold"]) or not _close(rule.get("value"), expected["value"]):
            reasons.append(f"Gate v1 failed acceptance rule value mismatch: {name}")


def _check_diagnostic_contract(manifest: Mapping[str, Any], reasons: list[str]) -> None:
    diagnostic = manifest.get("failure_diagnostics", {})
    if diagnostic.get("diagnostic_status") != "completed_read_only":
        reasons.append("Failure Diagnostics status is not completed_read_only")
    if diagnostic.get("primary_conclusion") != EXPECTED_PRIMARY_CONCLUSION:
        reasons.append("Failure Diagnostics primary conclusion does not match closeout")
    if diagnostic.get("primary_conclusion_evidence") is None:
        reasons.append("Failure Diagnostics primary conclusion evidence is null")


def _check_protected_hashes(
    manifest: Mapping[str, Any],
    root: Path,
    reasons: list[str],
) -> tuple[list[str], dict[str, int]]:
    warnings: list[str] = []
    counts = {
        "immutable_checked_files": 0,
        "immutable_hash_matches": 0,
        "immutable_hash_mismatches": 0,
        "mutable_references_checked": 0,
        "mutable_reference_drifts": 0,
    }
    for section in ("gate_v1", "failure_diagnostics"):
        hashes = _nested_get(manifest, section, "protected_input_hashes")
        if not isinstance(hashes, dict) or hashes.get("before") != hashes.get("after"):
            reasons.append(f"{section} protected input hashes changed or are missing")
    records = manifest.get("protected_inputs")
    if not isinstance(records, list) or not records:
        reasons.append("protected input hash records are missing")
        return warnings, counts
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str) or not isinstance(record.get("sha256"), str):
            reasons.append("protected input hash record is invalid")
            continue
        path = root / record["path"]
        mutable = record["path"] in MUTABLE_REFERENCE_PATHS
        if mutable:
            counts["mutable_references_checked"] += 1
            if not path.is_file() or file_sha256(path) != record["sha256"]:
                counts["mutable_reference_drifts"] += 1
                warnings.append(_mutable_reference_warning(record["path"]))
            continue
        counts["immutable_checked_files"] += 1
        if not path.is_file() or file_sha256(path) != record["sha256"]:
            counts["immutable_hash_mismatches"] += 1
            reasons.append(f"protected input hash mismatch: {record['path']}")
        else:
            counts["immutable_hash_matches"] += 1
    return warnings, counts


def _check_boundaries(manifest: Mapping[str, Any], reasons: list[str]) -> None:
    boundaries = manifest.get("final_boundaries", {})
    expected = {
        "candidate_rejected": True,
        "diagnostic_completed": True,
        "shadow_allowed": False,
        "production_allowed": False,
        "registry_write_allowed": False,
        "v2_approved": False,
        "threshold_retuning_allowed": False,
        "independent_future_research_required": True,
    }
    for key, value in expected.items():
        if boundaries.get(key) != value:
            reasons.append(f"closeout boundary is invalid: {key}={boundaries.get(key)!r}")


def _check_current_state(
    root: Path,
    manifest: Mapping[str, Any],
    reasons: list[str],
) -> dict[str, bool]:
    historical_checks = _nested_get(
        manifest,
        "current_state_document",
        "required_conclusion_checks",
    )
    if not isinstance(historical_checks, dict):
        reasons.append("current research state conclusion checks are missing")
    document = _nested_get(manifest, "current_state_document")
    if not isinstance(document, dict) or document.get("path") != CURRENT_STATE.as_posix():
        reasons.append("current research state reference path is invalid")
    checks = _state_checks(root / CURRENT_STATE)
    for fact, present in checks.items():
        if present is not True:
            reasons.append(f"current_state_gate_closure_fact_missing:{fact}")
    reversals = _state_reversal_checks(root / CURRENT_STATE)
    for marker, present in reversals.items():
        if present:
            reasons.append(f"current_state_gate_closure_fact_reversed:{marker}")
    return checks


def _mutable_reference_warning(relative: str) -> str:
    if relative == CURRENT_STATE.as_posix():
        return "mutable current-state reference drift: " + relative
    return "mutable schema-reference drift: " + relative


def _nested_get(value: Any, *keys: str) -> Any:
    current = value
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _close(value: Any, expected: float) -> bool:
    try:
        return math.isclose(float(value), expected, rel_tol=0.0, abs_tol=1e-12)
    except (TypeError, ValueError):
        return False


def _report(
    closeout_ready: bool,
    blocking_reasons: list[str],
    warnings: list[str],
    checked_file_count: int,
    hash_match_count: int,
    hash_mismatch_count: int,
    gate_candidate_status: str | None,
    diagnostic_status: str | None,
    primary_conclusion: str | None,
    *,
    mutable_references_checked: int = 0,
    mutable_reference_drifts: int = 0,
    current_state_gate_closure_checks: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    return {
        "closeout_ready": closeout_ready,
        "blocking_reasons": sorted(set(blocking_reasons)),
        "warnings": warnings,
        "checked_file_count": checked_file_count + mutable_references_checked,
        "hash_match_count": hash_match_count,
        "hash_mismatch_count": hash_mismatch_count,
        "immutable_checked_files": checked_file_count,
        "immutable_hash_matches": hash_match_count,
        "immutable_hash_mismatches": hash_mismatch_count,
        "mutable_references_checked": mutable_references_checked,
        "mutable_reference_drifts": mutable_reference_drifts,
        "current_state_gate_closure_checks": dict(
            current_state_gate_closure_checks or {}
        ),
        "gate_candidate_status": gate_candidate_status,
        "diagnostic_status": diagnostic_status,
        "primary_conclusion": primary_conclusion,
        "next_operational_trigger": NEXT_OPERATIONAL_TRIGGER,
    }
