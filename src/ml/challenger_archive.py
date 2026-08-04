from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.ml.shadow_manifest import atomic_write_json, file_sha256


ARCHIVE_VERSION = "challenger_archive_v1"


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def archive_regime_interaction(
    directory: str | Path,
    *,
    archived_at: str | None = None,
) -> dict[str, Any]:
    root = Path(directory)
    summary_path = root / "regime_interaction_summary.json"
    metadata_path = root / "regime_interaction_metadata.json"
    config_path = root / "challenger_config_hash.json"
    interaction_spec_path = root / "interaction_spec.json"
    acceptance_spec_path = root / "acceptance_spec.json"
    required = (
        summary_path,
        metadata_path,
        config_path,
        interaction_spec_path,
        acceptance_spec_path,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Challenger archive inputs missing: {missing}")

    source_hashes_before = {
        "summary": file_sha256(summary_path),
        "metadata": file_sha256(metadata_path),
        "config": file_sha256(config_path),
        "interaction_spec": file_sha256(interaction_spec_path),
        "acceptance_spec": file_sha256(acceptance_spec_path),
    }
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    status = str(summary.get("challenger_status") or "")
    if status != "rejected":
        raise ValueError(
            "Regime-Interaction v1 can only be archived by this action "
            f"when status=rejected; found {status or 'missing'}"
        )

    acceptance = summary.get("acceptance") or {}
    failed = [str(value) for value in acceptance.get("failed_rule_ids") or []]
    contract = (
        metadata.get("baseline_contract")
        or summary.get("baseline_contract")
        or {}
    )
    config_hash = (
        summary.get("challenger_config_hash")
        or metadata.get("challenger_config_hash")
        or config_payload.get("challenger_config_hash")
        or config_payload.get("config_hash")
    )
    payload = {
        "archive_version": ARCHIVE_VERSION,
        "challenger_name": "Regime-Interaction Logistic Challenger",
        "challenger_version": (
            summary.get("challenger_version")
            or metadata.get("challenger_version")
            or "regime_interaction_logistic_v1"
        ),
        "archived_at": archived_at or datetime.now(timezone.utc).isoformat(),
        "status": "rejected",
        "eligible_for_dual_shadow_research": False,
        "champion_replacement_allowed": False,
        "formal_recommendation_allowed": False,
        "reason_codes": [
            "diagnostic_july_top20_5d_excess_not_improved",
            "diagnostic_july_non_overlapping_5d_not_improved",
            "same_diagnostic_july_must_not_be_reused_for_interaction_retuning",
            "baseline_remains_unchanged",
        ],
        "failed_acceptance_rules": failed,
        "design_cutoff": (
            summary.get("challenger_design_cutoff")
            or metadata.get("challenger_design_cutoff")
        ),
        "diagnostic_period": {
            "start": summary.get("diagnostic_period_start"),
            "end": summary.get("diagnostic_period_end"),
            "independent_holdout": False,
        },
        "baseline_contract_hash": _canonical_hash(contract),
        "challenger_config_hash": config_hash,
        "source_summary_sha256": source_hashes_before["summary"],
        "source_metadata_sha256": source_hashes_before["metadata"],
        "source_config_sha256": source_hashes_before["config"],
        "source_interaction_spec_sha256": source_hashes_before[
            "interaction_spec"
        ],
        "source_acceptance_spec_sha256": source_hashes_before[
            "acceptance_spec"
        ],
        "notes": [
            "Archived research result; original code and outputs are retained.",
            "This record is not a Model Registry entry.",
            "The rejected Challenger cannot replace the Champion or generate formal recommendations.",
        ],
    }
    archive_path = root / "ARCHIVED.json"
    atomic_write_json(archive_path, payload)

    source_hashes_after = {
        "summary": file_sha256(summary_path),
        "metadata": file_sha256(metadata_path),
        "config": file_sha256(config_path),
        "interaction_spec": file_sha256(interaction_spec_path),
        "acceptance_spec": file_sha256(acceptance_spec_path),
    }
    if source_hashes_after != source_hashes_before:
        raise RuntimeError("Challenger source artifacts changed during archive")
    return {
        **payload,
        "archive_path": str(archive_path),
        "source_files_unchanged": True,
    }
