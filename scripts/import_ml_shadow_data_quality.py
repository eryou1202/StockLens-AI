from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.update_ml_shadow_outcomes import _read_research_dataset, _summary
from src.ml.shadow_data_quality import (
    ShadowDataQualityError,
    import_quality_audit,
)
from src.ml.shadow_manifest import atomic_write_json, file_sha256


PROTECTED_FILENAMES = (
    "ml_shadow_history.csv",
    "ml_shadow_latest.csv",
    "ml_shadow_latest.json",
    "ml_shadow_manifest_history.csv",
    "ml_shadow_outcomes.csv",
)


def _protected_hashes(shadow_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    missing: list[str] = []
    for name in PROTECTED_FILENAMES:
        path = shadow_dir / name
        if not path.exists():
            missing.append(str(path))
        else:
            hashes[str(path)] = file_sha256(path)
    if missing:
        raise ShadowDataQualityError(
            "protected Shadow files missing: " + ", ".join(missing)
        )
    return dict(sorted(hashes.items()))


def import_and_refresh_quality_summary(
    *,
    audit_summary: str | Path,
    shadow_dir: str | Path,
    dataset: str | Path,
    quality_ledger: str | Path | None = None,
) -> dict[str, Any]:
    """Import one quality audit and refresh aggregates without rewriting outcomes."""

    directory = Path(shadow_dir)
    dataset_path = Path(dataset)
    if not dataset_path.exists():
        raise ShadowDataQualityError(f"research Dataset not found: {dataset_path}")
    ledger_path = (
        Path(quality_ledger)
        if quality_ledger is not None
        else directory / "ml_shadow_data_quality_ledger.csv"
    )
    before = _protected_hashes(directory)
    ledger, import_result = import_quality_audit(audit_summary, ledger_path)
    outcomes_path = directory / "ml_shadow_outcomes.csv"
    outcomes = pd.read_csv(
        outcomes_path,
        encoding="utf-8-sig",
        low_memory=False,
    )
    dataset_frame = _read_research_dataset(dataset_path)
    summary = _summary(
        outcomes,
        str(directory / "ml_shadow_history.csv"),
        str(dataset_path),
        dataset_frame,
        ledger,
    )
    summary.update({
        "quality_ledger": str(ledger_path),
        "quality_audit_import_source": str(Path(audit_summary)),
        "research_only": True,
        "corrected_replay_included_in_formal_outcomes": False,
    })
    atomic_write_json(directory / "ml_shadow_outcome_summary.json", summary)
    after = _protected_hashes(directory)
    if before != after:
        raise ShadowDataQualityError(
            "quality import changed a protected Shadow history/outcome file"
        )
    return {
        **import_result,
        "quality_ledger": str(ledger_path),
        "outcome_summary": str(directory / "ml_shadow_outcome_summary.json"),
        "total_rows": summary["total_rows"],
        "evaluation_eligible_rows": summary["evaluation_eligible_rows"],
        "evaluation_excluded_rows": summary["evaluation_excluded_rows"],
        "excluded_batch_count": summary["excluded_batch_count"],
        "protected_artifacts_unchanged": True,
        "research_only": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import ML Shadow quality findings and refresh research aggregates"
    )
    parser.add_argument("--audit-summary", required=True)
    parser.add_argument("--shadow-dir", default="data/ml/shadow_mode")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--quality-ledger")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        result = import_and_refresh_quality_summary(
            audit_summary=args.audit_summary,
            shadow_dir=args.shadow_dir,
            dataset=args.dataset,
            quality_ledger=args.quality_ledger,
        )
    except ShadowDataQualityError as exc:
        parser.error(str(exc))
    print("ML Shadow Data Quality Ledger")
    print(f"ledger_rows: {result['ledger_row_count']}")
    print(f"appended_rows: {result['appended_record_count']}")
    print(f"evaluation_eligible_rows: {result['evaluation_eligible_rows']}")
    print(f"evaluation_excluded_rows: {result['evaluation_excluded_rows']}")
    print(f"excluded_batch_count: {result['excluded_batch_count']}")
    print(
        "protected_artifacts_unchanged: "
        f"{result['protected_artifacts_unchanged']}"
    )
    print(f"quality_ledger: {result['quality_ledger']}")
    print(f"outcome_summary: {result['outcome_summary']}")


if __name__ == "__main__":
    main()
