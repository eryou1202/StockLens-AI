from __future__ import annotations

import argparse
import json

from src.ml.executable_label_diagnostics import (
    ExecutableLabelDiagnostics,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose close-to-close versus executable labels and "
            "post-entry return paths using local artifacts only"
        )
    )
    parser.add_argument(
        "--dataset",
        default=(
            "data/ml/"
            "ml_research_dataset_liquid500_context_relative_daily_latest.csv"
        ),
    )
    parser.add_argument(
        "--baseline-oof",
        default="data/ml/evaluation/unified_oof_predictions.csv",
    )
    parser.add_argument(
        "--executable-outcomes",
        default=(
            "data/ml/executable_evaluation/"
            "executable_symbol_outcomes.csv"
        ),
    )
    parser.add_argument(
        "--executable-metadata",
        default=(
            "data/ml/executable_evaluation/"
            "executable_evaluation_metadata.json"
        ),
    )
    parser.add_argument(
        "--executable-audit",
        default=(
            "data/ml/executable_evaluation/executable_data_audit.json"
        ),
    )
    parser.add_argument(
        "--executable-contract-manifest",
        help=(
            "Required for formal diagnostics. Omit only for legacy "
            "--parity-only audit."
        ),
    )
    parser.add_argument(
        "--market-data",
        default=None,
        help=(
            "Override local market roots. Formal replay otherwise uses "
            "the frozen metadata source-root contract."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="data/ml/label_diagnostics",
    )
    parser.add_argument(
        "--parity-only",
        action="store_true",
        help="Only compare stored outcomes with a canonical in-memory recomputation",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    diagnostics = ExecutableLabelDiagnostics()
    if args.parity_only:
        report = diagnostics.check_outcome_parity(
            baseline_oof_path=args.baseline_oof,
            executable_outcomes_path=args.executable_outcomes,
            executable_metadata_path=args.executable_metadata,
            executable_audit_path=args.executable_audit,
            executable_contract_manifest_path=(
                args.executable_contract_manifest
            ),
            market_data_path=args.market_data,
            output_path=(
                f"{args.output_dir}/executable_outcome_parity.json"
            ),
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["outcome_contract_parity"] != "passed":
            raise SystemExit(2)
        return
    result = diagnostics.run(
        dataset_path=args.dataset,
        baseline_oof_path=args.baseline_oof,
        executable_outcomes_path=args.executable_outcomes,
        executable_metadata_path=args.executable_metadata,
        executable_audit_path=args.executable_audit,
        executable_contract_manifest_path=(
            args.executable_contract_manifest
        ),
        market_data_path=args.market_data,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
    summary = result["alignment_summary"]
    path = result["path_summary"]
    print(json.dumps({
        "label_alignment_status": summary["label_alignment_status"],
        "failure_path_status": summary["failure_path_status"],
        "next_research_direction": summary["next_research_direction"],
        "eligible_label_row_count": summary["eligible_label_row_count"],
        "diagnostic_july_mature_5d_date_count": path[
            "diagnostic_july_mature_5d_date_count"
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
