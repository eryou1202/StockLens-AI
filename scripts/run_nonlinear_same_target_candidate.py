from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.ml.nonlinear_same_target_candidate import (
    NonlinearCandidateConfig,
    NonlinearSameTargetCandidate,
)


DEFAULT_DATASET = (
    "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv"
)
DEFAULT_BASELINE_OOF = "data/ml/evaluation/unified_oof_predictions.csv"
DEFAULT_EXECUTABLE_DIR = (
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a"
)
DEFAULT_EXECUTABLE_OUTCOMES = (
    f"{DEFAULT_EXECUTABLE_DIR}/executable_symbol_outcomes.csv"
)
DEFAULT_EXECUTABLE_METADATA = (
    f"{DEFAULT_EXECUTABLE_DIR}/executable_evaluation_metadata.json"
)
DEFAULT_EXECUTABLE_AUDIT = (
    f"{DEFAULT_EXECUTABLE_DIR}/executable_data_audit.json"
)
DEFAULT_EXECUTABLE_CONTRACT_MANIFEST = (
    f"{DEFAULT_EXECUTABLE_DIR}/executable_contract_manifest.json"
)
DEFAULT_OUTPUT = "data/ml/challengers/nonlinear_same_target_v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Research-only Nonlinear Same-Target Candidate v1.0"
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--baseline-oof", default=DEFAULT_BASELINE_OOF)
    parser.add_argument(
        "--executable-outcomes",
        default=DEFAULT_EXECUTABLE_OUTCOMES,
    )
    parser.add_argument(
        "--executable-metadata",
        default=DEFAULT_EXECUTABLE_METADATA,
    )
    parser.add_argument(
        "--executable-audit",
        default=DEFAULT_EXECUTABLE_AUDIT,
    )
    parser.add_argument(
        "--executable-contract-manifest",
        default=DEFAULT_EXECUTABLE_CONTRACT_MANIFEST,
        help="Frozen Executable Outcome contract manifest; no bypass exists",
    )
    parser.add_argument(
        "--market-data",
        help="Optional local market override; omit to replay frozen sources",
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument(
        "--smoke-date-count",
        type=int,
        choices=[2, 3],
        default=3,
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def execute(args: argparse.Namespace) -> dict:
    baseline_oof = Path(args.baseline_oof)
    service = NonlinearSameTargetCandidate(NonlinearCandidateConfig(
        mode=args.mode,
        start_date=args.start_date,
        end_date=args.end_date,
        smoke_date_count=args.smoke_date_count,
    ))
    return service.run(
        dataset_path=args.dataset,
        baseline_oof_path=baseline_oof,
        baseline_metadata_path=baseline_oof.with_name(
            "unified_model_evaluation_metadata.json"
        ),
        baseline_summary_path=baseline_oof.with_name(
            "unified_model_evaluation_summary.json"
        ),
        executable_outcomes_path=args.executable_outcomes,
        executable_metadata_path=args.executable_metadata,
        executable_audit_path=args.executable_audit,
        executable_contract_manifest_path=(
            args.executable_contract_manifest
        ),
        market_data_path=args.market_data,
        output_dir=args.output_dir,
        overwrite=bool(args.overwrite),
    )


def main() -> None:
    args = build_parser().parse_args()
    result = execute(args)
    summary = result["summary"]
    print(json.dumps({
        "candidate_version": summary["candidate_version"],
        "evaluation_mode": summary["evaluation_mode"],
        "evaluation_status": summary["evaluation_status"],
        "outcome_contract_parity": summary[
            "outcome_contract_parity"
        ]["outcome_contract_parity"],
        "candidate_status": summary["candidate_status"],
        "output_dir": str(Path(args.output_dir)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
