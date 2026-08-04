from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.ml.nonlinear_candidate_failure_diagnostics import (
    NonlinearCandidateFailureDiagnostics,
)


DEFAULT_BASELINE_OOF = "data/ml/evaluation/unified_oof_predictions.csv"
DEFAULT_CANDIDATE_DIR = "data/ml/challengers/nonlinear_same_target_v1"
DEFAULT_EXECUTABLE_DIR = (
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a"
)
DEFAULT_OUTPUT = "data/ml/diagnostics/nonlinear_candidate_failure_v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only Nonlinear Candidate Failure Diagnostics v1"
    )
    parser.add_argument("--baseline-oof", default=DEFAULT_BASELINE_OOF)
    parser.add_argument("--candidate-dir", default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--executable-dir", default=DEFAULT_EXECUTABLE_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    return parser


def execute(args: argparse.Namespace) -> dict:
    return NonlinearCandidateFailureDiagnostics().run(
        baseline_oof_path=args.baseline_oof,
        candidate_dir=args.candidate_dir,
        executable_dir=args.executable_dir,
        output_dir=args.output_dir,
    )


def main() -> None:
    args = build_parser().parse_args()
    result = execute(args)
    summary = result["summary"]
    print(json.dumps({
        "diagnostic_version": summary["diagnostic_version"],
        "diagnostic_status": summary["diagnostic_status"],
        "decision_status": summary["decision_status"],
        "candidate_status": summary["candidate_status"],
        "retraining_performed": summary["retraining_performed"],
        "output_dir": str(Path(args.output_dir)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
