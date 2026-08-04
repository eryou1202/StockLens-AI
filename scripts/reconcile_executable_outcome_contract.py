from __future__ import annotations

import argparse
import json

from src.ml.executable_outcome_reconciliation import (
    ExecutableOutcomeContractReconciler,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only reconciliation of stored and recomputed Executable "
            "Outcome contracts"
        )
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
        "--market-data",
        default=None,
        help=(
            "Local cache root. Omit to replay the repository's full "
            "deterministic source-priority contract."
        ),
    )
    parser.add_argument(
        "--baseline-oof",
        default="data/ml/evaluation/unified_oof_predictions.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="data/ml/label_diagnostics",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = ExecutableOutcomeContractReconciler().run(
        executable_outcomes_path=args.executable_outcomes,
        executable_metadata_path=args.executable_metadata,
        executable_audit_path=args.executable_audit,
        market_data_path=args.market_data,
        baseline_oof_path=args.baseline_oof,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
    summary = result["summary"]
    print(json.dumps({
        "parity_replay_status": summary["parity_replay_status"],
        "outcome_contract_parity": summary["outcome_contract_parity"],
        "stored_contract_replayable": summary["stored_contract"][
            "stored_contract_replayable"
        ],
        "market_data_hash_match": summary["market_contract"][
            "market_data_hash_match"
        ],
        "mismatch_row_count": summary["parity"]["mismatch_row_count"],
        "counterfactual_allowed": summary["counterfactual_allowed"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
