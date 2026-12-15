from __future__ import annotations

import argparse
import json

from src.ml.post_july_independent_refresh import (
    DEFAULT_CACHE_DIR,
    DEFAULT_EXECUTABLE_DIR,
    DEFAULT_FROZEN_DATASET,
    DEFAULT_FROZEN_METADATA,
    DEFAULT_FROZEN_OOF,
    DEFAULT_FROZEN_SUMMARY,
    DEFAULT_TARGET_DATE,
    DEFAULT_WORKING_DATASET,
    PostJulyIndependentRefresh,
    PostJulyIndependentRefreshConfig,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Research-only versioned extension of the frozen July 2026 "
            "Baseline; it never rewrites frozen artifacts."
        )
    )
    parser.add_argument("--mode", choices=("execute",), default="execute")
    parser.add_argument("--target-date", required=True)
    parser.add_argument("--working-dataset", required=True)
    parser.add_argument("--frozen-dataset", default=DEFAULT_FROZEN_DATASET)
    parser.add_argument("--frozen-oof", default=DEFAULT_FROZEN_OOF)
    parser.add_argument("--frozen-metadata", default=DEFAULT_FROZEN_METADATA)
    parser.add_argument("--frozen-summary", default=DEFAULT_FROZEN_SUMMARY)
    parser.add_argument(
        "--executable-contract-dir", default=DEFAULT_EXECUTABLE_DIR
    )
    parser.add_argument("--canonical-cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--output-dir",
        help=(
            "Optional empty versioned output directory. Default is "
            "data/ml/post_july_refresh/YYYYMMDD. Existing output is never "
            "overwritten."
        ),
    )
    return parser


def execute(args: argparse.Namespace) -> dict:
    if args.mode != "execute":
        raise ValueError("Post-July Independent Refresh supports mode=execute only")
    return PostJulyIndependentRefresh(PostJulyIndependentRefreshConfig(
        target_date=args.target_date,
        working_dataset_path=args.working_dataset,
        frozen_dataset_path=args.frozen_dataset,
        frozen_oof_path=args.frozen_oof,
        frozen_metadata_path=args.frozen_metadata,
        frozen_summary_path=args.frozen_summary,
        executable_contract_dir=args.executable_contract_dir,
        canonical_cache_dir=args.canonical_cache_dir,
        output_dir=args.output_dir,
    )).run()


def summary_payload(result: dict) -> dict:
    """Keep the terminal report aligned with the frozen-reference summary."""
    summary = result["summary"]
    return {
        "checkpoint_status": summary["checkpoint_status"],
        "mature_5d_date_count": summary["mature_5d_date_count"],
        "formal_stability_decision_allowed": summary[
            "formal_stability_decision_allowed"
        ],
        "frozen_oof_integrity_passed": summary[
            "frozen_oof_integrity_passed"
        ],
        "historical_training_input_parity_passed": summary[
            "historical_training_input_parity_passed"
        ],
        "executable_contract_a_static_integrity_passed": summary[
            "executable_contract_a_static_integrity_passed"
        ],
        "output_dir": str(result["paths"]["summary"].parent),
    }


def main() -> None:
    args = build_parser().parse_args()
    result = execute(args)
    print(json.dumps(summary_payload(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
