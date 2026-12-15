from __future__ import annotations

import argparse
from pathlib import Path

from src.ml.shadow_feature_drift_audit import (
    ShadowFeatureDriftAuditConfig,
    ShadowFeatureDriftAuditError,
    ShadowFeatureDriftImpactAudit,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit historical feature drift impact on frozen ML Shadow batches"
    )
    parser.add_argument(
        "--frozen-dataset",
        default="data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv",
    )
    parser.add_argument(
        "--baseline-oof",
        default="data/ml/evaluation/unified_oof_predictions.csv",
    )
    parser.add_argument(
        "--dataset-20260811",
        default=(
            "data/ml/daily_refresh/"
            "ml_research_dataset_liquid500_context_relative_daily_20260811.csv"
        ),
    )
    parser.add_argument(
        "--dataset-20260814",
        default=(
            "data/ml/daily_refresh/"
            "ml_research_dataset_liquid500_context_relative_daily_20260814.csv"
        ),
    )
    parser.add_argument("--shadow-dir", default="data/ml/shadow_mode")
    parser.add_argument(
        "--output-dir",
        default=(
            "data/ml/shadow_mode/audits/"
            "historical_feature_drift_20260816"
        ),
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = ShadowFeatureDriftAuditConfig(
        frozen_dataset=Path(args.frozen_dataset),
        baseline_oof=Path(args.baseline_oof),
        dataset_by_date={
            "2026-08-11": Path(args.dataset_20260811),
            "2026-08-14": Path(args.dataset_20260814),
        },
        shadow_dir=Path(args.shadow_dir),
        output_dir=Path(args.output_dir),
    )
    try:
        summary = ShadowFeatureDriftImpactAudit(config).run()
    except ShadowFeatureDriftAuditError as exc:
        parser.error(str(exc))
    print("ML Shadow Historical Feature Drift Impact Audit")
    print(f"impact_status: {summary['impact_status']}")
    print(f"audit_completed: {summary['audit_completed']}")
    for result in summary["date_results"]:
        print(
            f"{result['prediction_date']}: "
            f"top20_jaccard={result['top20_jaccard']:.6f}, "
            f"max_rank_change={result['max_rank_change']}, "
            f"impact={result['impact_status']}"
        )
    print(
        "protected_artifacts_unchanged: "
        f"{summary['protected_artifacts_unchanged']}"
    )
    print(f"output_dir: {args.output_dir}")


if __name__ == "__main__":
    main()
