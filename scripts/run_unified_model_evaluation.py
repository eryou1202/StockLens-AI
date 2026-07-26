from __future__ import annotations

import argparse

from src.ml.unified_model_evaluation import (
    UnifiedEvaluationConfig,
    UnifiedModelEvaluator,
)
from src.ml.unified_evaluation_analysis import UnifiedEvaluationAnalyzer
from src.ml.unified_failure_diagnostics import (
    FailureDiagnosticsConfig,
    UnifiedFailureDiagnostics,
)
from src.ml.unified_frozen_replay import (
    FrozenCoefficientJulyReplay,
    FrozenCoefficientReplayConfig,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Research-only unified OOF model evaluation"
    )
    parser.add_argument(
        "--dataset",
        default="data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv",
    )
    parser.add_argument("--target", default="future_top30_5d")
    parser.add_argument("--output-dir", default="data/ml/evaluation")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--case-date")
    parser.add_argument(
        "--prediction-timing",
        choices=["after_close", "pre_open"],
        default="after_close",
    )
    parser.add_argument("--top-k", nargs="+", type=int, default=[10, 20, 50])
    parser.add_argument("--minimum-symbols", type=int, default=60)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--initial-train-end", default="2025-09-30")
    parser.add_argument("--min-train-samples", type=int, default=5000)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.0)
    parser.add_argument("--slippage-bps", type=float, default=10.0)
    parser.add_argument("--reuse-oof", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--shadow-history",
        default="data/ml/shadow_mode/ml_shadow_history.csv",
    )
    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help="Analyze existing OOF/Daily/Weekly files without model training.",
    )
    parser.add_argument(
        "--failure-diagnostics-only",
        action="store_true",
        help="Analyze existing OOF results for July failure causes without rebuilding OOF.",
    )
    parser.add_argument("--reference-full-start", default="2025-10-09")
    parser.add_argument("--reference-start", default="2026-04-01")
    parser.add_argument("--reference-end", default="2026-06-30")
    parser.add_argument("--failure-start", default="2026-07-01")
    parser.add_argument("--failure-end")
    parser.add_argument("--diagnostics-dir")
    parser.add_argument("--skip-coefficient-rebuild", action="store_true")
    parser.add_argument(
        "--frozen-coefficient-replay-only",
        action="store_true",
        help="Replay locked July raw features through the June and July fitted monthly pipelines.",
    )
    parser.add_argument("--reference-model-month", default="2026-06")
    parser.add_argument("--failure-model-month", default="2026-07")
    parser.add_argument("--replay-dir")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        exclusive_modes = sum(bool(value) for value in (
            args.analysis_only,
            args.failure_diagnostics_only,
            args.frozen_coefficient_replay_only,
        ))
        if exclusive_modes > 1:
            parser.error("analysis-only modes are mutually exclusive")
        if args.frozen_coefficient_replay_only:
            replay = FrozenCoefficientJulyReplay(FrozenCoefficientReplayConfig(
                failure_start=args.failure_start,
                failure_end=args.failure_end or "2026-07-20",
                reference_model_month=args.reference_model_month,
                failure_model_month=args.failure_model_month,
            ))
            result = replay.run_existing(
                args.dataset,
                args.output_dir,
                replay_dir=args.replay_dir,
            )
            print("StockLens Unified Model Evaluation v1.3 full monthly pipeline replay")
            print("frozen_coefficient_replay_only: true")
            print(f"models_rebuilt: {result['models_rebuilt']}")
            print(f"output_dir: {args.replay_dir or args.output_dir + '/failure_diagnostics/frozen_replay'}")
            print("full_oof_rebuilt: false")
            print("research_only: true")
            return
        if args.failure_diagnostics_only:
            diagnostics = UnifiedFailureDiagnostics(FailureDiagnosticsConfig(
                reference_full_start=args.reference_full_start,
                reference_start=args.reference_start,
                reference_end=args.reference_end,
                failure_start=args.failure_start,
                failure_end=args.failure_end,
            ))
            result = diagnostics.run_existing(
                args.dataset,
                args.output_dir,
                rebuild_coefficients=not args.skip_coefficient_rebuild,
                diagnostics_dir=args.diagnostics_dir,
            )
            print("StockLens Unified Model Evaluation v1.2 failure diagnostics")
            print("failure_diagnostics_only: true")
            print(f"coefficient_models_rebuilt: {result['coefficient_models_rebuilt']}")
            print(f"output_dir: {args.diagnostics_dir or args.output_dir + '/failure_diagnostics'}")
            print("full_oof_rebuilt: false")
            print("research_only: true")
            return
        if args.analysis_only:
            result = UnifiedEvaluationAnalyzer().analyze_existing(
                args.output_dir,
                args.shadow_history,
            )
            print("StockLens Unified Model Evaluation v1.1 analysis")
            print("analysis_only: true")
            print(f"output_dir: {args.output_dir}")
            print("research_only: true")
            print("formal_recommendation_enabled: false")
            return
        config = UnifiedEvaluationConfig(
            target=args.target,
            mode=args.mode,
            prediction_timing=args.prediction_timing,
            start_date=args.start_date,
            end_date=args.end_date,
            case_date=args.case_date,
            top_k=tuple(args.top_k),
            minimum_symbols=args.minimum_symbols,
            random_seed=args.random_seed,
            initial_train_end=args.initial_train_end,
            min_train_samples=args.min_train_samples,
            transaction_cost_bps=args.transaction_cost_bps,
            slippage_bps=args.slippage_bps,
        )
        result = UnifiedModelEvaluator(config).run(
            args.dataset,
            args.output_dir,
            reuse_oof=args.reuse_oof,
            overwrite=args.overwrite,
            shadow_history_path=args.shadow_history,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    print("StockLens Unified Model Evaluation v1.1")
    print(f"mode: {args.mode}")
    print(f"prediction_timing: {args.prediction_timing}")
    print(f"oof_dates: {result['oof_date_count']}")
    print(f"oof_rows: {result['oof_rows']}")
    print(f"daily_rows: {result['daily_rows']}")
    print(f"weekly_rows: {result['weekly_rows']}")
    print(f"output_dir: {args.output_dir}")
    print("research_only: true")
    print("formal_recommendation_enabled: false")


if __name__ == "__main__":
    main()
