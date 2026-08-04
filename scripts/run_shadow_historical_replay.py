from __future__ import annotations

import argparse
import json

from src.ml.shadow_historical_replay import ShadowHistoricalReplayRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an isolated, offline historical replay from existing OOF."
    )
    parser.add_argument(
        "--oof",
        default="data/ml/evaluation/unified_oof_predictions.csv",
    )
    parser.add_argument(
        "--metadata",
        default="data/ml/evaluation/unified_model_evaluation_metadata.json",
    )
    parser.add_argument("--model-name", default="Baseline Logistic")
    parser.add_argument("--model-version", default="unified_baseline_v1")
    parser.add_argument(
        "--output-dir",
        default="data/ml/shadow_mode/historical_replay",
    )
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = ShadowHistoricalReplayRunner().run(
        oof_path=args.oof,
        metadata_path=args.metadata,
        model_name=args.model_name,
        model_version=args.model_version,
        output_dir=args.output_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        top_k=args.top_k,
        mode=args.mode,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
