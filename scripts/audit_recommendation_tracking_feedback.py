from __future__ import annotations

import argparse
import json

from src.tracking.research_data_quality import (
    RecommendationFeedbackDataQuality,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only Tracking and Feedback dedup/data-quality audit"
    )
    parser.add_argument("--database", default="data/signals.sqlite")
    parser.add_argument("--data-quality-dir", default="data/data_quality")
    parser.add_argument(
        "--tracking-dir", default="data/recommendation_tracking"
    )
    parser.add_argument("--feedback-dir", default="data/feedback")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = RecommendationFeedbackDataQuality(args.database).run(
        data_quality_dir=args.data_quality_dir,
        tracking_dir=args.tracking_dir,
        feedback_dir=args.feedback_dir,
    )
    print(json.dumps({
        "raw_row_count": result["raw_row_count"],
        "dedup_row_count": result["dedup_row_count"],
        "duplicate_group_count": result["duplicate_group_count"],
        "database_unchanged": result["database_unchanged"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
