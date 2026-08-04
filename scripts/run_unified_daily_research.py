from __future__ import annotations

import argparse
import json

from src.workflows.unified_daily_research import (
    DEFAULT_INITIAL_REVIEW_ANCHOR_DATE,
    PROFILES,
    UnifiedDailyResearchWorkflow,
)


def _csv_list(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Orchestrate the existing StockLens research workflow."
    )
    parser.add_argument("--profile", choices=tuple(PROFILES), default="offline-research")
    parser.add_argument("--as-of")
    parser.add_argument("--stages", help="Comma-separated stage names.")
    parser.add_argument("--skip-stages", default="", help="Comma-separated stage names.")
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--output-dir",
        default="data/workflows/unified_daily_research",
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--initial-review-anchor-date",
        default=DEFAULT_INITIAL_REVIEW_ANCHOR_DATE,
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = UnifiedDailyResearchWorkflow(
        initial_review_anchor_date=args.initial_review_anchor_date,
    ).run(
        profile=args.profile,
        as_of=args.as_of,
        stages=_csv_list(args.stages),
        skip_stages=_csv_list(args.skip_stages) or (),
        dry_run=args.dry_run,
        resume=args.resume,
        output_dir=args.output_dir,
        continue_on_error=args.continue_on_error,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
