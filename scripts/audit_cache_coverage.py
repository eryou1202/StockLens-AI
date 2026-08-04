from __future__ import annotations

import argparse
import json

from src.data.cache_coverage import CacheCoverageAuditor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit local cache coverage contracts")
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--output",
        default="data/data_quality/cache_coverage_audit.json",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = CacheCoverageAuditor(args.data_root).write(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
