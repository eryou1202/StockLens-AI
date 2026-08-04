from __future__ import annotations

import argparse
import json

from src.ml.challenger_archive import archive_regime_interaction


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Archive the rejected Regime-Interaction v1 research result"
    )
    parser.add_argument(
        "--directory",
        default="data/ml/challengers/regime_interaction",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = archive_regime_interaction(args.directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
