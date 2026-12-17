"""Research only. The lockbox action can be started once."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.v2.alpha_engine.pipeline import infer, lockbox, train


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("dev-cv", help="expanding DEV validation and immutable freeze")
    commands.add_parser("lockbox-test", help="one-shot replay with the frozen model")
    signal = commands.add_parser("infer", help="after-close candidate scores")
    signal.add_argument("--date", required=True)
    args = parser.parse_args(argv)
    if args.command == "infer":
        result = infer(args.date)
    elif args.command == "dev-cv":
        result = train()
    else:
        result = lockbox()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
