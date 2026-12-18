"""Offline migrate/audit and explicit online sync for StockLens v2."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.v2.data_hub.audit import audit
from src.v2.data_hub.fetcher import sync
from src.v2.data_hub.migration import migrate
from src.v2.data_hub.parquet_store import ROOT


@contextmanager
def exclusive_writer():
    """OS releases this lock even if a sync is interrupted."""
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".writer.lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    old = actions.add_parser("migrate", help="import only legacy qfq caches")
    actions.add_parser("audit", help="inspect both partitions without network access")
    online = actions.add_parser("sync", help="online BaoStock update")
    online.add_argument("--start-date", default="2025-10-20")
    online.add_argument("--end-date", required=True)
    online.add_argument("--timeout", type=float, default=30, help="seconds per request")
    online.add_argument("--basic-timeout", type=float, default=240)
    online.add_argument("--basic-retries", type=int, default=1)
    online.add_argument("--skip-basic-refresh", action="store_true")
    online.add_argument("--retry-only", action="store_true", help="request only failed symbols")
    online.add_argument("--workers", type=int, default=1, help="BaoStock is always single-worker")
    online.add_argument("--retry-isolated", action="store_true", dest="retry",
                        help="retry quarantined symbols, never delisted ones")
    for command in (old, online):
        command.add_argument("--revision", metavar="VERSION",
                             help="explicitly replace conflicting history and archive originals")
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    if action == "audit":
        result = audit()
    else:
        with exclusive_writer():
            result = {"sync": sync, "migrate": migrate}[action](**args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if action == "sync" and result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
