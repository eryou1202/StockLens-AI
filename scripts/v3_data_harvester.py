"""Only historical research data. The full command is explicitly opt-in."""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.v3.harvest import ROOT, Store, exclusive, run, safe


def main():
    p = argparse.ArgumentParser(description="StockLens v3 研究数据采集")
    subs = p.add_subparsers(dest="command", required=True)
    for name in ("pilot","full"):
        subs.add_parser(name).add_argument("--resume",action="store_true")
    for name in ("audit","status"):
        subs.add_parser(name).add_argument("--dataset",choices=["pilot","full"],default="pilot")
    args = p.parse_args()
    mode = getattr(args,"dataset",args.command)
    folder = safe(ROOT/mode)
    if args.command in ("status","audit") and not (folder/"state.sqlite").is_file():
        p.error("数据集尚未建立")
    if args.command == "status":
        store = Store(folder)
        print(mode, store.summary())
        store.db.close()
        return
    with exclusive(folder):
        store = Store(folder)
        try:
            if args.command != "audit":
                run(store,mode,args.resume)
            from src.v3.audit import audit
            audit(store,mode)
        finally:
            store.db.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已保留断点，请用 --resume 恢复")
        sys.exit(130)
