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
    fix=subs.add_parser("repair",help="仅补缺失证据，自动续传并审计")
    fix.add_argument("--dataset",choices=["full"],required=True)
    fix.add_argument("--repair-indices",action="store_true")
    fix.add_argument("--repair-partial",action="store_true")
    fix.add_argument("--limit",type=int,help="按任务号限制股票试补片数")
    fix.add_argument("--defer-audit",action="store_true", help="暂缓重建，须另跑 audit 后才能使用")
    args = p.parse_args()
    if args.command=="repair" and (not (args.repair_indices or args.repair_partial)
                                   or args.limit is not None and args.limit<1):
        p.error("请指定修复类型，试补片数须为正数")
    mode = getattr(args,"dataset",args.command)
    folder = safe(ROOT/mode)
    if args.command in ("status","audit","repair") and not (folder/"state.sqlite").is_file():
        p.error("数据集尚未建立")
    if args.command == "status":
        store = Store(folder)
        print(mode, store.summary())
        store.db.close()
        return
    with exclusive(folder):
        store = Store(folder)
        try:
            if args.command=="repair":
                from src.v3.repair import repair
                repair(store,args.repair_indices,args.repair_partial,args.limit)
                if args.defer_audit:
                    print("待执行 audit，当前不得使用旧报告")
                    return
            elif args.command != "audit":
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
