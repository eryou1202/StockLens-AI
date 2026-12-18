"""Read-only exchange snapshots, independent of collectors and research bars."""
import argparse
from datetime import date
from pathlib import Path
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from src.v3.exam.reference_builder import build
from src.v3.exam.reference_sources import Archive,HOME,ROOT


def main():
    parser=argparse.ArgumentParser(description="构建沪深独立日历及在籍证据")
    parser.add_argument("--start",type=date.fromisoformat,default="2018-01-01")
    parser.add_argument("--end",type=date.fromisoformat,default="2026-12-17")
    parser.add_argument("--out",type=Path,default=ROOT/"reference.json")
    parser.add_argument("--offline",type=date.fromisoformat,metavar="YYYY-MM-DD",help="仅重放指定归档，不联网")
    args=parser.parse_args()
    archive=Archive(args.offline.isoformat() if args.offline else None,offline=bool(args.offline))
    proof=build(archive,args.start.isoformat(),args.end.isoformat(),HOME/args.out)
    print(HOME/args.out)
    print({k:v for k,v in proof.items() if k!="receipts"})


if __name__=="__main__":
    main()
