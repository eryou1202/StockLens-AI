"""Incremental statement snapshots for the explicitly selected universe."""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    cli=argparse.ArgumentParser(description="PIT 财报归档，自动跳过已验签的分片")
    cli.add_argument("--dataset",choices=("pilot","full"),default="pilot")
    cli.add_argument("--offline",action="store_true",help="禁止联网，从原件重建并校验")
    args=cli.parse_args()
    from src.v3.exam.financial_build import build
    build(args.dataset,args.offline)


if __name__=="__main__":
    main()
