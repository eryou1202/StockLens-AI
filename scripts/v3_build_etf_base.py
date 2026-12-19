"""Build or independently reconstruct the 14-ETF archive."""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=="__main__":
    from src.v3.etf.data import build
    cli=argparse.ArgumentParser(description="独立 ETF 证据归档")
    cli.add_argument("--offline",action="store_true",help="逐原件本地验签、重建并字节比对")
    build(cli.parse_args().offline)
