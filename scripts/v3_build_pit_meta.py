"""Assemble the independent sidecars, optionally using only verified archived inputs."""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


if __name__=="__main__":
    from src.v3.exam.pit_build import build
    cli=argparse.ArgumentParser()
    cli.add_argument("--offline",action="store_true",help="只使用本地存档并检查原件哈希")
    build(cli.parse_args().offline)
