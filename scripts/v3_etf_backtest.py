"""Offline three-line ETF benchmark runner."""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=="__main__":
    from src.v3.etf.report import run
    parser=argparse.ArgumentParser(description="ETF 独立模拟，所有成本选项均以单边计")
    parser.add_argument("--commission-ppm",type=int,default=300,help="百万分之几，默认 300")
    parser.add_argument("--minimum-fen",type=int,default=500,help="最低佣金，分，可取 0")
    parser.add_argument("--slippage-bps",type=int,default=10)
    parser.add_argument("--native-settlement",action="store_true",help="按标的区分回转规则")
    parser.add_argument("--swap-cost-gate",action="store_true",help="启用 B2 相对换仓成本门槛")
    args=parser.parse_args()
    run(args.commission_ppm,args.minimum_fen,args.slippage_bps,
        not args.native_settlement,args.swap_cost_gate)
