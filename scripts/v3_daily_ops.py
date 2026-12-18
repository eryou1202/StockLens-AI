"""Offline 15:30 close review. This entry point has no clock trigger or execution channel."""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from jsonschema import ValidationError
from src.v3.daily_ops.engine import plan
from src.v3.daily_ops.report import export,read_book


def main():
    cli=argparse.ArgumentParser(description="15:30 日终决策干跑，仅供人工复核")
    cli.add_argument("--dataset",choices=["pilot"],default="pilot")
    cli.add_argument("--pit-meta-dir",default="data/v3_research/pit_meta")
    cli.add_argument("--route",choices=list("ABCD"),required=True)
    cli.add_argument("--capital",type=int,choices=[15000,50000,150000],required=True)
    cli.add_argument("--exec-rule",choices=["E0","E1","E2"],required=True)
    cli.add_argument("--portfolio",required=True,help="data/v3_research/daily_ops 下的账本 JSON")
    cli.add_argument("--as-of",required=True,help="收盘日 YYYY-MM-DD")
    cli.add_argument("--swap-cost-gate",action="store_true",help="仅 E2，自愿换仓需覆盖两倍摩擦")
    args=cli.parse_args()
    try:
        v=plan(read_book(args.portfolio),args.route,args.exec_rule,args.capital,
               args.as_of,args.pit_meta_dir,args.swap_cost_gate)
        folder=export(v)
    except ValidationError as e:
        cli.error(f"契约校验失败 {e.json_path} {e.message}")
    except (OSError,ValueError) as e:
        cli.error(str(e))
    print(v["as_of_date"],"→",v["next_trade_date"],v["action_summary"],v["message"])
    print(folder)


if __name__=="__main__":
    main()
