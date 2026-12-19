"""Isolated offline examination entry point."""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def route_list(raw):
    values=tuple(s.strip().upper() for s in raw.split(","))
    if len(set(values))!=len(values) or not set(values)<=set("ABCD"):
        raise argparse.ArgumentTypeError("路线应为 A,B,C,D 或其中不重复的子集")
    return values


def main():
    cli=argparse.ArgumentParser(description="StockLens v3 离线锦标赛")
    cli.add_argument("--dataset",choices=("pilot","full"),default="pilot")
    cli.add_argument("--smoke",action="store_true",help="仅接受 pilot，不计正式成绩")
    cli.add_argument("--routes",type=route_list,default="A,B,C,D",help="逗号分隔的路线，默认 A,B,C,D")
    cli.add_argument("--experiment",choices=("all","1","2","3","4","5"),default="all")
    cli.add_argument("--cap",type=float,choices=(.20,.25),default=.20)
    cli.add_argument("--gate",choices=("learn","fixed","off"),default="learn")
    cli.add_argument("action",nargs="?",choices=("run","certify","exp0"),default="run")
    cli.add_argument("--paired-caps",action="store_true",help="实验 3/5 同预测 20%% 与 25%%")
    cli.add_argument("--placebo",action="store_true",help="实验 3/5 各路线 20 万 E2 的 200 次条件替换")
    cli.add_argument("--swap-cost-gate",action="store_true",help="只跑 pilot 的 1.5 万与 5 万 E2 成本对照")
    cli.add_argument("--swap-cost-multiple",type=float,default=2.,help="换仓摩擦安全倍数")
    cli.add_argument("--pit-meta-dir",help="仅只读挂载 data/v3_research/pit_meta，另存凭证与战报")
    cli.add_argument("--cashflow-defense",action="store_true",help="仅 A 防御桶应用 PIT 经营现金流筛选")
    cli.add_argument("--pit-financials-dir",help="已核验的 data/v3_research/pit_financials")
    args=cli.parse_args()
    if args.cashflow_defense:
        if not (args.pit_financials_dir and args.pit_meta_dir and args.action=="run") or args.swap_cost_gate:
            cli.error("现金流实验要求同时挂载 PIT 行业和财报，仅适用于主锦标赛")
        from src.v3.exam.financial_sources import directory as financial_directory
        financial_directory(args.pit_financials_dir)
    elif args.pit_financials_dir is not None:
        cli.error("挂载财报需要 --cashflow-defense")
    else:
        del args.cashflow_defense,args.pit_financials_dir
    meta=args.pit_meta_dir
    if meta is None:
        del args.pit_meta_dir
    else:
        from src.v3.exam.pit import directory
        if not meta or args.action=="exp0" or args.swap_cost_gate:
            cli.error("PIT 仅适用于资格检查与锦标赛")
        directory(meta)
    enabled=vars(args).pop("swap_cost_gate")
    multiple=vars(args).pop("swap_cost_multiple")
    if enabled:
        import math
        if (args.dataset!="pilot" or args.action!="run" or args.placebo or args.paired_caps
                or args.gate!="learn" or args.cap!=.2 or args.experiment!="all"
                or not math.isfinite(multiple) or multiple<=0):
            cli.error("小资金实验仅允许 pilot 默认主线和正数倍数，不与其他实验叠加")
        from src.v3.exam.small_capital import experiment
        experiment("pilot",args.routes,multiple)
        return
    if multiple!=2.:
        cli.error("安全倍数仅用于 --swap-cost-gate")
    if args.action=="exp0":
        from src.v3.exam.tournament import experiment_zero
        experiment_zero()
        return
    if args.action=="certify":
        from src.v3.exam.certify import consume
        from src.v3.exam.data import load,BASE
        c=consume(load(args.dataset),issue=True,pit_meta_dir=meta)
        print((directory(meta) if meta else BASE)/"qualification"/(args.dataset+".json"),c["status"],c["research_blockers"])
        if args.dataset=="full" and c["research_blockers"]:
            raise SystemExit(2)
        return
    if args.paired_caps and args.cap!=.20:
        cli.error("成对模式以 20% 为主线")
    if (args.paired_caps or args.placebo) and args.experiment not in ("all","3","5"):
        cli.error("成对和安慰剂仅适用于实验 3 / 5")
    if args.smoke and args.dataset!="pilot":
        cli.error("冒烟只允许 pilot")
    from src.v3.exam.tournament import run
    run(args)


if __name__=="__main__":
    main()
