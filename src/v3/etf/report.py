"""Versioned benchmark summary, with underlying cash and position paths."""
import gzip

from .sources import ROOT,encode,safe,sha,write
from .data import load
from .benchmarks import LINES,CAPITALS,simulate,summary,verify_prefix


def report(result):
    args=result["settings"]
    out=["# ETF 独立防御基准 · 历史回放","",
        f"{result['first']} 至 {result['last']}，{result['sessions']} 个交易日。分红在除息日记应收，到账日才可再用。拆并按公告比例换份额。",
        f"单边佣金 {args['ppm']/100:.2f} 个基点，最低 {args['minimum']/100:.2f} 元，单边滑点 {args['slip']} 个基点，印花税与过户费均为零。"
        +("统一按 T+1 限卖。" if args["strict"] else "采用各基金回转规则。"),
        "所有估计基于封存日线。首个交易日收盘生成目标，下一交易日按开盘原价加减滑点撮合。买入一手 100 份。卖款不在同次开盘使用，发生卖出计划时，允许下一收盘重新核对一次原计划买入项。","",
        "## 三条基准","",
        "- B0_CASH_BOND 每季复核，银华日利、五年国债、十年国债等分。每档不够一手时依次减少长债、短债，仍不够则保留现金。",
        "- B1_ALL_WEATHER 每季复核，境内股票、利率与现金、黄金、跨境各占 25%。股票与跨境分别在当时可交易品种内等权。利率桶沿用 B0 取整，桶内预算不足一手时留现。",
        "- B2_MOM_VOL_ROTATION 每月复核，非债类按过去 126 个交易日总回报取正动量前三。每缺一席转 1/3 给 B0，风险部分按过去 20 日收益波动率倒数分配。预热不足不参与。"
        +("开启成本门槛。正动量标的之间换仓，历史动量差乘共同名义金额须超过估算双边摩擦的两倍。它是筛选规则，不能当成预期收益。" if args["gate"] else "换仓成本门槛关闭。"),
        "","## 全期结果","",
        "|基准|本金|累计收益|年化|最大回撤|夏普|卡玛|佣金元|滑点元|资金利用率|勾稽差额分|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def ratio(v):
        return f"{v:.2f}" if v is not None else "—"
    for key,x in result["groups"].items():
        out.append(f"|{key[:2]}|{x['initial_yuan']:,}|{x['total_return']:.2%}|{x['cagr']:.2%}|{x['max_drawdown']:.2%}|"
                   f"{ratio(x['sharpe'])}|{ratio(x['calmar'])}|{x['commission_yuan']:,.2f}|{x['slippage_yuan']:,.2f}|"
                   f"{x['utilization']:.2%}|{x['ledger_error_fen']}|")
    years=list(next(iter(result["groups"].values()))["years"])
    out+=["","## 各年收益","", "|基准|本金|"+"|".join(years)+"|","|---|---:|"+"---:|"*len(years)]
    for key,x in result["groups"].items():
        out.append(f"|{key[:2]}|{x['initial_yuan']:,}|"+"|".join(f"{x['years'][d]:.2%}" for d in years)+"|")
    out+=["","## 核验与局限","",
          f"逐笔核对费用、资金、份额和应收，累计 {result['checked_days']:,} 个组合交易日。每组在 {'、'.join(result['cuts'])} 截断重跑，信号、成交及逐日账均一致。",
          "年化按 252 日复合，日收益总体标准差计算夏普，现金利率取零。卡玛为年化除以最大回撤。资金利用率为日均持仓市值占净资产比例。期末按收盘市值估算，不强制清仓。2026 年截至 12 月 17 日。",
          *["- "+r for r in result["risks"]],"",
          "明细位于 ledgers 下，每组包含逐日资金与持仓、成交、公司行动及收盘意向。明细金额以分计，报价以厘计。仅供模拟研究。"]
    return "\n".join(out)+"\n"


def run(ppm=300,minimum=500,slip=10,strict=True,gate=False):
    settings=dict(ppm=ppm,minimum=minimum,slip=slip,strict=strict,gate=gate)
    market,meta=load()
    dest=ROOT if settings==dict(ppm=300,minimum=500,slip=10,strict=True,gate=False) else ROOT/"variants"/sha(encode(settings))[:16]
    result=dict(settings=settings,manifest_sha256=sha(safe(ROOT/"etf_manifest.json").read_bytes()),
                first=min(market),last=max(market),sessions=len(market),groups={},checked_days=0,
                risks=["未获得历史 IOPV，跨境净值时差、汇率、申购限制及溢价收缩可能造成额外损失。",
                       "缺价与零量日不成交。开盘封板拒绝相应方向，按日线估算无法重现盘中停牌、排队、盘口深度或实际成交。",
                       "低本金可能买不起一手债券 ETF。静态标的有事后选择偏差，黄金、国债及货币 ETF 也可能亏损。"])
    for line in LINES:
        for capital in CAPITALS:
            book=simulate(market,meta,line,capital,**settings)
            result["cuts"]=verify_prefix(market,meta,line,capital,book,**settings)
            key=f"{line}_{capital}"
            item=summary(book,capital)
            payload=gzip.compress(encode(dict(daily=book.history,actions=book.actions,
                signals=book.signals,trades=book.trades)),mtime=0)
            write(dest/"ledgers"/(key+".json.gz"),payload)
            result["groups"][key]=dict(**item,ledger_sha256=sha(payload),truncation_passed=True)
            result["checked_days"]+=item["sessions"]
    write(dest/"etf_backtest_report.md",report(result).encode())
    write(dest/"etf_backtest_summary.json",encode(result))
    print(dest,result["checked_days"],"组合日，误差 0 分")
    return result
