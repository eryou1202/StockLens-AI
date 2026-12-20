"""Create the annotated tables from the immutable diagnostic results."""
from collections import Counter
import sys
from .protocol import read,folder,digest


def pct(v):
    return f"{v:.2%}"


def publish(path):
    summary=read(path/"summary.json")
    ic=read(path/"signal_attribution.json")
    if digest(path/"signal_attribution.json")!=summary["signal"]:
        raise ValueError("信号审计变化")
    cases=summary["cells"]
    for key,r in cases.items():
        records=read(path/(key+".json"))
        trials=records["paths"]
        if len(trials)!=200 or [t["seed"] for t in trials]!=list(range(310000,310200)):
            raise ValueError("种子不符")
        if records["main"]!=r["main"] or any(x["ledger_error_fen"] for x in [r["main"]]+trials):
            raise ArithmeticError(key)
    text=["# B 纯排序与 20 日持有期 · 预注册诊断",
          "", "**研究判断：保留排序假设，暂缓策略晋级。** 冻结样本存在上游分片前视。四组在两个区间的随机检验均未通过有效性检查，不能声称有已验证的个股 Alpha。保持原样本与原参数，以下均为描述性证据。",
          "",f"快照 `{summary['protocol']['snapshot']}`。预注册 SHA-256 为 `{digest(path/'registration.json')}`。详见 [预注册方案](registration.json)、[信号审计](signal_attribution.json)、[结果](summary.json)、[安慰剂审计](placebo_audit.json)。",
          "", "## 1. 先行排雷",
          "- **发现上游前视。** src/v3/audit.py 第 57–61 行检查整个分片的无价事件，因子从该片开头即失效。对 162 条原始事件逐片截断，在相同上年尾状态下，139 个分片的 10,756 行早期因子因后来的事件而改变。只替换这些行、其余条件固定时，估计有 3,134 个股日可改变准入。该计数不含连锁重训和截面排名变化。行业、ST 等凭证和原始分片未改动。详见 [截断证据](prefix.json)。",
          "- **预测与训练时钟。** B 的六项输入为滞后趋势、下行波动、距区间高点、换手稳定性、非流动性和短期反转，均截至 T 收盘。合格掩码使用当日风险警示、退出限制、停牌、20 日日均额及历史长度。训练仅纳入信号日早于 S−21 且成熟日加 5 严格早于 S 的样本。原档每日只存前 64 名，用冻结 Panel 重放，在 2,114 个信号日逐一核对排名、分值和拟合状态。1,919 个可评日的 RankIC 逐日复现。未发现模型自身错移一步，不能据此排除上游信息污染。",
          "- **开盘与标签。** T+1 原始开盘进，T+21 开盘起找可卖日，停牌及跌停推迟，退市按原标签零回收。独立重建 20 日净标签逐值一致。标签按比率扣费和双边滑点，无同收盘成交。标签不含实际最低佣金、整手和剩余现金。主账沿用真实分账撮合，未决退市冻结，和标签零回收假设存在差异。",
          "- **分母。** 次日可买状态只用于标签及事后评价，未用于改排。在拟合期 Top-6 的 11,514 个席位中，44 个未进入原可观察收益分母，Top-10 有 75 个。原 Top-6 相对中位数为 +2.17%，把拒单留现金、保留原分母后约 +2.16%。2021-11-29 选中的 300237.SZ 在次日开盘 2.60 元，前收 2.50 元，标签浮点加滑点超过 4% 上限，账本取整至分后允许，样本中发现一处此类差异。未补位。",
          "", "## 2. 对排序优势的拆解",
          "拟合期从 2018-11-14 至 2026-12-17，1,964 个组合日。共同期沿用已冻结的四个成熟段，共 839 日，每段现金重启，组合收益连乘，信号评价要求整个标签批次已在段内成熟。统计每日等权。行业未知保留在原始截面，单列覆盖后从行业归因中剔除。",
          "", "|区间|原始 IC / 正日|行业已知 IC|板块×行业×成交额残差 IC / 正日|加波动与价格控制 IC / 正日|组内前 10% 净差|剔 Q1 IC|",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for scope,label in (("fitted","拟合"),("common","共同")):
        r=ic[scope]
        def pair(k):
            return f"{r[k]['mean']:.5f} / {pct(r[k]['positive'])}"
        text.append(f"|{label} {r['raw']['days']} 日|{pair('raw')}|{r['same_known']['mean']:.5f}|{pair('neutral')}|{pair('extended')}|{pct(r['within10']['mean'])}|{r['non_q1']['mean']:.5f}|")
    text.extend(["","两边先转为横截面秩，按同层去均值，再用同层去均值后的 20 日波动率和收盘价五分组哑变量同时残差化。组内收益比较限至少 10 个样本，取排名前一成相对该组中位数，再等权平均。残余相关约为原始值的 46%，这个比例不能解释成真实 Alpha 份额。重叠持有期、缺失行业、公告证据与其他未控风险都可能影响结果。",
        "","|区间|全市场 Top-6 / Top-10 净差|Q1 IC / 前六净差|Q2|Q3|Q4|Q5|",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for scope in ("fitted","common"):
        r=ic[scope]
        parts=[f"{x['ic']['mean']:.5f} / {pct(x['top6']['spread']['mean'])}" for x in r["liquidity"].values()]
        text.append(f"|{scope}|{pct(r['top6']['spread']['mean'])} / {pct(r['top10']['spread']['mean'])}|"+"|".join(parts)+"|")
    text.extend(["","拟合期 Q1 占前六席位 64.76%，但高成交额组的组内 IC 更强，剔除 Q1 后总体 IC 仍约 0.088。Q1 是已满足 5,000 万元日均额准入后的最低一档，不能据此判断为微盘股。",
        "","|同样本期限|5 日|10 日|20 日|40 日|","|---|---:|---:|---:|---:|"])
    for scope in ("fitted","common"):
        parts=[ic[scope]["decay"][str(h)] for h in (5,10,20,40)]
        text.append(f"|{scope} {parts[0]['ic']['days']} 日，IC / 前六净差|"+"|".join(
            f"{r['ic']['mean']:.5f} / {pct(r['spread']['mean'])}" for r in parts)+"|")
    text.extend(["","期限比较用四个期限均已成熟的同一批次。40 日累计 IC 与前六净差更高，不能推出 20 日最优，也没有追加 40 日回测。",
        "", "## 3. 20 万元真实撮合",
        "按 T 收盘选股，20 个交易日轮换，重名净额调仓，不提前使用同次开盘卖款，买入拒单不补，卖出受阻顺延。85% 为目标预算。R2 按四本独立 5 万元子账运行，各取六个等权席位，错开 0 / 5 / 10 / 15 日，每笔初始预算约 7,083 元，允许跨子账重名，不模拟跨账合单。其余初始约 28,333 元。最低佣金触发率按所有实际买卖中佣金为 5 元的笔数计算。段末扣变现准备金。",
        "", "|方案|累计净收益|最大回撤|成交|5 元占比|开盘仓位|随机中位净差|分位|单侧 p|Holm p|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    keys=[arm+"_"+scope for scope in ("fitted","common") for arm in ("R1","R2","R3","R4")]
    for key in keys:
        m=cases[key]["main"]
        u=cases[key]["control"]
        text.append(f"|{key}|{pct(m['net'])}|{pct(m['drawdown'])}|{m['fills']}|{pct(m['floor_rate'])}|{pct(m['open_exposure'])}|{pct(u['difference'])}|{pct(u['percentile'])}|{u['p']:.4f}|{u['holm_p']:.4f}|")
    text.extend(["","以上 p 仅作故障诊断，均不能作为显著性结论。R1 拟合期共 161 笔买入触发现金、整手或容量限制。R1 与 R3 的拟合期净收益差约 49.91 个百分点，2024 年完整拟合账 R1 为 +6.28%，R3 零交易。共同期 R1 仍为负，单一轮换起点敏感。R4 剔除 Q1 后共同期略为正，但没有跑赢随机中位数。R2 全部触发最低佣金且两段主账均有核价阻断，不能作为胜出者。",
        "", "## 4. 同层安慰剂与旧证据缺口",
        "主策略和替代池来自同一 T 日掩码，R3 同时要求正分，R4 同时剔除 Q1。板块、日均成交额五分位及 PIT 行业严格同层，排除主选名称、无放回，重选时优先保留仍符合条件的替代股。无匹配留现金，未知行业只匹配未知且不算精确匹配。每格固定 310000–310199 共 200 条路径。单侧 p 为 (1 + 随机不低于模拟的次数) / 201，每区间四组 Holm。匹配率须达 95%，绝对敞口偏差均值不超过 5 个百分点，主账及全部替代路径核验无误。",
        "","|方案|匹配率|敞口偏差|主账异常股日|异常路径 / 200|未通过项|","|---|---:|---:|---:|---:|---|"])
    for key in keys:
        m=cases[key]["main"]
        u=cases[key]["control"]
        text.append(f"|{key}|{pct(u['matched'])}|{pct(u['exposure_gap'])}|{sum(m['holding_errors'].values())}|{u['bad_paths']}|{'、'.join(u['reasons'])}|")
    text.extend(["","主账及 1,600 条随机路径资金勾稽全部 0 分。随机路径中 578 条实例命中持仓核验异常，不删除、不重抽。R2 拟合期主账 002143.SZ 最后在籍日 2019-11-28，次日起冻结缺价 1,710 日，600998.SH 权益链未核 3 日。共同期 000881.SZ 权益链未核 9 日。其余六本主账持仓异常为零。",
        "", "上轮 27 只异常替代股的持有日证据见 [旧路径核查](previous_controls.json)。代码追溯显示主策略和随机池均取 T 日 a.mask，旧匹配曾允许邻档；这不保证未来持有期间持续可核。002118.SZ 的 850 个异常日中，817 日已过母表末次在籍日，另 33 日仍缺有效停牌或交易凭证。300109.SZ 在 2022-05-30、603001.SH 在 2021-06-07 进入除权校验失败。000881.SZ、600717.SH、603221.SH 分别受同年 6 月 29 日、6 月 18 日、8 月 12 日无价公司行动提前截断，详见 prefix.json。未把未来问题股从任一池倒删。",
        "", "**下一步只建议修证据和时序。** 在独立新快照上把整片因子失效改为按事件生效时点逐日传播，核实摘牌后冻结权益与停牌公告，按原预注册条件复算。当前不宜再扩搜持有期或晋级。"])
    with (path/"acceptance.md").open("x",encoding="utf8") as f:
        f.write("\n".join(text)+"\n")


if __name__=="__main__":
    publish(folder(sys.argv[1]))
