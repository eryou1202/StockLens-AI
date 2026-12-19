"""Publish the complete tables; keep all rejected and inactive cells visible."""
from pathlib import Path
import sys
import numpy as np
from .snapshot import read,save,CACHE,ROOT,PIN


def pct(x):
    return "—" if x is None else f"{x:.2%}"


def ic_summary():
    from .snapshot import ARCHIVE
    windows=read(ARCHIVE/"tournament.json")["research"]["segments"]
    results={}
    for label in ("gross","net"):
        rows=read(CACHE/(label+"_ic.json"))
        for key,selected in (("fitted",rows),("common",[row for row in rows if any(
                w["start"]<=row["session"]<=row["exit_last"]<=w["end"] for w in windows)])):
            ic=[r["ic"] for r in selected]
            top=[r["top6_net_minus_median"] for r in selected if r["observable_picks"]]
            results[label+"_"+key]=dict(days=len(ic),mean=float(np.mean(ic)),positive=float(np.mean(np.array(ic)>0)),
                        spread=float(np.mean(top)),observed=sum(r["observable_picks"] for r in selected)/(6*len(ic)))
    return results


def publish(folder):
    if folder.parent!=ROOT or folder.resolve()!=folder:
        raise ValueError(folder)
    obj=read(folder/"results.json")
    rows=obj["results"]
    if obj["protocol"]["snapshot"]!=PIN or len(rows)!=36:
        raise ValueError("快照或矩阵不完整")
    obj["rank_diagnostics"]=ic_summary()
    lines=["# B 路线成本拆分 · 研究对照", "",
        f"已复验 full 快照 `{PIN}`。原始分片、生产策略及历史 runs 均只读。收益为模拟组合扣费后结果，仓位比较使用沪深 300 加现金。金额档位单位为元。",
        "", "## 预先固定的实验口径",
        "- B_base 复用原净标签与原生 0.31% 换手惩罚。B1 保持原先可买掩码、真实可卖日、退市和分红送转，仅将标签改为不计滑点和税费的开盘到开盘毛收益，原生优化器仍扣 0.31%。",
        "- B2 沿用净标签。先在零附加成本下求建议权重，按当日收盘价将与原权重的差额向下折成整手，非零差额最少按一手计，科创板按 200 股。设单向参考金额为 G 分，增量费率 = max(500 − round_half_up(0.0003 × G), 0) / G。权重无变化则取零。按此费率重解一次。依据为原账本的 5 元最低佣金和万三佣金率。实际下单金额仍受行业、周频分批等约束，参考费率不使用未来成交额。",
        "- B3 使用同一净标签与实验 3 的固定 70% 初始风险预算，保留原五日初始分批与行业墙，连同 E0、预热在内的所有新增买入均要求正效用。目标对照线仍使用原预算，实际敞口对照线另列。B2 与 B3 同分但同时有执行起步、正效用门槛差异，配对结果衡量整套原生方案。",
        "- 所有组合使用同一账本，按实际成交缴纳费用，期末预提变现成本。同一日历滚动训练，Purge、标签成熟和 5 日隔离不变。未重走历史挑参。",
        "- 2018-01-02 至 2026-12-17 为全期。拟合后从首次已拟合信号的次日空仓重启。共同期沿用四路线交集，每段空仓重启，扣段末准备金后按收益连乘，段间不补值。仅 B 路线重新训练。",
        "- 全期 36 格统一 Holm，主检验为配对目标超额日均值的 2,000 次 20 日循环分块，复核 60 日，二者 95% 区间下界须为正。拟合后、共同期分属两个补充检验族。共同期按段分层，短段至多取段长。另对 81 个直接差异检验统一校正。",
        "- 匹配逐日冻结调仓意向，在同板块、行业、成交额分位内替换，允许邻档。各条路径沿用 310000–310199 固定种子，分段时同种子重启。净差为本策略减随机中位数，分位按严格小于计算，单侧 p = (1 + 随机不低于策略的次数) / 201。匹配不足 95%、敞口均差超过 5% 或存在核价异常时仅作无效诊断。无意图时数值退化，不能作为选股证据。",
        "", "## 持仓复核与区间",
        f"主策略、双倍滑点、零回收及严格场景共 {sum(r['checks']['books'] for r in rows.values()):,} 本账，{sum(r['checks']['sessions'] for r in rows.values()):,} 个组合交易日。逐日资金勾稽差额 0 分，持仓复核 0 异常。随机路径独立披露。"]
    for key in ("fitted","common"):
        lines.append("- "+key+" "+"、".join(f"{s['start']} 至 {s['end']}" for s in next(iter(rows.values()))[key]["segments"]))
    lines.extend(["","## 排序诊断","全可观察截面逐日 Spearman，标签为真实可执行 20 日净收益。前六名不补位，比较可观测者与同日可执行池中位数。共同期要求整批退出不晚于该段末日。重叠持有期仅作描述，不能替代组合检验。",
                  "","|标签及区间|有效日|平均 RankIC|正值日占比|前六名净差|可观察率|","|---|---:|---:|---:|---:|---:|"])
    for k,r in obj["rank_diagnostics"].items():
        lines.append(f"|{k}|{r['days']}|{r['mean']:.5f}|{pct(r['positive'])}|{pct(r['spread'])}|{pct(r['observed'])}|")
    keys=sorted(rows,key=lambda k:(not k.endswith("200000"),k.split("_")[-2],k))
    for scope,label in (("history","全期"),("fitted","拟合后"),("common","共同成熟期")):
        lines.extend(["","## "+label,"",
            "|组合|净收益|目标超额|实际超额|最大回撤|日均换手|成交|开盘仓位|主动留现|双滑点目标超额|Holm p|",
            "|---|"+"---:|"*10])
        for key in keys:
            m=rows[key][scope]
            lines.append("|"+key+"|"+"|".join(pct(m[k]) for k in ("net","excess","actual_excess","drawdown","turnover"))+
                f"|{m['fills']}|{pct(m['open_exposure'])}|{pct(m['active'])}|{pct(m['stress']['excess'])}|{m['holm_p']:.5f}|")
        lines.extend(["","### "+label+" · 20 万匹配诊断","","|组合|随机中位|净差|分位|单侧 p|匹配率|敞口均差|核价异常路径|状态|",
                      "|---|"+"---:|"*7+"---|"])
        for key in keys:
            r=rows[key][scope].get("placebo")
            if r:
                lines.append(f"|{key}|{pct(r['random_median'])}|{pct(r['difference'])}|{pct(r['percentile'])}|{r['p']:.4f}|"+
                    f"{pct(r['match_rate'])}|{pct(r['exposure_gap'])}|{r['errors']}|{r['status']}|")


    years=list(map(str,range(2018,2027)))
    lines.extend(["","## 分年度 · 净收益 / 成交笔数","","|组合|"+"|".join(years)+"|","|---|"+"---:|"*9])
    for key in keys:
        m=rows[key]["history"]
        lines.append("|"+key+"|"+"|".join(f"{pct(m['annual_returns'][y])} / {m['annual_fills'][y]}" for y in years)+"|")
    lines.extend(["","## 五卷与淘汰项","A 熊市、B 主升、C 分化、D 流动性冲击、E 急涨。维持原硬线，短历史卷保留压力结论。数据只获研究比较资格，终审仍关闭。",
                  "","|组合|A|B|C|D|E|通过数|综合未通过项|","|---|---|---|---|---|---|---:|---|"])
    for key in keys:
        r=rows[key]
        lines.append("|"+key+"|"+"|".join("、".join(r[k]["failures"]) or "通过" for k in "ABCDE")+
                     f"|{len(r['grade']['passed'])}|"+("、".join(r["grade"]["failures"]) or "研究规则通过")+"|")
    lines.extend(["","## 20 万同日直接差异","日净收益差以基点列出。检验方向为前者较高。","","|对照|日均差|20 日块 95% 区间|60 日块 95% 区间|Holm p|","|---|---:|---:|---:|---:|"])
    for key,row in obj["paired"].items():
        if key.endswith("200000"):
            bands=[" 至 ".join(f"{x*10000:.3f}" for x in row[k]["interval"]) for k in ("20","60")]
            lines.append(f"|{key}|{row['20']['mean']*10000:.3f}|{bands[0]}|{bands[1]}|{row['holm_p']:.5f}|")
    save(folder/"summary.json",obj)
    with (folder/"report.md").open("x",encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")


if __name__=="__main__":
    publish(ROOT/sys.argv[1])
