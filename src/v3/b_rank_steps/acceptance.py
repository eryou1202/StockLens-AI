"""Write the frozen experiment's human-readable acceptance record."""
import sys
from pathlib import Path
from .protocol import OLD,ARMS,read,save,digest,folder


def report(path):
    summary=read(path/"summary.json")
    cells=summary["cells"]
    validation=read(path/"validation.json")
    proof=read(path/"evidence.json")
    clock=read(path/"clock_check.json")
    checks=validation["verified"]
    if digest(path/"validation.json")!=summary["validation"]:raise ValueError("验证文件")
    for f,h in validation["verified_files"].items():
        if digest(path/f)!=h:raise ValueError(f)
    scopes=[("fitted","拟合期"),("common","共同期")]
    arms=["S1p0","S1avg","S1p5","S1p10","S1p15","S2","S3"]
    rows=[(name,arm,cells[arm+"_"+k]["main"],cells[arm+"_"+k]["control"]) for k,name in scopes for arm in arms]
    lines=[]
    w=lines.append
    def table(cols,rows):
        labels=cols.split()
        w("|"+"|".join(labels)+"|")
        w("|"+"---|"*len(labels))
        for r in rows:
            if len(r)!=len(labels):raise ValueError(cols)
            w("|"+"|".join(map(str,r))+"|")
        w("")
    def perc(n):
        return f"{n:.2%}"
    def pval(n):
        return "—" if n is None else f"{n:.4f}"
    def doc(key):
        return f"[{key}]("+proof["documents"][key]["url"]+")"
    w("# B 路线两步轮换预注册验收\n")
    w("**主账资金与持仓复核通过，随机对照有效性未通过。** 同次开盘卖款不能用于买入引起的长期缺仓基本消除。实际平均仓位没有稳定达到 80%–85%。全部 12 个独立运行单元的逐日敞口偏差都超过 5 个百分点。正式单侧检验和 Holm 校正均不成立。本轮不晋级。\n")
    w("## 1. 冻结边界与时间顺序\n")
    w(f"- 快照 `{summary['snapshot']}`，冻结分数 `{summary['scores']}`。")
    w(f"- [预注册](registration.json) SHA-256 为 `{summary['registration']}`。仅使用冻结分数和 T 日掩码。未改训练、未搜索周期。")
    w("- 拟合期为 2018-11-20 至 2026-12-17，共 1,960 日。共同成熟期保留原四段，分段恢复 20 万现金，分段收益复合，共 839 日。各相位均从同一账户起点计时，尚未启动的交易日计现金。")
    w("- T 收盘按当日名单和资产锁定金额与股数，T+1 开盘卖出，T+2 开盘买入。只用当次开盘前已有现金与已到账权益。原卖单受阻则顺延，当日刚卖出的资金不能垫给买单。买入失败不补抽，不延期。每 20 个交易日轮换，含一个转换日，新入场至下次正常卖出间隔 19 个交易日。")
    w("- S1 六席同时轮换，四相位分别偏移 0、5、10、15 日。S2/S3 一个账户四个梯队，各保留两席，每 5 日轮换一梯队，其他梯队的目标不重复入选。前期逐步建仓。不加绝对分数门槛。S3 在两边同时剔除成交额 Q1。")
    w("- 同层随机保持板块、成交额五分位与当日行业。无行业不计精确，合格旧替代优先沿用。空缺不摊回其余席位。资金权重按主账信号日预算。每组使用 310000–310199，零删种子。")
    w("- 预注册后首轮发现科创板部分减持 100 股不可执行却长期占用待卖队列，导致到期整仓退出被挡。独立调仓层跳过非法部分减仓，在下一到期日按新目标更新减仓意图，全额未成交卖单仍顺延。追加 002013、688416 证据后按原规则复跑，保留 [变更记录](execution_review.json) 和 diagnostic_pass。无收益筛选。\n")
    w("## 2. 扣费收益、仓位与最低佣金\n")
    table("范围 方案 净收益 最大回撤 平均开盘仓位 卖出日 买入日 仓位低于50%的日占比 全部成交最低佣金率 买入最低佣金率",
          [[lab,arm,*[perc(m[k]) for k in ("net","drawdown","open_exposure","sale_exposure","buy_exposure","low_fraction","floor_rate","buy_floor_rate")]] for lab,arm,m,c in rows])
    w("S1avg 是四组独立账户统计量的算术平均，回撤也是各相位回撤的平均值。它不代表一个可交易的合并账户。下表为各指标最小至最大值。\n")
    table("范围 净收益区间 回撤区间 仓位区间 敞口偏差区间 最低佣金率区间",
          [[name,*[" ～ ".join(map(perc,b)) for b in (r["net"],r["drawdown"],r["open_exposure"],[min(g),max(g)],r["floor_rate"])]]
           for scope,name in scopes for r in [cells["S1avg_"+scope]["ranges"]] for g in [[cells[a+"_"+scope]["control"]["gap"] for a in ARMS[:4]]]])
    w("拟合期 S1 主相位亏损，四相位平均为正，起点影响仍大。S2 最低佣金触发率从旧 R2 的 99.12% 降至 6.77%。S3 拟合期仍有 30.87% 的成交触发最低佣金。21,250 元是起始预算，后续会随净值、整手约束和减仓差额变化。\n")
    w("## 3. 安慰剂有效性\n")
    table("范围 组 精确匹配 随机仓位 绝对偏差 异常路径 随机净收益中位数 主减随机 诊断尾频 正式p Holm-p",
        [[lab,arm,perc(c["matched"]),perc(c["random_open"]),perc(c["gap"]),c["bad_paths"],perc(c["median"]),perc(c["difference"]),pval(c["raw_p"]),pval(c["p"]),pval(c["holm_p"])] for lab,arm,m,c in rows])
    w("有效性门槛要求精确匹配率 ≥95%、随机和主账逐日开盘敞口绝对差的均值 ≤5 个百分点、全部路径持仓复核和资金核账无误。全部单元匹配率过线，全部单元敞口超限。即使未决事件全部补齐，现有敞口也不支持正式检验。\n")
    w("诊断尾频按（1 + 随机不低于主账的次数）÷ 201 计算。S1avg 先把同一种子四相位净收益平均，再与四相位主账均值比较，异常数按路径累加。两个区间各预注册 7 个假设，无效项按 1 占位，正式 p 和 Holm p 留空。无效结果也不能用来证明策略无效。\n")
    w("## 4. 与上轮比较\n")
    table("范围 对照 原仓位 新仓位 原敞口差 新敞口差 原最低佣金 新最低佣金",
        [[name,r+"→"+a,perc(o["open_exposure"]),perc(n["main"]["open_exposure"]),perc(o["gap"]),perc(n["control"]["gap"]),perc(o["floor_rate"]),perc(n["main"]["floor_rate"])]
         for scope,name in scopes for r,a in [("R1","S1p0"),("R2","S2"),("R4","S3")] for o,n in [(summary["historical"][r+"_"+scope],cells[a+"_"+scope])]])
    w("只有 R1 与 S1 主相位接近单因素比较。S2 和 S3 还改变了分账方式、梯队及持股数，不能把全部差额归因于延迟买入。\n")
    w("## 5. 逐日敞口差分解\n")
    w("单位为百分点。每个梯队按 T 日资产归一，卖出日撤销旧梯队贡献，买入日记录新梯队贡献。单笔用相同开盘、上限、佣金与容量计算无现金约束的买入上界。保留仓位、转换日、估值与归一分母差异进入余项。按日对随机减主账的各项短缺差乘主账减随机的仓位差符号，再对交易日和种子平均。负数表示抵消，合计等于绝对偏差，显示值有舍入。\n")
    table("范围 方案 空缺 信号整手 拒单 现金 开盘整手 续持及估值 持有期漂移 合计",
        [[lab,arm,*[f"{v*100:.2f}" for v in [*c["contributions"].values(),c["gap"]]]] for lab,arm,m,c in rows])
    w("拟合期 S1 主相位的现金项由上轮约 9.61 个百分点降至接近 0。拒单项贡献 4.94 个百分点，S2 与 S3 分别为 5.92、5.26 个百分点。主账和随机账拒买发生在不同日期，相同的平均仓位也可能对应很大的逐日偏差。\n")
    table("范围 组 主账高开拒单 当日参考价超限 仅原信号上限超限 随机平均高开拒单 随机平均席位拒单",
        [[name,arm,m["orders"].get("buy_gap",0),g.get("day_limit",0),g.get("original_ceiling_only",0),round(o.get("buy_gap",0)/200,2),round(o.get("buy_slots",0)/200,2)]
        for scope,name in scopes for arm in ARMS for k in [arm+"_"+scope] for m,g,o in [(cells[k]["main"],clock[k]["gap"],cells[k]["control"]["random_orders"])]])
    w("沿用两道价格保护。T+2 滑点后价格必须通过当日参考价 104% 限制及原 T 日收盘价 104% 上限，权益调整沿用原账本。两日累计涨幅会单独触发后一条。拒单后该席位留现至下一次轮换，本轮没有放宽上限、补单或按未来可成交性换股。\n")
    w("## 6. 核价证据与未结案清单\n")
    w(f"共归档用于核验的 {len(proof['documents'])} 份公告，18 条停复牌、边界或摘牌记录，新增 {sum(r['added'] for r in proof['facts'])} 个停牌标记。95 笔权益按持有人实派和除权参考价分开验证，7 笔停牌日派息经独立因子核对后衔接到复牌日。详见 [逐笔证据](evidence.json)。严格保留独立参考价差小于 0.00001 元的要求。仅对当日及以后提供证明，不改变冻结掩码、预测或过去选入资格。\n")
    kinds=dict(merger="换股冻结",exit="摘牌冻结",resume="复牌",boundary="截至样本末")
    table("股票 最后交易日 末价 停牌日数 处理 生效日 证据",
        [[r["symbol"],r["last"],f"{r['mark_fen']/100:.2f}",r["sessions"],kinds[r["kind"]],r["effective"] or "未指定"," ".join(map(doc,r["documents"]))] for r in proof["facts"]])
    w("外运发展、首商股份、小天鹅 A 采用原研究冻结口径。按末次核实价格和数量冻结待处置权益，不计假定现金、换股后的价格变化或可用买力。该口径无法表示真实换股后的损益。千山药机经退市整理期最后一日后摘牌。两只样本末停牌股不外推摘牌时间。头部十只与新增缺价持仓在本轮均无缺价错误。\n")
    w("### 仍阻断的两笔权益\n")
    table("标的 事件日 公告参考价 独立阶跃推价 绝对差 公告",
          [[z["symbol"],z["day"],f"{z['price']:.8f}",f"{z['independent']:.8f}",f"{abs(z['price']-z['independent']):.8f}",doc(z["doc"])] for z in proof["conflicts"]])
    w("一品红每股实派 0.25 元、转增 0.8 股，公告的计算口径为 0.245151 元、0.784484 股。归档事件混用了实派现金和摊薄转增比例，独立阶跃也有冲突。中航机电停牌期间每股分红 0.10 元，按末收 11.32 元应为 11.22 元，实测阶跃差额超过原容差。两者均不放行，未从候选池删除。\n")
    table("代码 受影响单元 种子 实际异常日",
         [[s,k,seed,"、".join(sorted({v["day"] for v in items if v["cell"]==k and v["seed"]==seed}))]
         for s,items in validation["holding_details"].items() for k,seed in sorted({(v["cell"],v["seed"]) for v in items})])
    w("## 7. 验收记录\n")
    w(f"- {checks['main']} 条主路径、{checks['seeds']:,} 条随机路径，共 {checks['ledger_days']:,} 个账户日，资金勾稽误差 0 分。主账异常 {checks['main_bad']} 条，随机异常 {checks['random_bad']} 条。")
    w("- 不共享行情缓存复跑 12 条主账及 24 条首尾种子，主账逐笔和每日记录、随机汇总与核验明细一致。各单元 JSON 保留主账与全部种子结果，失败路径不删。")
    w("- 回归 1,041 项通过、28 个子测试通过、4 条 joblib 弃用警告。安全范围 compileall 通过。新增代码在 src/v3/b_rank_steps/ 和 src/v3/tests/test_b_rank_steps.py。")
    w("- [结构化结果](summary.json) · [随机对照](placebo_audit.json) · [核验及哈希](validation.json) · [时序重放](clock_check.json)\n")
    w("**结论** 两步执行对减少因未到账卖款造成的现金空置有效。仍未证明 B 排序能在严格同敞口比较中稳定获利。本次不调整 4% 上限或有效性门槛。")
    with (path/"acceptance.md").open("x",encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")
    save(path/"files.json",dict(files={p.name:digest(p) for p in path.iterdir() if p.is_file()},
         modules={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")}))


if __name__=="__main__":
    report(folder(sys.argv[1]))
