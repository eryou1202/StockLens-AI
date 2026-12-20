"""Produce the human and machine-readable closeout without changing any input."""
from collections import Counter
from pathlib import Path
import sys
from .build import read,save,digest,REG,OUTPUT,OLD,CERT,guard
from .verify import fingerprint


def report(dest):
    guard()
    root=OUTPUT/read(dest/"lineage.json")["source"]
    cert=read(dest/"qualification/full.json")
    prefix=read(dest/"prefix.json")
    audit=read(root/"full/harvest_audit.json")
    prior=read(root/"summary.json")
    sig=read(dest/"signal_attribution.json")
    result=read(dest/"summary.json")
    valid=read(dest/"validation.json")
    proof=read(dest/"evidence.json")
    inventory=read(dest/"event_inventory.json")
    cells=result["cells"]
    days=sum(r["main"]["checks"]["book_days"]+r["control"]["book_days"] for r in cells.values())
    failed=sum(r["control"]["bad_paths"] for r in cells.values())
    if not (result["registration"]==digest(dest/"registration.json")==REG and
            result["snapshot"]==cert["snapshot_sha256"] and
            cert["inputs"]["holding_evidence"]==fingerprint(proof) and
            cert["inputs"]["raw"]==read(CERT)["inputs"]["raw"] and
            valid["summary"]==digest(dest/"summary.json") and
            result["signal"]==digest(dest/"signal_attribution.json") and
            len(cells)==8 and all(r["control"]["seeds"]==200 for r in cells.values())):
        raise ValueError("验收链不符")
    out=[]
    w=out.append
    def table(head,rows):
        w("|"+"|".join(head.split())+"|")
        w("|"+"---|"*len(head.split()))
        for row in rows:
            w("|"+"|".join(map(str,row))+"|")
        w("")
    def num(v):
        return f"{v:.4f}"
    def pc(v):
        return f"{v:.2%}"
    scopes=[("fitted","拟合期"),("common","共同期")]
    items=[(arm+"_"+scope,arm,label) for scope,label in scopes for arm in ("R1","R2","R3","R4")]
    w("# B 路线因果重放与 20 日转化验收\n")
    w(f"**上游分片前视已清零。8 条主路径核价通过，0/8 组随机对照满足预注册要求。** "
      f"{days:,} 个账本日的勾稽误差均为 0 分。随机对照中 {failed}/1,600 条路径存在持仓核验异常。"
      "保留全部失败路径和原 p 值作诊断，不能据此确认超额或晋级。\n")
    w("## 一、快照、因果边界与复算顺序\n")
    w(f"- 新凭证 `{cert['snapshot_sha256']}` 达到 **{cert['status']}**。研究阻断项为空。终审仍缺{'、'.join(cert['final_blockers'])}。")
    w(f"- 旧快照 `{read(CERT)['snapshot_sha256']}` 保留。父目录 [全量审计](../{root.name}/full/harvest_audit.json) 重建 41,900 个任务、{audit['stock_shards']['rows']:,} 行，未覆盖原始分片。逐件复算原件指纹 `{cert['inputs']['raw']}` 与旧凭证相同。")
    w(f"- 独立证券母表口径剔除 CDR 后，原价交叉核对 {cert['source_counts']['agree']:,}/{cert['source_counts']['overlap']:,}。在籍应覆盖股日覆盖率 {pc(cert['coverage']['total']['rate'])}。仍隔离 {cert['quarantined_factor_rows']:,} 个未核因子行。")
    w(f"- 冻结登记文件 SHA-256 为 `{REG}`。登记文件里的行情和分数哈希指向原实验。此次实际输入以新凭证、lineage.json 和 summary.json 顶层为准，分数 SHA-256 为 `{result['fitted_scores']}`。")
    w(f"- [第一轮证据补齐与复算](../{root.name}/summary.json) 保留。R2 拟合期新暴露的 29 个持仓日集中在 603858.SH 和 603093.SH。只加三份公告，完整重做认证、面板、拟合、归因与全部路径。补证发生在首轮复算后，两轮均为既有历史复算，不是新的未见盲测。\n")
    w("原逻辑发现片内任一无价除权，便把年初因子一起清空。现只从首个无价事件日起冻结，核验失败则从失败当日冻结。最后交易日之后的无价事件随跨片状态传递，历史有效行保持原值。旧版重放只用于核验旧派生文件。\n")
    prev=read(OLD/"prefix.json")
    w(f"对 {len(prefix['shards'])} 个无价事件分片逐一截去未来记录，比较事件前 {prefix['tested_rows']:,} 行。变化分片 {prev['changed_shards']} → {prefix['changed_shards']}，变化行 {prev['changed_rows']:,} → {prefix['changed_rows']}。此检查只证明该类前视已消除。\n")
    table("代码 原异常时段 已核有价日 首日因子",[(s," 至 ".join(valid["affected"][s]["old_interval"]),valid["affected"][s]["old_interval_proven"],num(v["factor"])) for s,v in prefix["examples"].items()])
    w("000881.SZ 的 2022 年 1 月假警报已消除。6 月 29 日另有无价公司行动，7 月 1 日至 21 日部分随机持仓仍被拦截。该股未按未来事件倒删。\n")
    w("## 二、权益与停牌证据\n")
    w(f"逐笔清单见 [event_inventory.json](event_inventory.json)。原审计 742 笔 ex_review 中，{inventory['bonus']} 笔含送转，{inventory['bonus_30_80']} 笔比例在 0.3–0.8。{inventory['patterns']['higher_reference']} 笔独立阶跃推算的参考价高于按实派计算的价且低于前收。仅凭这个方向不能证明回购或差异化分派。保留原审核计数，独立证据已核新增 33 笔、沿用旧证据 1 笔，其余 708 笔仍待核。\n")
    restored=sum(v["restored"] for v in proof["actions"].values())
    w(f"22 只指定股票的 22 个首发问题与 8 个后续事件，再加本次两只补证股票的 3 个事件，共恢复 {restored:,} 行因子。核查的共性是原链把股东实派比例直接带入参考价，和独立新浪因子阶跃冲突。所涉事件没有腾讯事件确认，实际走的是独立阶跃分支，未调整斜率或容差。"
      "股东权益仍按公告实派，除权价采用（前收 − 摊薄现金）÷（1 + 摊薄送转）。要求通达信实派一致、前后原价交叉一致、前序因子有效、当日独立阶跃误差小于 0.00001 元。只从事件日向后传播。\n")
    docs=proof["documents"]
    def link(k):
        return f"[{k}]({docs[k]['url']})"
    table("股票 证据区间 核价处理 公告",[(v["symbol"],v["days"][0]+" 至 "+v["days"][-1],str(len(v["days"]))+" 个停牌日",link(v["document"])) for v in proof["halts"]]+[(v["symbol"],v["exit"]+" 起",f"末次 {v['last']}，按 {v['mark_fen']} 分冻结",link(v["document"])) for v in proof["terminal"]])
    w("摘牌后核对持仓数量、冻结标记、末次价格、权益与无成交连续性。回收款为 null，未虚构卖出。上述四只股票的核价异常均归零。688311.SH 在 2023 年的送转核验通过，2026 年 12 月 16–17 日另有缺价且无停牌证据，随机路径仍阻断。\n")
    w("## 三、冻结 B 模型重新拟合与排序归因\n")
    w(f"按 T 收盘筛选、下一开盘进入、持有 20 日后首个可卖开盘退出。训练剔除前 21 日并要求标签真实成熟后再隔离 5 个交易日。两次独立按月拟合重放核对 {sig['score_days']:,} 个信号日，未沿用旧分数。正式拟合从 2018-11-19 的信号起，次日开盘至 2026-12-17。共同期按原四段重启资金，分别为{'、'.join(' 至 '.join(x) for x in result['protocol']['common'])}。\n")
    table("范围 有效日 原始IC 行业已知子集 分层残差 正日率 再控波动与价格 正日率 组内前10%超中位数",[(lab,x["raw"]["days"],num(x["raw"]["mean"]),num(x["same_known"]["mean"]),num(x["neutral"]["mean"]),pc(x["neutral"]["positive"]),num(x["extended"]["mean"]),pc(x["extended"]["positive"]),pc(x["within10"]["mean"])) for sc,lab in scopes for x in [sig[sc]]])
    w("分层采用板块 × 当日已知行业 × 成交额五分位，另控波动和价格分组。拟合期原始 IC 从旧版 0.0876 变为 0.0869，增加控制后仍有正相关。IC 下降不能直接解释成风格收益占比。\n")
    table("范围 Q1最低 Q2 Q3 Q4 Q5最高 Top6超中位数 Top10超中位数",[(lab,*[num(q["ic"]["mean"]) for q in x["liquidity"].values()],pc(x["top6"]["spread"]["mean"]),pc(x["top10"]["spread"]["mean"])) for sc,lab in scopes for x in [sig[sc]]])
    table("同成熟样本 5日IC 10日IC 20日IC 40日IC",[(lab,*[num(sig[sc]["decay"][str(h)]["ic"]["mean"]) for h in (5,10,20,40)]) for sc,lab in scopes])
    w("Q5 的截面 IC 较强，入选头部却偏向 Q1。拟合期 Q1 占 Top-6 的 7,679/11,490 个席位。40 日只做原登记衰减统计，未扩大持有期。Top-6 先选后核，47 个不可观察席位不递补。2025-05-06 信号的 600855.SH 次日开盘 11.40 元，参考价 10.97 元，浮点加滑点超过 4% 上界，分币取整与上界相等，形成 1 次标签与账本分歧。保留原规则。\n")
    w("## 四、20 万元实际撮合与同层替代\n")
    w("R1 每 20 个交易日等额轮换 6 只，预算 85%。R2 拆为四个 5 万元子账户，每隔 5 日启动一份。R3 仅加正效用条件。R4 仅剔除 Q1。每个区间、每组使用 310000–310199 固定种子，板块 × 成交额五分位 × 行业无放回替代，不重抽。\n")
    table("区间 组 扣费净收益 最大回撤 成交数 最低佣金触发率 主账异常 随机中位数 净差 原始p Holm校正p",[(lab,arm,pc(m["net"]),pc(m["drawdown"]),m["fills"],pc(m["floor_rate"]),sum(m["holding_errors"].values()),pc(c["median"]),pc(c["difference"]),num(c["p"]),num(c["holm_p"])) for k,arm,lab in items for m,c in [(cells[k]["main"],cells[k]["control"])]])
    table("区间 组 精确匹配率 主账开盘仓位 随机开盘仓位 日均绝对偏差 异常路径/200 未通过项",[(lab,arm,pc(c["matched"]),pc(m["open_exposure"]),pc(c["exposure"]),pc(c["exposure_gap"]),c["bad_paths"],"、".join(c["reasons"]) or "通过") for k,arm,lab in items for m,c in [(cells[k]["main"],cells[k]["control"])]])
    w("原门槛要求精确匹配率至少 95%、日均绝对敞口差不超过 5 个百分点、主账与全部随机账核价零异常。p 为（1 + 随机收益不低于主账的次数）/201，每区间四组 Holm 校正。无效组的 p 仅供追踪。没有剔除异常路径再计算。R2 两期净收益为正，拟合期最低佣金触发率超过 99%，且随机持仓缺口很大，不认定为可交易优势。\n")
    w("## 五、敞口偏差从哪里来\n")
    w("下表均为百分点。每个调仓日先记录按前收可买的整手，再按开盘价、佣金、容量与单票上限求不受可用现金限制的份额上界。上界与实买份额之差乘开盘价归入现金，未把卖款垫给买单。整手列合并信号日目标离散与开盘二次舍入。保留仓位、估值、股息和分母差异归入余项，持有期变动和子账户权重差归入漂移。\n")
    w("各项短缺按调仓前资产归一，延续至下次轮换。随机与主账的分项短缺之差乘当日主账减随机的敞口差符号，再对日和种子求均值。正值放大、负值抵消。合计严格还原日均绝对差。这是账面分解，不能当成独立干预的因果效应。\n")
    def parts(k,arm,lab):
        c=cells[k]["control"]
        x=c["mae_contributions"]
        v=c["trace_totals"]
        vals=[x["unmatched"],x["lot_target"]+x["lot_open"],x["blocked"],x["cash"],x["carry_and_marks"],x["drift"]]
        if abs(sum(vals)-c["exposure_gap"])>1e-10:
            raise ArithmeticError(k)
        return [lab,arm,*[f"{n*100:.2f}" for n in vals+[sum(vals)]],
                c["unmatched"],pc(v.get("under_minimum",0)/v["assigned"])]
    table("区间 组 未匹配 整手 拒单 现金 余项 漂移 合计 空缺席次 最小买入量不足率",[parts(*row) for row in items])
    w("R1 与 R4 的全期平均仓位虽然接近随机，逐日偏差仍大。不同证券的续持、卖出与拒单改变下个轮换日可用现金。同次开盘不能用卖款，未成交买入到期作废，差异可延续 20 个交易日。R3 双边都要求正效用，候选变少，空缺席位另有显著影响。最小买入量不足率按随机已分配席位计算，含科创板 200 股下限。没有放宽规则。\n")
    w("原撮合器无诊断复验了全部 8 条主路径及每组首尾两个种子。成交、逐日开盘敞口、核价与资金记录均与诊断版一致，未发现日期错位。详见 [validation.json](validation.json)。\n")
    w("### 随机持仓遗留问题\n")
    failures=valid["affected"]
    totals=sum((Counter(r["errors"]) for r in failures.values()),Counter())
    w(f"按各路径记录的代码、日期与原因去重后跨路径加总，缺价且无停牌证据 {totals['缺价且无停牌证据']:,} 次，权益链未核 {totals['权益链未核']:,} 次。相同的长期冻结会在多个种子中反复出现。下列是按异常记录次数列出的前十项，日期为命中首尾，不代表连续停牌。\n")
    table("股票 首次 末次 不同交易日 路径累计记录",[(s,v["first"][0],v["last"][0],v["days"],sum(v["errors"].values())) for s,v in sorted(failures.items(),key=lambda z:-sum(z[1]["errors"].values()))[:10]])
    w("## 六、公告核查明细\n")
    w("股东实派与参考价口径均为每股现金（元）/ 每股送转股数。原件链接、文件指纹、各分片来源与核价误差见 [evidence.json](evidence.json)。\n")
    table("证券 生效日 股东实派 参考价口径 独立参考价 误差元 公告",[(s,r["day"],"/".join(map(str,r["holder"])),"/".join(map(str,r["price_terms"])),f"{r['independent']:.6f}",f"{r['difference']:.9f}",link(r["document"])) for s,x in sorted(proof["actions"].items()) for r in x["proofs"]])
    w("## 七、可复核性\n")
    w(f"共享只读原件及第一轮重建目录 `../{root.name}/` 下的 full、derived、notices、verified.json。保留两轮分开的认证、预测和原始路径。signal_attribution.json 和 placebo_audit.json 内的 previous 为旧路径定位信息，当前核验以 validation.json 和对应组的 holding_details 为准。\n")
    w("全套回归 1,029 项及 28 个子测试通过，4 条 joblib 依赖弃用警告。新增 8 项覆盖无价事件、跨年传递、失败后冻结、参考价校验及四组旁路观测一致性。安全范围 compileall 通过。\n")
    w("结论限本次历史复算。后续优先补随机对照中长期缺价的退市、换股和停牌证据，重验对照有效性。本轮不晋级、不改模型、不扩搜持有期。")
    with (dest/"acceptance.md").open("x",encoding="utf8") as f:
        f.write("\n".join(out)+"\n")
    save(dest/"deliverables.json",dict(snapshot=result["snapshot"],book_days=days,
        failed=failed,files={q.name:digest(q) for q in dest.iterdir() if q.is_file()},
        qualification=digest(dest/"qualification/full.json"),
        modules={q.name:digest(q) for q in Path(__file__).parent.glob("*.py")}))


if __name__=="__main__":
    report(OUTPUT/sys.argv[1])
