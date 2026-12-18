"""Self-contained, UTF-8 report for mobile and desk review."""
import json
from pathlib import Path
from uuid import uuid4

from ..exam.pit_sources import HOME,sha
from .contracts import PLAN,PORTFOLIO

ROOT=HOME/"data/v3_research/daily_ops"
ACTIONS={"BUY":"考虑买入","SELL":"考虑卖出","HOLD":"持有观察"}
LIGHT={"RED":"防守","YELLOW":"谨慎","GREEN":"相对积极"}


def money(x):
    return "待核实" if x is None else f"{x:,.2f}"


def pct(x):
    return "—" if x is None else f"{x:.1%}"


def markdown(v):
    p=v["pro_diagnostics"]
    lines=[f"# 次日操作指引 · {v['next_trade_date']}","",
        f"> **模拟研究 · 历史样本**　截至 {v['as_of_date']} 收盘，非实时行情。","",
        "## 30 秒行动清单","",f"**{v['message']}**","",
        f"市场{LIGHT[v['market_regime']]}，仓位上限 {pct(p['exposure_ceiling'])}，目前 {pct(p['exposure'])}。",
        f"可用现金 {money(p['available_cash'])} 元，买入最多预留 {money(p['reserved_cash'])} 元。",""]
    for i,c in enumerate(v["beginner_guide"],1):
        fee=c["fees"]
        label=ACTIONS[c["action"]]
        qty=f"{c['shares']} 股" if c["shares"] else f"现有 {c['current_shares']} 股"
        lines.extend([f"### {i}. {c['name']} · {c['symbol']}　{label} {qty}","",
                      c["reason"]+" "+c["risk_tip"],"",
                      f"- 收盘参考 {money(c['reference_close'])} 元，止损观察 {money(c['stop_price'])} 元，止盈观察 {money(c['take_price'])} 元。"])
        if c["shares"]:
            band=c["limit_range"]
            lines.extend([f"- 参考区间 {money(band['low'])}–{money(band['high'])} 元。按 {money(c['estimated_price'])} 元估算，现金变化 {c['estimated_cash_change']:+,.2f} 元。",
                          f"- 佣金 {money(fee['commission'])} 元，印花税 {money(fee['stamp_tax'])} 元，过户费 {money(fee['transfer'])} 元，滑点 {money(fee['slippage'])} 元。",
                          f"- 同价往返摩擦约 {money(fee['round_trip_friction'])} 元。"])
            if c["action"]=="BUY":
                lines.append(f"- 最多预留 {money(c['required_cash'])} 元。")
        lines.append("")
    lines+=["### 明早先核实",""]+["- "+s for s in v["conditions"]]
    lines+=["","## 专业复核","",
        f"路线 {v['route']} · {v['exec_rule']} · 本金档 {v['capital_tier']:,} 元 · 状态 {p['signal_state']} · 成熟样本 {p['matured_days']} 日。","",
        f"估算净资产 {money(p['nav'])} 元，计划仓位 {pct(p['target_exposure'])}，现有现金预留占比 {pct(p['cash_utilization'])}。",
        ("现有持仓按行业占净资产比例为"+"、".join(f"{k} {pct(x)}" for k,x in p["industry_concentration"].items())+"。" if p["industry_concentration"] else "当前空仓。"),
        "单边佣金万三、最低 5 元，滑点按单边千一到分取整。过户费、卖出印花税沿用账本的交易日费率。",
        "本次仅重建已提供的持仓与可核实的上次复核状态，不推断未知挂单、候补记录或历史最高价。",
        "","### 候选前十","",p["factor_note"],"",
        "|序|证券|行业|分数|目标|动量|低波|流动性|","|---:|---|---|---:|---:|---:|---:|---:|"]
    for row in p["top10"]:
        f=row["factors"]
        lines.append(f"|{row['rank']}|{row['name']} {row['symbol']}|{row['industry']}|{row['score']:.5f}|"
                     f"{pct(row['target_weight'])}|{f['momentum_20']:.2f}|{f['low_volatility']:.2f}|{f['liquidity']:.2f}|")
    if not p["top10"]:
        lines.append("|—|本日无有效评分|—|—|—|—|—|—|")
    lines+=["","### 拦截记录","",f"换仓成本门槛{'已开启，安全倍数 2' if p['swap_cost_gate'] else '关闭'}，共检查 {len(p['swap_checks'])} 笔。",""]
    for x in p["swap_checks"]:
        if "expected_fen" in x:
            lines.append(f"- {x['old']} → {x['candidate']}，历史估算改善 {x['expected_fen']/100:.2f} 元，"
                         f"摩擦 {x['cost_fen']/100:.2f} 元，需超过 {x['threshold_fen']/100:.2f} 元。"
                         +("通过成本检查，仍需核实资金和交易状态。" if x["allowed"] else "未通过，保留原仓。"))
    for r in p["blocked"]:
        label={"BUY":"不买入","SELL":"暂缓卖出","SWAP":"不换仓"}[r["side"]]
        lines.append(f"- {r['name']} {r['symbol']} · {label}　{r['reason']}")
    if not p["blocked"]:
        lines.append("无拦截项。")
    return "\n".join(lines+["","---","",v["disclaimer"],""])


def local(path):
    # No filesystem query before this lexical allow-list. Reject junctions too.
    p=HOME/Path(path)
    if not p.is_relative_to(ROOT) or ".." in p.parts or any(":" in k for k in p.relative_to(HOME).parts):
        raise ValueError("账本和输出必须位于 data/v3_research/daily_ops 下")
    cursor=HOME
    for k in p.relative_to(HOME).parts:
        cursor/=k
        if cursor.is_symlink() or cursor.is_junction():
            raise ValueError("拒绝重定向路径")
    return p


def read_book(path):
    p=local(path)
    if p.suffix.lower()!=".json" or p.stat().st_size>1_000_000:
        raise ValueError("请提供小于 1 MB 的 JSON 账本")
    def unique(pairs):
        if len(pairs)!=len(dict(pairs)):
            raise ValueError("账本有重复字段")
        return dict(pairs)
    return json.loads(p.read_text(encoding="utf-8-sig"),object_pairs_hook=unique)


def encode(data):
    return (json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+"\n").encode()


def write_once(path,data):
    path=local(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError("文件冲突，保留原件 "+str(path))
        return
    tmp=path.with_name(uuid4().hex+".tmp")
    with tmp.open("xb") as f:
        f.write(data)
    tmp.rename(path)


def export(v):
    payload=encode(v)
    report=markdown(v).encode()
    run=ROOT/"plans"/f"{v['as_of_date']}_{v['route']}_{v['exec_rule']}_{v['capital_tier']}_{sha(payload+report)[:12]}"
    write_once(ROOT/"portfolio_state.schema.json",encode(PORTFOLIO))
    write_once(ROOT/"daily_action_plan.schema.json",encode(PLAN))
    write_once(run/"daily_action_plan.md",report)
    write_once(run/"daily_action_plan.json",payload)
    return run
