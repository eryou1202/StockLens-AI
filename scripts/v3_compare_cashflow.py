"""Read two sealed pilot runs. Compare quantities and costs without picking a winner."""
import json
from pathlib import Path
import argparse
import re
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from src.v3.exam.financial_sources import ROOT, safe, save, sha
from src.v3.exam.pit_sources import ROOT as PIT


def compare(off_id,on_id,baseline):
    if not all(re.fullmatch(r"[0-9]{8}_[0-9]{6}_[0-9]{6}",v) for v in (off_id,on_id,baseline)):
        raise ValueError("仅接受运行编号")
    off=safe(ROOT/"runs"/off_id)
    on=safe(ROOT/"runs"/on_id)
    old=PIT/"runs"/baseline
    def read(folder,name):
        return json.loads(safe(folder/(name+".json")).read_bytes())
    def digest(folder):
        return {p.name:sha(p.read_bytes()) for p in folder.iterdir() if p.is_file()}
    hashes=digest(old)
    if not hashes or hashes!=digest(off):
        raise ValueError("关闭组未复现封存基线")
    left,right=read(off,"tournament"),read(on,"tournament")
    settings=dict(right["settings"])
    if (not settings.pop("cashflow_defense") or not settings.pop("pit_financials_dir")
            or settings!=left["settings"] or settings["dataset"]!="pilot"
            or left["quality"]["snapshot_sha256"]!=right["quality"]["snapshot_sha256"]):
        raise ValueError("非同一快照或配对参数不同")
    for run in (left,right):
        if (not run["checks"]["truncation"]["passed"] or run["checks"]["smoke_groups"]!=36
                or run["checks"]["holding_errors"]):
            raise ValueError("冒烟检查未通过")
    def signals(folder):
        return {r["date"]:r for r in read(folder,"predictions") if r["route"]=="A"}
    before,after=signals(off),signals(on)
    if before.keys()!=after.keys() or any(before[d]["mix"]!=after[d]["mix"] for d in before):
        raise ValueError("攻守权重发生漂移")
    examples=[]
    sectors=set()
    with safe(on/"cashflow_screen.jsonl").open(encoding="utf8") as f:
        for line in f:
            x=json.loads(line)
            sectors.add(x["industry"])
            day,s=x["day"],x["symbol"]
            if not x["excluded"] or day not in before:
                continue
            if after[day]["buckets"].get(s)=="defense":
                raise ValueError("被排除者仍在防御队列")
            if before[day]["buckets"].get(s)=="defense" and before[day]["ranks"][s]<=3:
                examples.append(dict(**x,old_rank=before[day]["ranks"][s],
                                     new_bucket=after[day]["buckets"].get(s)))
    rows=[]
    for k in sorted(key for key in left["results"] if key.startswith("5_")):
        _,route,rule,capital=k.split("_")
        a,b=(v["results"][k]["history"] for v in (left,right))
        if a["ledger_error_fen"] or b["ledger_error_fen"]:
            raise ValueError("资金账不平")
        if route!="A" and (off/(k+".json")).read_bytes()!=(on/(k+".json")).read_bytes():
            raise ValueError("对照路线漂移 "+k)
        d1,d2=(read(v,k)["daily"] for v in (off,on))
        changes=names=0
        for l,r in zip(d1,d2,strict=True):
            if l["date"]!=r["date"]:
                raise ValueError("日期错位")
            x,y=l["holdings"],r["holdings"]
            changes+=x!=y
            names+=x.keys()!=y.keys()
        rows.append(dict(route=route,rule=rule,capital=int(capital),off_turnover=a["turnover"],
            on_turnover=b["turnover"],off_fills=a["fills"],on_fills=b["fills"],
            holdings_days_changed=changes,symbol_days_changed=names,ledger_error_fen=0))
    folder=ROOT/"comparisons"/on_id
    counts=right["quality"]["cashflow_defense"]["counts"]
    lines=["# 现金流质量防御 · 成对工程冒烟","",
        f"2024 年 pilot，120 股。关闭组 {off_id} 与基线 {baseline} 的 {len(hashes)} 份文件逐字节相同。开启组 {on_id}。",
        f"四路线各 9 个主实验组合。两组共核账 {left['checks']['days']+right['checks']['days']:,} 个组合交易日，误差 0 分。随机截断通过。A 的攻守配比未变，B/C/D 的 27 份主账本完全一致。",
        f"金融免检 {counts['financial']} 股日，行业未知 {counts['unknown']} 股日。非金融缺数据 {counts['missing']}、过期 {counts['stale']}、同行不足 {counts['thin']} 股日。可排名 {counts['ranked']} 股日，筛出 {counts['excluded']} 股日。",
        f"原防御前三命中 {len(examples)} 股日，涉及 {len(set(x['symbol'] for x in examples))} 只。只限制进入防御桶，仍可能进入进攻桶。可比较行业只有 {'、'.join(sorted(sectors))}。本次不作收益优劣判断。","",
        "## 被筛出的原防御前三","",
        "|信号日|代码|原防御名次|财报期|最晚可用起点|现金流／平均资产|同业分位|同行数|",
        "|---|---|---:|---|---|---:|---:|---:|"]
    for x in examples:
        lines.append(f"|{x['day']}|{x['symbol']}|{x['old_rank']}|{x['report_date']}|{x['effective_date']}|{x['ocf_ratio']:.2%}|{x['ocf_percentile']:.1%}|{x['peers']}|")
    lines+=["","## 实验 5 逐组合对照","",
            "换手按日均口径。组合差异计入持股数量变化，名单差异仅计入股票进出。","",
            "|路线|规则|资金|关闭换手|开启换手|成交笔数 关→开|组合差异日|名单差异日|",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for x in rows:
        lines.append(f"|{x['route']}|{x['rule']}|{x['capital']:,}|{x['off_turnover']:.5%}|{x['on_turnover']:.5%}|{x['off_fills']} → {x['on_fills']}|{x['holdings_days_changed']}|{x['symbol_days_changed']}|")
    outputs={"comparison.md":("\n".join(lines)+"\n").encode(),
             "comparison.json":dict(off=off_id,on=on_id,baseline=baseline,hashes=hashes,
                                     groups=rows,counts=counts,examples=examples)}
    for name,content in outputs.items():
        path=safe(folder/name)
        if not path.exists():
            save(path,content)
        elif (path.read_bytes() if isinstance(content,bytes) else json.loads(path.read_bytes()))!=content:
            raise ValueError("拒绝覆盖历史比较 "+name)
    print(folder)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("off","on","baseline"):
        parser.add_argument("--"+arg,required=True)
    args=parser.parse_args()
    compare(args.off,args.on,args.baseline)
