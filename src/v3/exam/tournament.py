"""Offline tournament. Outputs only in a new run directory."""
import hashlib
from collections import Counter
from . import certify,exp0,placebo
from .scores import Scores
from .grading import diagnostics,maturity_windows,compare_caps,reversals
import json
from datetime import datetime
from pathlib import Path
import numpy as np

from .data import BASE,load
from .grading import PAPERS,summarize,reasons,aggregate,paired_test,assess
from ..backtest.execution import replay,exit_pairs
from ..routes.panel import Panel
from ..routes.models import generate,truncation_check

CAPITALS=(200000,100000,300000)
POLICIES=("E0","E1","E2")


def serialize(o):
    if isinstance(o,np.generic):
        return o.item()
    raise TypeError(str(type(o)))


def write(folder,name,obj):
    path=folder/name
    if path.resolve()!=path or not path.is_relative_to(folder):
        raise ValueError("redirected output")
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,default=serialize,allow_nan=False,separators=(",",":"))


def reconcile(b):
    byday={}
    movements={}
    for order in b.trades:
        if order["status"]!="filled":
            continue
        side=order["side"]
        v=byday.setdefault(order["day"],dict(buy=0,sell=0,fee=0))
        v[side]+=order["qty"]*order["price"]
        v["fee"]+=order["commission"]+order["stamp"]+order["transfer"]
        changes=movements.setdefault(order["day"],{})
        symbol=order["symbol"]
        changes[symbol]=changes.get(symbol,0)+(1 if side=="buy" else -1)*order["qty"]
    cash=b.daily[0]["start_cash"]
    shares={}
    for r in b.daily:
        for event in r["actions"]:
            s=event["symbol"]
            shares[s]+=event["bonus"]
            if event.get("liquidated"):
                del shares[s]
        for s,n in movements.get(r["date"],{}).items():
            shares[s]=shares.get(s,0)+n
            if shares[s]==0:
                del shares[s]
        if shares!={s:h[0] for s,h in r["holdings"].items()}:
            raise ArithmeticError("share register disagrees with fills")
        flows=byday.get(r["date"],dict(buy=0,sell=0,fee=0))
        if r["start_cash"]!=cash or r["purchases"]!=flows["buy"] or r["sales"]!=flows["sell"]:
            raise ArithmeticError("trade mismatch")
        cash+=flows["sell"]-flows["buy"]+r["income"]-flows["fee"]
        market=sum(q*px for q,px in r["holdings"].values())
        if cash!=r["cash"] or market!=r["market"] or cash+market+r["receivable"]!=r["nav"]:
            raise ArithmeticError("unbalanced NAV")
    return len(b.daily)


def windows(p):
    out={"history":(0,len(p.days)-1)}
    for paper,(first,last) in PAPERS.items():
        dates=[t for t,d in enumerate(p.days) if first<=d<=last]
        if dates and p.days[dates[0]][:7]==first[:7] and p.days[dates[-1]][:7]==last[:7]:
            out[paper]=(dates[0],dates[-1])
    return out


def brake_days(book,p):
    nav={r["date"]:r["nav"] for r in book.daily}
    bench=p.index["000300.SH"]
    return {i for i in range(20,len(p.days)) if
            nav[p.days[i]]/nav[p.days[i-20]]<=bench[i]/bench[i-20]}


def card(result):
    pilot=result["quality"]["dataset"]=="pilot"
    report=["# StockLens v3 锦标赛", "",
        "**120 股 2024 年冒烟，仅检查工程，不作投资或排名依据。**" if pilot else
        ("Tier-1 研究比较，仍需前瞻密封验证。" if result["quality"]["tier1"] else
         "**全库诊断。数据资格未获确认，禁止晋级。**"),"",
        f"已独立复算 {result['checks']['days']} 个组合交易日，现金、持仓市值及净资产差额均为 0 分。",
        "收益含费用及期末预估卖出成本。跑赢同仓位指数衡量相同风险预算下的差额。","",
        "|路线及规则|资金（元）|成交笔数|完整周期数|可买率|净收益|同仓位超额|日均换手|",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    if "pit_meta" in result["quality"]:
        x=result["quality"]["pit_meta"]
        report[3:3]=[f"已挂载历史行业与风险警示，{x['industry_symbols']} 只证券有动态行业。静态分类不入模，警示未知及退市整理期禁止新买。原始风险标志冲突 {x['conflict_days']} 股日。",""]
    for name,table in result["results"].items():
        m=table["history"]
        label,cap=name.rsplit("_",1)
        if not result["comparison"][name.split("_")[1]]["available"]:
            report.append(f"|{label}|{cap}|0|0|停用|未参评|—|—|")
            continue
        rate="无买单" if m["buyable"] is None else f"{m['buyable']:.1%}"
        report.append(f"|{label}|{cap}|{m['fills']}|{m['cycles']}|{rate}|{m['net']:.2%}|"
                      f"{m['excess']:.2%}|{m['turnover']:.2%}|")
    report+=["","第一段编号对应实验编号，1 是五日基线，3 是同仓位对比，4 只改资金分配，5 是完整策略。",
             "B 优先考虑换股是否划算。A 用长期预测、短期纠错和现金预算分配风险。",
             "E0 五日到期，E1 排名缓冲与跟踪止损，E2 每周复核及分批建仓。",
             "只换退出实验为独立批次，不能将其平均收益视作账户收益。","",
             "## 限制",*["- "+x for x in result["limitations"]],"",
             "## 评卷"]
    if "C" in result["training"]:
        c=result["training"]["C"]
        score="待成熟" if c["brier"] is None else f"{c['brier']:.4f}"
        report.append(f"- C 预测 20 日内先涨、先跌或超时。规则先验 {c['prior_days']} 天，滚动模型 {c['fitted_days']} 天。"
                      f"三分类 Brier 分数 {score}，仅用已结算样本，越低越好。")
    if "D" in result["training"]:
        d=result["training"]["D"]
        report.append(f"- D 行业覆盖 {d['coverage']:.1%}，信号日 {d['event_days']} 天，"
                      f"行业不足停用 {d['missing_days']} 天。停用期持币，不视作防守能力，不宣称行业中性。")
    for k,v in result["grades"].items():
        report.append(f"- {k}  {'、'.join(v['failures']) or '历史门槛通过，仍待终卷'}")
    if result["pairs"]:
        report+=["","## 实验 2 同批买入，只比较卖出"]
        for route,policies in result["pairs"].items():
            for name,info in policies.items():
                report.append(f"- {route} {name} 共 {info['pairs']} 笔入场，完成 {info['completed']} 次退出。")
    if "cashflow_defense" in result["quality"]:
        audit=result["quality"]["cashflow_defense"]
        counts=audit["counts"]
        report+=["","## PIT 现金流防御实验",audit["rule"],
                 f"同业可比 {counts.get('ranked',0)} 股日，筛出 {counts.get('excluded',0)} 股日。筛出只限制防御桶，不代表卖出。",
                 "核验细目见 cashflow_screen.jsonl。"]
    report+=append_sections(result)
    return "\n".join(report)+"\n"



def run_folder(root=None):
    dest=(root or BASE)/"runs"
    if dest.resolve()!=dest:
        raise ValueError("redirected runs")
    folder=dest/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True,exist_ok=False)
    return folder


def experiment_zero():
    proof=exp0.audit()
    folder=run_folder()
    write(folder,"exp0.json",proof)
    print(folder/"exp0.json",proof["sessions"],"日，净值差 0 分，成交票据不可复核",flush=True)


def cap_metrics(b):
    rows=b.daily
    path=hashlib.sha256()
    for row in rows:
        path.update(json.dumps([row["nav"],row["cash"],row["holdings"],row["costs"]],
                               sort_keys=True,default=serialize).encode())
    path.update(json.dumps(b.trades,sort_keys=True,default=serialize).encode())
    return dict(net=placebo.net(b),touches=dict(b.touches),path=path.hexdigest(),buys=b.bought)


def research(a,streams,result,cap,check):
    p=a.p
    live,intervals=maturity_windows(streams,len(p.days))
    study=dict(included=live,excluded=sorted(set(streams)-set(live)),segments=[],stress={})
    for label,table in result["results"].items():
        if label.startswith("5_"):
            study["stress"][label]={k:dict(trained=v["trained_days"],sessions=v["sessions"],net=v["net"])
                for k,v in table.items() if k in PAPERS and v["trained_days"]<v["sessions"]}
    for start,end in intervals:
        segment=dict(start=p.days[start],end=p.days[end],sessions=end-start+1,metrics={})
        for route in live:
            for policy in POLICIES:
                for capital in CAPITALS:
                    book=replay(a,streams[route],policy,capital,start,end,cap=cap)
                    label=f"{route}_{policy}_{capital}"
                    check(book)
                    m=summarize(book)
                    segment["metrics"][label]={k:m[k] for k in ("net","drawdown","excess","turnover","fills")}
        study["segments"].append(segment)
    return study


def append_sections(result):
    q=result["quality"]
    checks=result["checks"]
    out=["","## 资格与核账",f"数据资格 {q['certification']}。快照 {q['snapshot_sha256']}。",
         f"全截面 scores.parquet 共 {checks['scores']['rows']} 行。持仓核价异常按账本累计 {dict(checks['holding_errors'])}。",
         "实验 0 独立核对 v2 三线及操作账 83 日，净值最大差 0 分。成交票据不可复核。详见 exp0.json。"]
    for day,s,reason in checks["holding_evidence"][:20]:
        out.append(f"- {day} {s} {reason}。")
    study=result.get("research")
    if study:
        out+=["","## Tier-1 共同成熟区间研究对比表",
              "研究比较资格已核，仅作同区间对照。" if study["eligible"] else "工程诊断，未取得研究比较资格，不排名。",
              "只认前一日已拟合信号。缺口分段，每段现金重启。各资金档见 tournament.json。未成熟或停用路线："+("、".join(study["excluded"]) or "无"),
              "","|起止|20 万路线及规则|净收益|目标超额|回撤|换手|","|---|---|---:|---:|---:|---:|"]
        for seg in study["segments"]:
            for k,m in seg["metrics"].items():
                if k.endswith("_200000"):
                    out.append(f"|{seg['start']} 至 {seg['end']}|{k}|{m['net']:.2%}|{m['excess']:.2%}|{m['drawdown']:.2%}|{m['turnover']:.2%}|")
        if not study["segments"]:
            out.append("|无共同成熟日|—|—|—|—|—|")
        out+=["","### 短历史规则压测","只列主资金，缺卷不补分。终审仍需五卷到齐，至少过四卷且 A、B、D 必过。"]
        for label,items in study["stress"].items():
            if label.endswith("_200000"):
                for paper,m in items.items():
                    out.append(f"- {label} 卷 {paper} 成熟 {m['trained']}/{m['sessions']} 日，诊断净收益 {m['net']:.2%}。")
    out+=["","## 开盘后实际暴露与未配置资金",
          "前收持仓承担隔夜，开盘成交后的市值承担日内。原目标线不变。以下为主资金占开盘资产的日均比例。主动留现先计，余下按拒买、等待卖款、整手和其他依次归因。卖出受阻的超配另记，不虚构现金。",
          "","|组合|实际开盘仓位|实际敞口对照净收益|主动留现|整手零钱|停牌或限价拒买|等待卖款|信号不足或其他|",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,v in result["results"].items():
        if k.endswith("_200000"):
            h=v["history"]
            actual=h["actual_matched"]
            line="不可核" if actual is None else f"{actual:.2%}"
            split="|".join(f"{x:.2%}" for x in h["idle_mean"].values())
            out.append(f"|{k}|{h['open_exposure']:.2%}|{line}|{split}|")
    if "placebo" in result:
        out+=["","## 同仓位匹配随机对照",
              "固定真实策略的收盘意图，替代仓独立撮合。每组 200 个固定种子仅做设计诊断，不用于晋级。主检验仍为 2,000 次日期分块与 Holm。"]
        for k,row in result["placebo"].items():
            line=f"- {k} {row['status']}。"
            if "p" in row:
                line+=f"{row['method']}，金额匹配 {row['match_rate']:.2%}，实际敞口平均偏差 {row['open_exposure_mae']:.2%}，净差 {row['net_difference']:.2%}，分位 {row['percentile']:.1%}，单侧 p={row['p']:.5f}。"
            out.append(line)
    if result["caps"]:
        out+=["","## 单票 20% 与 25% 成对敏感性",
              "同一信号与行情。逐层触碰次数见 cap_pairs.json。工程样本、停用路线及未获准的比较不判名次。"]
        for k,row in result["caps"].items():
            if k.endswith("_200000"):
                flip={None:"不判定",True:"反转",False:"未反转"}[row["reversal"]]
                out.append(f"- {k} 净差 {row['delta']:+.2%}，{row['note']}，名次{flip}。")
    return out


def run(args,*,output_root=None):
    pilot=args.dataset=="pilot"
    financial=getattr(args,"cashflow_defense",False)
    if financial or output_root is not None:
        from .financial_sources import directory as financial_directory
        output_root=financial_directory(args.pit_financials_dir if financial else output_root)
        if financial and not getattr(args,"pit_meta_dir",None):
            raise ValueError("缺少 PIT 行业挂载")
    p=load(args.dataset)
    meta=getattr(args,"pit_meta_dir",None)
    if meta:
        from .pit import directory
        root=directory(meta)
        cert=certify.consume(p,issue=pilot and output_root is None,pit_meta_dir=meta)
    else:
        root=None
        cert=certify.consume(p,issue=pilot and not (BASE/"qualification/pilot.json").exists())
    if not pilot and not p.quality["tier1"]:
        raise ValueError("未取得 Tier-1 资格，禁止正式开赛")
    folder=run_folder(output_root or root) if meta or output_root else run_folder()
    write(folder,"qualification.json",cert)
    write(folder,"exp0.json",exp0.audit())
    exp=set(range(1,6)) if args.experiment=="all" else {int(args.experiment)}
    print(f"样本 {len(p.symbols)} 股 / {len(p.days)} 日，正在按时间顺序生成预测",flush=True)
    a=Panel(p)
    if financial:
        from .financials import attach
        with (folder/"cashflow_screen.jsonl").open("x",encoding="utf8") as handle:
            def record(row):
                handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
            p.quality["cashflow_defense"]=attach(a,output_root,record)
    routes=tuple(args.routes)
    sink=Scores(a,routes,folder/"scores.parquet")
    streams,training=generate(a,pilot,args.gate,routes,sink)
    scores=sink.finish(streams)
    check=truncation_check(a,streams,pilot,args.gate,sink)
    archive=[{**vars(s),"date":p.days[t],"route":r} for r,series in streams.items() for t,s in series.items()]
    write(folder,"predictions.json",archive)
    del archive
    t=len(p.days)-1
    context=dict(date=p.days[t],weather=float(a.weather[t]),symbols={})
    for j,symbol in enumerate(p.symbols):
        if a.mask[t,j] and np.isfinite(a.atr[t,j]):
            context["symbols"][symbol]=dict(close=float(p.close[t,j]),atr=float(a.atr[t,j]),
                                              st_known=bool(p.st[t,j]>=0))
    write(folder,"context.json",context)
    limits=["无交易所限价表时按原价、除权参考价和分段规则估算限价，缺行情不成交。",
            "历史 ST 未知日主场采用宽松口径，另做未知拒买压力。缺行业时不宣称行业中性。",
            "无独立到账日时按除权日记现金。未决退市主场锁定，压力组零回收。",
            "早期历史不足采用规则冷启动，不能替代多年训练成绩。F 卷未启用，20/60 日只存前瞻校验摘要。"]
    if meta:
        limits[1]="挂载 PIT 行业与风险警示。仅使用已发布分类，警示未知、冲突或退市整理期间禁止新买。行业缺失时不宣称行业中性。"
    if pilot:
        limits+=["未达到正式训练年限。小样满 20 个成熟信号日后演练长模型，注意力沿用先验。"]
    result=dict(quality=p.quality,settings=vars(args),training=training,checks=dict(days=0,truncation=check,
                independent_reconciliation=["cash","shares","fees","market","nav"]),
                limitations=limits,results={},grades={},pairs={},sensitivity={},sealed="not enrolled")
    result["checks"].update(scores=scores,holding_errors=Counter())
    result["caps"]={}
    placebos={}
    result["holm_family"]=[f"5_{r}_{e}_{c}" for r in routes for e in POLICIES for c in CAPITALS] if 5 in exp else []
    detail=set()
    def checked(book):
        result["checks"]["days"]+=reconcile(book)
        result["checks"]["holding_errors"].update(certify.holding_errors(p,book,detail))
    windows_=windows(p)
    n=len(p.days)
    def evaluate(label,route,policy,capital,alloc="native",initial=False,brakes=None,all_papers=False):
        cache={}
        for paper,(start,end) in windows_.items():
            if not all_papers and paper!="history":
                continue
            kwargs=dict(allocation=alloc,cap=args.cap,initial=initial,brakes=brakes)
            core=paper=="history" and label[0] in "35"
            tape=[] if (core and args.placebo and policy=="E2" and capital==200000) else None
            b=replay(a,streams[route],policy,capital,start,end,tape=tape,**kwargs)
            if core and args.paired_caps:
                other=replay(a,streams[route],policy,capital,start,end,**dict(kwargs,cap=.25))
                checked(other)
                pair=compare_caps(cap_metrics(b),cap_metrics(other))
                pair["eligible"]=bool(b.bought and other.bought)
                result["caps"][label]=pair
            if tape is not None:
                print(label,"匹配安慰剂",flush=True)
                row=placebo.diagnose(a,tape,b,capital,args.cap,reconcile)
                placebos[label]=row
                result["checks"]["days"]+=sum(v["sessions"] for v in row["paths"])
            stress=replay(a,streams[route],policy,capital,start,end,slip=20,**kwargs)
            checked(b)
            checked(stress)
            m=summarize(b,paper)
            m.update(diagnostics(b))
            risk=summarize(stress,paper)
            m["stress"]=risk
            m["failures"]=reasons(m,paper,risk)
            m["trained_days"]=sum(s.long for t,s in streams[route].items() if start<=t+1<=end)
            if route=="D" and not training["D"]["event_days"]:
                m["score"]=None
                m["failures"].append("行业缺失或无扩散事件，未参评")
            if paper in PAPERS and (pilot or m["trained_days"]<m["sessions"]):
                m["failures"].append("短历史规则压力或冷启动")
            cache[paper]=m
            if paper=="history":
                if all_papers:
                    m["bootstrap20"]=paired_test(b,20)
                    m["bootstrap60"]=paired_test(b,60)
                write(folder,label+".json",dict(daily=b.daily,orders=b.trades,cycles=b.cycles))
        result["results"][label]=cache
        if all_papers:
            grade=aggregate(cache)
            if not p.quality["tier1"]:
                grade["failures"].append("未获数据资格")
            if pilot:
                grade["score"]=None
            result["grades"][label]=grade
        return cache
    for route in routes:
        if 1 in exp:
            evaluate(f"1_{route}_E0_200000",route,"E0",200000,"fixed")
        if 2 in exp:
            pair=exit_pairs(a,streams[route],0,n-1,200000,check=checked)
            write(folder,"pairs_"+route+".json",pair)
            result["pairs"][route]={e:dict(pairs=sum(v["policy"]==e and v["entry_qty"]>0 for v in pair),
                completed=sum(v["policy"]==e and v["cycle"] is not None for v in pair)) for e in POLICIES}
        if 3 in exp:
            for e in POLICIES:
                for capital in CAPITALS:
                    evaluate(f"3_{route}_{e}_{capital}",route,e,capital,"fixed",initial=True)
        if 4 in exp:
            ref=replay(a,streams[route],"E0",200000,0,n-1,allocation="fixed")
            checked(ref)
            flags=brake_days(ref,p)
            for alloc in ("fixed","weather","brake","native"):
                evaluate(f"4_{route}_{alloc}_200000",route,"E1",200000,alloc,brakes=flags)
        if 5 in exp:
            for e in POLICIES:
                for capital in CAPITALS:
                    label=f"5_{route}_{e}_{capital}"
                    evaluate(label,route,e,capital,all_papers=True)
                    if capital==200000:
                        result["sensitivity"][label]={}
                        for k in ("strict","zero"):
                            extra=replay(a,streams[route],e,capital,0,n-1,cap=args.cap,**{k:True})
                            checked(extra)
                            result["sensitivity"][label][k]=summarize(extra)
        print(route,"完成",flush=True)
    if 5 in exp:
        result["research"]=research(a,streams,result,args.cap,checked)
    result["checks"]["holding_evidence"]=sorted(detail)
    if result["checks"]["holding_errors"]:
        p.quality["tier1"]=False
        limits.append("存在持仓价格或权益链不可核，研究比较资格冻结。")
    result["quality"]["run_status"]=p.quality["certification"] if p.quality["tier1"] else "engineering_smoke"
    if "research" in result:
        result["research"]["eligible"]=bool(p.quality["tier1"] and result["research"]["segments"]
                                            and len(result["research"]["included"])>=2)
    for g in result["grades"].values():
        if p.quality["certification"]!="final_certified" or not p.quality["tier1"]:
            g["failures"].append("未通过最终数据认证或持仓复核")
    if set(result["holm_family"])!=set(result["grades"]):
        raise AssertionError("Holm family changed")
    assess(result["results"],result["grades"])
    reversals(result["caps"],p.quality["tier1"])
    if placebos:
        result["placebo"]={k:{a:b for a,b in row.items() if a!="paths"} for k,row in placebos.items()}
        write(folder,"placebo_summary.json",placebos)
    if args.smoke and 5 in exp:
        group={k:v["history"] for k,v in result["results"].items() if k.startswith("5_")}
        if len(group)!=len(routes)*9 or not all(
                (m["fills"] or (k.startswith("5_D_") and not training["D"]["event_days"]))
                and m["ledger_error_fen"]==0 for k,m in group.items()):
            raise AssertionError("incomplete pilot matrix or empty book")
        result["checks"]["smoke_groups"]=len(group)
    result["comparison"]={r:dict(
        available=any(s.ranks for s in streams[r].values()),
        signal_days=sum(bool(s.ranks) for s in streams[r].values()),
        executions={k:dict(net=v["history"]["net"],fills=v["history"]["fills"],
                           turnover=v["history"]["turnover"],drawdown=v["history"]["drawdown"])
                    for k,v in result["results"].items() if k.startswith("5_"+r+"_")})
        for r in routes}
    result["checks"]["predictions_sha256"]=hashlib.sha256((folder/"predictions.json").read_bytes()).hexdigest()
    write(folder,"holding_review.json",dict(snapshot_sha256=cert["snapshot_sha256"],
        predictions_sha256=result["checks"]["predictions_sha256"],run_status=p.quality["run_status"],
        cases=result["checks"]["holding_evidence"],errors=result["checks"]["holding_errors"],
        books="实际及成对、压力路径。随机路径各自列入 placebo_summary.json"))
    if result["caps"]:
        write(folder,"cap_pairs.json",dict(snapshot_sha256=cert["snapshot_sha256"],
              predictions_sha256=result["checks"]["predictions_sha256"],scores_sha256=scores["sha256"],
              groups=result["caps"]))
    (folder/"report.md").write_text(card(result),"utf8")
    # Last file is the API discovery marker. Never expose a partial JSON document.
    write(folder,"tournament.pending",result)
    (folder/"tournament.pending").replace(folder/"tournament.json")
    print(folder,flush=True)
    print(f"已核对 {result['checks']['days']} 个组合交易日，差额 0 分",flush=True)
    return result
