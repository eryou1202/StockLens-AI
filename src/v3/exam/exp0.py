"""Frozen v2 evidence only. Never import a v2 model or infer executions."""
import hashlib
import json
from statistics import mean
from .data import HOME

DIGESTS = {
    "three_line_backtest": "4dc0c314e537ce29e13b2253249db786d7a1eb55f8c7c6376e32918c59721fa3",
    "operation_ledger": "18abd6adea87a7660844c3299da53514ed769765336d337ab272e02f01e331ed",
}


def audit(root=HOME/"data/v2/reports"):
    contents = {}
    for key, digest in DIGESTS.items():
        path = root/(key+".json")
        if path.resolve()!=path:
            raise ValueError("redirected evidence")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError("实验 0 输入哈希变化 "+key)
        contents[key] = json.loads(data)
    return compare(*contents.values())


def compare(report, ledger):
    rows, entries = report["daily"], ledger["daily"]
    dates = [r["date"] for r in rows]
    if (len(rows)!=84 or report["sessions"]!=83 or dates!=sorted(set(dates))
            or dates[1:]!=[r["date"] for r in entries]
            or (dates[0], dates[1], dates[-1])!=("2026-08-14", "2026-08-17", "2026-12-17")):
        raise ValueError("实验 0 日期不符")
    checks, daily = {}, []
    def check(name, actual, expected):
        if not abs(actual-expected)<=1e-10:
            raise ValueError(f"{name}: {actual} != {expected}")
    for line in ("benchmark","selection","operation"):
        values = [r[line] for r in rows]
        check(line,values[0],1.)
        dd = min(x/max(values[:i+1])-1 for i,x in enumerate(values))
        checks[line] = dict(net=values[-1]-1, max_drawdown=dd)
        for k,v in checks[line].items():
            check(line+"."+k,v,report[line][k])
    for i,r in enumerate(entries,1):
        expected = rows[i]["operation"]*1_000_000
        diff = round(expected*100)-round(r["nav"]*100)
        if diff:
            raise ValueError("逐日净值不符 "+r["date"])
        check(r["date"],rows[i]["operation"]/rows[i-1]["operation"]-1,r["ret"])
        daily.append(dict(date=r["date"],nav=r["nav"],difference_fen=diff,turnover=r["turnover"],
                          drawdown=rows[i]["operation"]/max(x["operation"] for x in rows[:i+1])-1))
    trades=ledger["trades"]
    wins=sum(t["net"]>0 for t in trades)
    losses=sum(t["net"]<0 for t in trades)
    checks["operation"].update(daily_turnover=mean(x["turnover"] for x in entries),
                               win_rate=wins/len(trades),cash_ratio=mean(x["empty"] for x in entries))
    for k,v in checks["operation"].items():
        check(k,v,report["operation"][k])
        check(k,v,ledger["kpi"][k])
    return dict(sha256=DIGESTS,checks=checks,sessions=len(entries),daily=daily,max_error_fen=0,
                wins=wins,losses=losses,flat=len(trades)-wins-losses,
                evidence={"curves":"三线摘要复算，操作线同源逐日对账",
                          "turnover_win":"操作账日换手与闭合交易净收益汇总",
                          "tickets":"不可复核，缺股数、价格及独立税费票据",
                          "selection_trades":"不可复核，纯选股换手与胜负只有摘要"})
