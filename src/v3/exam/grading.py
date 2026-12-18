"""Pre-registered scorecard. All returns are fractions."""
import numpy as np


PAPERS={"A":("2018-01-01","2018-12-31"),"B":("2019-01-01","2019-03-31"),
        "C":("2021-01-01","2021-12-31"),"D":("2024-01-01","2024-03-31"),
        "E":("2024-09-01","2024-11-30")}


def f(x):
    return min(1.,max(0.,float(x)))


def summarize(b,paper="history"):
    rows=b.daily
    cap=rows[0]["start_cash"]
    v=np.array([cap]+[r["nav"] for r in rows],float)
    # Provision estimated liquidation fees but keep stock and locked shares on ledger.
    v[-1]-=rows[-1]["reserve"]
    n=len(rows)
    r=v[1:]/v[:-1]-1
    bench=np.array([row["benchmark"] for row in rows])
    target=np.array([1.]+[row["matched"] for row in rows])
    excess=r-(target[1:]/target[:-1]-1)
    dd=float((1-v/np.maximum.accumulate(v)).max())
    ret=v[-1]/cap-1
    bench_r=np.prod(bench+1)-1
    x=ret-(target[-1]-1)
    exposure=np.array([row["exposure"] for row in rows])
    mean=exposure.mean()
    cash=(exposure==0).mean()
    low=(exposure<.1).mean()
    u=np.mean([row["turnover"] for row in rows])
    sharpe=np.sqrt(252)*r.mean()/r.std(ddof=1) if n>1 and r.std()>0 else None
    calmar=((1+ret)**(252/n)-1)/dd if dd>0 else None
    worst=min((np.prod(r[i:i+5]+1)-1 for i in range(n-4)),default=ret)
    F=f(b.filled/b.intent) if b.intent else 0
    outstanding=sum(o.budget for o in b.pending.values() if o.born+2<=b.last)
    L=f((b.late+outstanding)/b.exit_value) if b.exit_value else 0
    J=b.orders_count/n
    pnl=[c["pnl"] for c in b.cycles]
    won=[a for a in pnl if a>0]
    lost=[a for a in pnl if a<0]
    fills=[o for o in b.trades if o["status"]=="filled"]
    if paper in ("D","E"):
        a,z=(("2024-01-02","2024-02-05") if paper=="D" else ("2024-09-24","2024-10-08"))
        mask=np.array([a<=d["date"]<=z for d in rows])
        rb,rm=np.prod(1+r[mask])-1,np.prod(1+bench[mask])-1
    else:
        rb,rm=ret,bench_r
    g=rb/rm if rm>0 else None
    h=1-max(0,-rb)/abs(rm) if rm<0 else None
    situation=(g if paper in ("B","E") else h if paper in ("A","D") else .5+x/.2)
    points=(15*f(.5+ret/.4)+15*f(.5+x/.2)+15*f(1-dd/.2)+
            (5 if n<120 else 10*f((calmar or 0)/2))+20*f(situation or 0)
            +10*f(1-u/.08)+8*F+4*(1-L)+3*f(1-J/4))
    annual={}
    for day,z in zip(rows,r):
        y=day["date"][:4]
        annual[y]=(annual.get(y,0)+1)*(1+z)-1
    return dict(sessions=n,net=ret,benchmark=bench_r,matched=target[-1]-1,excess=x,
        annual_returns=annual,worst_year=min(annual.values()),
        cycle_mean_yuan=np.mean(pnl)/100 if pnl else None,cycle_median_yuan=np.median(pnl)/100 if pnl else None,
        drawdown=dd,calmar=calmar,sharpe=sharpe,cash=cash,low=low,exposure=mean,
        turnover=u,annual=252*u,fill=F,late=L,manual=J,capture=g,defense=h,worst5=worst,
        buyable=b.bought/b.buy_count if b.buy_count else None,buy_attempts=b.buy_count,
        rounding_yuan=b.round_loss/100,minimum_rate=b.minimum/len(fills) if fills else None,
        minimum_fee_share=b.minimum*500/b.commissions if b.commissions else None,
        cycles=len(pnl),win=len(won)/len(pnl) if pnl else None,
        profit_loss=-np.mean(won)/np.mean(lost) if won and lost else None,
        batch_win=sum(t>0 for t in b.batch)/len(b.batch) if b.batch else None,
        hold=np.mean([a["days"] for a in b.cycles]) if pnl else None,
        cost_yuan=sum(d["costs"] for d in rows)/100,orders=len(b.trades),fills=len(fills),
        max_frozen_yuan=max(d["frozen"] for d in rows)/100,
        max_positions=max(len(d["holdings"]) for d in rows),
        ledger_error_fen=max(abs(d["delta"]) for d in rows),score=points,
        without_best_day=excess.sum()-excess.max())


def reasons(m,paper,stress):
    r,d,x,b=m["net"],m["drawdown"],m["excess"],m["benchmark"]
    flags=[]
    def require(test,label):
        if not test:
            flags.append(label)
    if paper=="A":
        require(r>=-.1 and d<=.13 and r-b>=.08 and (m["defense"] or 0)>=.55,"熊市保护")
    if paper=="B":
        require(b>0 and r>=b*.60 and d<=.12 and m["cash"]<=.25 and m["exposure"]>=.45,"主升参与")
    if paper=="C":
        require(r>0 and x>0 and d<=.15 and m["annual"]<=12,"分化行情")
    if paper=="D":
        require(r>=-.08 and d<=.12 and m["worst5"]>=-.08 and stress["drawdown"]<=.16
                and (m["defense"] or 0)>=.30,"流动性压力")
    if paper=="E":
        require(r>0 and (m["capture"] or 0)>=.4 and d<=.12,"急涨捕获")
    if paper in ("history","F"):
        require(m["cash"]<.8 and m["low"]<.85 and m["exposure"]>=.25,"长期空仓")
        require(m["annual"]<=12,"换手")
        require(m["fill"]>=.85 and m["late"]<=.1 and m["manual"]<=2,"可执行性")
        require(x>0 and stress["excess"]>=0,"扣费及双倍滑点")
        require(m["without_best_day"]>0,"单日依赖")
    if paper=="F":
        require(m["sessions"]==252 and r>0 and r>b and d<=.15 and
                (m["sharpe"] or 0)>=.6 and (m["calmar"] or 0)>=.5,"终卷")
    return flags


def aggregate(results):
    papers=[results[k] for k in PAPERS if k in results]
    passed={k for k in PAPERS if k in results and not results[k]["failures"]}
    flags=list(results["history"]["failures"])
    if len(papers)!=5 or len(passed)<4 or not set("ABD")<=passed:
        flags.append("缺卷或必过卷未过")
    if papers:
        def avg(key):
            return np.average([x[key] for x in papers],weights=[x["sessions"] for x in papers])
        if avg("cash")>=.8 or avg("low")>=.85 or avg("exposure")<.25:
            flags.append("五卷合并空仓")
    points=[m["score"] for m in papers]
    return dict(score=.7*np.mean(points)+.3*min(points) if len(points)==5 and None not in points else None,
                passed=sorted(passed),failures=flags)


def paired_test(book,block):
    """Circular date-block bootstrap, same sampled dates for comparable books."""
    rows=book.daily
    values=np.array([rows[0]["start_cash"]]+[d["nav"] for d in rows],float)
    values[-1]-=rows[-1]["reserve"]
    control=np.array([1.]+[d["matched"] for d in rows])
    delta=values[1:]/values[:-1]-control[1:]/control[:-1]
    size=len(rows)
    rng=np.random.default_rng(2026+block)
    starts=rng.integers(0,size,(2000,(size+block-1)//block))
    ix=(starts[:,:,None]+np.arange(block)).reshape(2000,-1)[:,:size]%size
    means=delta[ix].mean(axis=1)
    return dict(interval=np.quantile(means,[.025,.975]).tolist(),mean=delta.mean(),
                p=(1+np.sum(means-delta.mean()>=delta.mean()))/2001)


def assess(results,grades):
    order=sorted(grades,key=lambda k:results[k]["history"]["bootstrap20"]["p"])
    adjusted=0
    for i,k in enumerate(order):
        table=results[k]
        hist=table["history"]
        g=grades[k]
        adjusted=max(adjusted,min(1.,hist["bootstrap20"]["p"]*(len(order)-i)))
        g["holm_p"]=adjusted
        if adjusted>=.05 or any(hist["bootstrap"+b]["interval"][0]<=0 for b in ("20","60")):
            g["failures"].append("统计证据不足")
        _,route,policy,cap=k.split("_")
        if policy=="E0":
            continue
        ref=results[f"5_{route}_E0_{cap}"]
        base=ref["history"]
        if hist["turnover"]>base["turnover"]*.5 or hist["excess"]<base["excess"]:
            g["failures"].append("未同时减半换手及维持超额")
        papers=set(table)&set(PAPERS)
        if papers and max(table[j]["drawdown"] for j in papers)>max(ref[j]["drawdown"] for j in papers)+.02:
            g["failures"].append("最差卷回撤退步")
        if "B" in papers and (table["B"]["capture"] or 0)<(ref["B"]["capture"] or 0)-.1:
            g["failures"].append("牛市捕获退步")
def maturity_windows(streams,n):
    """Only a fitted T-1 signal qualifies T. Do not splice across outages."""
    fitted={r:{t+1 for t,s in series.items() if t+1<n and s.long and s.state!="missing_industry"}
            for r,series in streams.items()}
    live=[r for r,days in fitted.items() if days]
    windows=[]
    for t in sorted(set.intersection(*(fitted[r] for r in live)) if live else ()):
        if windows and windows[-1][1]+1==t:
            windows[-1][1]=t
        else:
            windows.append([t,t])
    return live,windows


def diagnostics(book):
    rows=book.daily
    control=rows[-1].get("actual_matched")
    capital=rows[0]["start_cash"]
    net=(rows[-1]["nav"]-rows[-1]["reserve"])/capital-1
    return dict(actual_matched=control-1 if control is not None else None,
                actual_excess=net-(control-1) if control is not None else None,
                open_exposure=np.mean([x["open_exposure"] for x in rows]),
                idle_mean={k:np.mean([x["idle_fen"][k]/x["open_nav"] for x in rows])
                           for k in rows[0]["idle_fen"]},touches=dict(book.touches))


def compare_caps(first,second):
    diff=second["net"]-first["net"]
    unchanged=first["path"]==second["path"]
    return dict(cap20=first,cap25=second,delta=diff,identical=unchanged,
                note="单票上限约束未生效" if unchanged else "路径不同",reversal=None)


def reversals(pairs,allow):
    # Only compare like-for-like experiment, policy and capital. No pilot ranking.
    if not allow:
        return
    for k,row in pairs.items():
        exp,route,policy,capital=k.split("_")
        group=[(key,v) for key,v in pairs.items() if key!=k and key.startswith(exp+"_")
               and key.endswith(f"_{policy}_{capital}") and v["eligible"]]
        if not group or not row["eligible"]:
            continue
        row["reversed_against"]=[key for key,v in group if
              (row["cap20"]["net"]-v["cap20"]["net"])*(row["cap25"]["net"]-v["cap25"]["net"])<0]
        row["reversal"]=bool(row["reversed_against"])
