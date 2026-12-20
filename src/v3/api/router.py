"""Read-only projections of completed runs. No harvest, portfolio or AI client imports."""
import hashlib
import json
import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi import Path as Param
import pyarrow.parquet as pq

from . import schema as s
from .market import display_names, snapshot
from . import release
from ..backtest.ledger import cents, fees

ROOT=Path(__file__).resolve().parents[3]/"data"/"v3_research"
RUNS=ROOT/"runs"
PILOT=ROOT/"pilot"
STAMP=re.compile(r"[0-9]{8}_[0-9]{6}_[0-9]{6}")
ROUTES="ABCD"
CAPS=[100000,200000,300000]
router=APIRouter(prefix="/api/v3",tags=["StockLens 3.0.0"])


def allowed(path):
    # All paths are fixed or composed from validated enum values, never raw requests.
    if not path.is_relative_to(ROOT) or ".." in path.parts:
        raise HTTPException(404,"无此研究文件")
    cursor=ROOT
    for segment in ("",*path.relative_to(ROOT).parts):
        cursor=cursor/segment
        if cursor.is_symlink() or cursor.is_junction():
            raise HTTPException(404,"不读取链接目标")
    return path


@lru_cache(maxsize=12)
def cached(path,stamp,expected):
    data=path.read_bytes()
    if expected and hashlib.sha256(data).hexdigest()!=expected:
        raise HTTPException(409,"研究文件指纹不一致")
    return json.loads(data)


def read(path,expected=None):
    try:
        allowed(path)
        return cached(path,path.stat().st_mtime_ns,expected)
    except FileNotFoundError:
        raise HTTPException(404,"研究产物尚未生成") from None
    except (ValueError,OSError):
        raise HTTPException(503,"研究快照暂不可读") from None


@router.get("/release/status",include_in_schema=False)
def release_status():
    return release.status()


class Run:
    def __init__(self,run_id):
        if run_id is not None and not STAMP.fullmatch(run_id):
            raise HTTPException(422,"run_id 应为时间戳编号")
        self.release=None
        if run_id is None or not allowed(RUNS/run_id/"tournament.json").is_file():
            r=release.current()
            if run_id not in (None,r['release_id']):
                raise HTTPException(404,"批次未发布，请刷新")
            self.release=r
            self.folder=release.ARCHIVE
            self.data=read(self.folder/"tournament.json",r["lab_files"]["tournament.json"])
            self.q=self.data["quality"]
            self.day=r["as_of"]
            return
        if not allowed(RUNS).is_dir():
            raise HTTPException(503,"暂无完成的锦标赛")
        ids=[run_id] if run_id else sorted((p.name for p in RUNS.iterdir()
                                           if STAMP.fullmatch(p.name)),reverse=True)
        for name in ids:
            candidate=allowed(RUNS/name/"tournament.json")
            if candidate.is_file():
                self.folder=candidate.parent
                self.data=read(candidate)
                break
        else:
            raise HTTPException(404,"未找到完整的锦标赛")
        self.q=self.data["quality"]
        self.day=self.q["last"]

    def header(self):
        if self.release:
            return dict(run_id=self.release['release_id'],dataset='full',as_of=self.day,
                warnings=['行情取自研究级全量快照。历史 A/B/C/D 回放为旧工程归档，非当前推荐。'])
        return dict(run_id=self.folder.name,dataset=self.q["dataset"],as_of=self.day,
                    warnings=self.data["limitations"])

    def signals(self):
        return read(self.folder/"predictions.json",self.data["checks"].get("predictions_sha256"))

    def key(self,route,execution,capital):
        if capital not in CAPS:
            raise HTTPException(422,"仅支持 100000、200000、300000 元")
        return f"5_{route}_{execution}_{capital}"

    def book(self,key):
        if key not in self.data["results"]:
            raise HTTPException(404,"本批次没有该组合的实验 5 账本")
        return read(self.folder/(key+".json"),self.release["lab_files"][key+".json"] if self.release else None)

    def pilot(self):
        if self.q["dataset"]!="pilot":
            raise HTTPException(503,"采集隔离中，仅提供已归档的小样行情")
        return PILOT


def ruler(close,stop,take):
    bottom=min(stop,close)*.98
    top=max(take,close)*1.02
    def pos(x):
        return round((x-bottom)/(top-bottom),5)
    return dict(low=round(bottom,4),high=round(top,4),entry=close,stop=stop,take=take,
                entry_x=pos(close),stop_x=pos(stop),take_x=pos(take))


@router.get("/today",response_model=s.Today)
def today(run_id:str|None=None,route:s.Route="A",include_market:bool=False):
    run=Run(run_id)
    if run.release:
        return release.today(run,route,include_market)
    context=read(run.folder/"context.json")
    if context["date"]!=run.day:
        raise HTTPException(409,"行情日期不匹配")
    signals={row["route"]:row for row in run.signals() if row["date"]==run.day}
    if route not in signals:
        raise HTTPException(404,"当天无该路线记录")
    selected=signals[route]
    policy=context["weather"]
    light="RED" if policy==0 else "GREEN" if policy>.3 else "YELLOW"
    message={"GREEN":"市场趋势和上涨范围较强","RED":"市场风险较高，先检查持仓",
             "YELLOW":"市场信号不一致，控制风险"}[light]
    budget=dict(zip(("attack","defense","cash"),signals["A"]["mix"])) if "A" in signals else None
    cards=[]
    for sym in sorted(selected["ranks"],key=lambda x:(selected["ranks"][x],-selected["utility"][x])):
        if sym not in context["symbols"]:
            continue
        q=context["symbols"][sym]
        extra=selected["details"].get(sym,{})
        px=round(q["close"],2)
        atr=q["atr"]
        stop=extra.get("stop",max(.01,round(px-2*atr,2)))
        take=extra.get("take",round(px+3*atr,2))
        utility=selected["utility"][sym]
        bucket=selected["buckets"][sym] if route=="A" else "single"
        reason={"A":"长期模型与近期纠错共同评分，观察股价波动是否在预算内。",
                "B":"比较换股价值和成本，分数差距小时减少交易。",
                "C":"比较先涨、先跌和超时的概率，收益预估已扣参考成本。",
                "D":"观察同行强势是否扩散到这只股票，拥挤时降低评分。"}[route]
        if selected["state"] in ("prior","rule"):
            reason="训练历史不足，仅提供规则参考。"
        if utility<=0:
            reason+=" 本次预期未过零，跳过。"
        cards.append(dict(symbol=sym,name=display_names().get(sym),close=px,action="watch" if utility>0 and policy>0 else "skip",
                     reason=reason,ruler=ruler(px,stop,take),
                     professional=dict(rank=selected["ranks"][sym],score=utility,bucket=bucket,
                      risk_state=selected["state"],atr=round(atr,4),up_probability=extra.get("up"),
                      down_probability=extra.get("down"),timeout_probability=extra.get("timeout"),
                      expected_return=extra.get("expected"),industry=extra.get("industry"),
                      diffusion=extra.get("diffusion"),horizon=extra.get("horizon"))))
        if len(cards)>=5:
            break
    brief=dict(mode="rule",text=f"{run.day} 历史回放。{message}。仅使用本地量价模型，未核查公告或新闻。",
               sources=["context.json","predictions.json"])
    # An optional, independently archived briefing must match the selected close.
    archive=allowed(run.folder/"briefing.json")
    if archive.is_file():
        item=read(archive)
        if item.get("date")==run.day and item.get("text") and item.get("mode")=="ai":
            brief=dict(mode="ai",text=item["text"],sources=item.get("sources",[]))
    return dict(**run.header(),route=route,state=selected["state"],cards=cards,briefing=brief,
                market=snapshot(run,context,signals,allowed) if include_market else None,
                budget=budget,weather=dict(light=light,ceiling=policy,message=message))


def fee_table(day,price,shares):
    raw=cents(price)
    if raw<1:
        raise HTTPException(422,"股价至少为 0.01 元")
    buy=(raw*10010+5000)//10000*shares
    sell=(raw*9990+5000)//10000*shares
    bc,_,bt=fees(day,buy,False)
    sc,stamp,st=fees(day,sell,True)
    debit=buy+bc+bt
    return [dict(capital=c,date=day,price=raw/100,shares=shares,buy_commission=bc/100,
                 sell_commission=sc/100,stamp=stamp/100,transfer=(bt+st)/100,
                 slippage=(buy-sell)/100,roundtrip_cost=(debit-sell+sc+stamp+st)/100,
                 debit=debit/100,affordable=debit<=100*c,breaches_limit=raw*shares>20*c) for c in CAPS]


def checkpoints(run):
    rows=[]
    for day in (20,60):
        file=allowed(run.folder/"F"/f"snapshot_{day}.json")
        if file.is_file():
            snap=read(file)
            rows.append(dict(session=day,state="sealed",date=snap["date"],digest=snap["digest"]))
        else:
            state="not_enrolled" if run.data.get("sealed")=="not enrolled" else "pending"
            rows.append(dict(session=day,state=state,date=None,digest=None))
    return rows


@router.get("/ledger",response_model=s.Ledger)
def ledger(run_id:str|None=None,capital:int=200000,route:s.Route="A",execution:s.Policy="E1",
           price:float=Query(25,ge=.01,le=100000,allow_inf_nan=False),
           shares:int=Query(1000,ge=100,le=10000000,multiple_of=100),fee_date:date|None=None):
    run=Run(run_id)
    book=run.book(run.key(route,execution,capital))
    last=book["daily"][-1]
    holdings=[]
    for sym,(qty,mark) in last["holdings"].items():
        weight=qty*mark/max(1,last["nav"])
        stop=last.get("stops",{}).get(sym)
        alerts=[]
        if weight>.20:
            alerts.append("单票超过总资产 20%")
        if stop is not None and mark<=stop:
            alerts.append("已触及模拟止损线，复核下一交易日能否卖出")
        if stop is None:
            alerts.append("无止损快照，需复核")
        holdings.append(dict(symbol=sym,name=display_names().get(sym),shares=qty,mark=mark/100,value=qty*mark/100,
                             weight=weight,stop=stop/100 if stop is not None else None,alerts=alerts))
    review={"E0":"持满五个交易日后复核开盘退出","E1":"每日收盘检查排名缓冲和跟踪止损",
            "E2":"每周最后一个交易日复核，止损每日检查"}[execution]
    return dict(**run.header(),route=route,execution=execution,capital=capital,nav=last["nav"]/100,
                cash=last["cash"]/100,holdings=holdings,checkpoints=checkpoints(run),
                reminders=[review,"当日新买份额不可当日卖出","单票纪律红线 20%，停牌和跌停可能延迟退出"],
                fees=fee_table(fee_date.isoformat() if fee_date else run.day,price,shares))


def comparison(run,route,execution,capital,offset,limit):
    key=run.key(route,execution,capital)
    table=run.data["results"].get(key,{})
    history=table.get("history",{})
    info=run.data.get("comparison",{}).get(route,{})
    disabled=info.get("available") is False
    state="absent" if not history else "inactive" if disabled else "simulated"
    book=run.book(key) if history else dict(daily=[],orders=[])
    peak=capital*100
    curve=[]
    for d in book["daily"]:
        peak=max(peak,d["nav"])
        curve.append(dict(date=d["date"],nav=d["nav"]/100,drawdown=1-d["nav"]/peak,
                          turnover=d["turnover"],exposure=d["exposure"]))
    papers=[]
    for k in "ABCDE":
        paper=table.get(k)
        status="missing" if not paper else "unavailable" if disabled else (
               "graded" if run.q["tier1"] and not any("冷启动" in x for x in paper["failures"]) else "diagnostic")
        papers.append(dict(paper=k,status=status,score=paper["score"] if paper and not disabled else None,
                           failures=paper["failures"] if paper else []))
    replay=[dict(date=o["day"],symbol=o["symbol"],name=display_names().get(o["symbol"]),side=o["side"],reason=o["reason"],status=o["status"],
                 shares=o.get("qty",0),price=o["price"]/100 if "price" in o else None,
                 commission=o.get("commission",0)/100,transfer=o.get("transfer",0)/100,
                 stamp=o.get("stamp",0)/100) for o in book["orders"][offset:offset+limit]]
    return dict(route=route,state=state,curve=curve,papers=papers,total_orders=len(book["orders"]),
                replay=replay,net=history.get("net") if not disabled else None,
                drawdown=history.get("drawdown"),turnover=history.get("turnover"))


@router.get("/lab",response_model=s.Lab)
def lab(run_id:str|None=None,capital:int=200000,execution:s.Policy="E1",
        offset:int=Query(0,ge=0),limit:int=Query(30,ge=1,le=500)):
    run=Run(run_id)
    return dict(**run.header(),capital=capital,execution=execution,offset=offset,limit=limit,
                comparisons=[comparison(run,r,execution,capital,offset,limit) for r in ROUTES])


def pilot_files(run,symbol):
    # No SQLite handle. Task IDs are resolved only in the pilot canonical snapshot.
    root=run.pilot()
    folder=allowed(root/"canonical")
    for file in sorted(folder.glob("*.parquet")):
        if not file.stem.isdigit():
            continue
        table=pq.ParquetFile(allowed(file))
        if table.read(columns=["symbol"])[0][0].as_py()==symbol:
            return table.read().to_pylist(),allowed(root/"events"/file.name)
    raise HTTPException(404,"小样中无此证券")


@router.get("/stocks/{symbol}",response_model=s.Stock)
def stock(symbol:str=Param(pattern=r"^[0-9]{6}\.(SH|SZ)$"),run_id:str|None=None,
          adjust:Literal["qfq","raw"]="qfq"):
    run=Run(run_id)
    if run.release:
        return release.stock(run,symbol,adjust)
    bars,event_file=pilot_files(run,symbol)
    bars=[v for v in bars if v["date"]<=run.day]
    if not bars:
        raise HTTPException(404,"该日之前无行情")
    ev=[]
    valid={r["date"]:r["ex_check"] is True and r["event_agreement"] is True for r in bars}
    if event_file.exists():
        for item in pq.ParquetFile(event_file).read().to_pylist():
            v=json.loads(item["payload"])
            if item["source"]=="xdxr" and v.get("category")==1 and item["date"]<=run.day:
                ev.append(dict(date=item["date"],cash_per_share=round((v.get("fenhong") or 0)/10,6),
                               bonus_per_share=round((v.get("songzhuangu") or 0)/10,6),
                               verified=valid.get(item["date"],False)))
    marked={v["date"] for v in ev}
    candles=[]
    anchor=bars[-1]["event_factor"]
    for v in bars:
        factor=1 if adjust=="raw" else (v["event_factor"]/anchor if anchor and v["event_factor"] else None)
        prices={k:round(v[k]*factor,4) if factor else None for k in ("open","high","low","close")}
        candles.append(dict(date=v["date"],**prices,volume=v["volume"],amount=v["amount"],event=v["date"] in marked))
    series={v["date"]:dict.fromkeys(ROUTES) for v in bars}
    for x in run.signals():
        if x["date"] in series:
            series[x["date"]][x["route"]]=x["utility"].get(symbol)
    base=run.header()
    if not anchor and adjust=="qfq":
        base["warnings"]=[*base["warnings"],"末日复权链未通过，价格保留为空，请切换原价。"]
    return dict(**base,symbol=symbol,name=display_names().get(symbol),adjust=adjust,candles=candles,events=ev,
                history=[dict(date=d,scores=v) for d,v in series.items()])


@router.get("/data/status",response_model=s.DataStatus)
def status(run_id:str|None=None):
    run=Run(run_id)
    audit=read(allowed(PILOT/"harvest_audit.json")) if run.q["dataset"]=="pilot" else {}
    if run.release:
        audit=dict(sources=run.release['sources'],calendar_coverage=run.release['coverage']['rate'])
    sources=[]
    for name,v in audit.get("sources",{}).items():
        n=v.get("requested_shards",0)
        good=v.get("ok_shards",0)
        trips=v.get("trips",0)
        state="tripped" if trips else "not_probed" if not n else "ok" if good==n else "partial"
        sources.append(dict(source=name,status=state,attempted=n,successful=good,circuits=trips,
                            rate=v.get("ok_per_second")))
    return dict(**run.header(),full_status="isolated",last_bar=run.day,stocks=run.q["stocks"],
                sessions=run.q["days"],coverage=audit.get("calendar_coverage"),tier1=bool(run.release) or run.q["tier1"],
                sources=sources,config=dict(capitals=CAPS,cap=run.data["settings"]["cap"],
                execution=["E0","E1","E2"],slip_bps=10,minimum_commission=5,commission_bps=3,
                gate=run.data["settings"]["gate"]))

@router.get("/release/lab-years",include_in_schema=False)
def archived_years(run_id:str,capital:int=200000,execution:s.Policy="E1"):
    run=Run(run_id)
    result={}
    for route in ROUTES:
        last=capital*100
        years={}
        for row in run.book(run.key(route,execution,capital))['daily']:
            y=row['date'][:4]
            if y not in years:
                initial=peak=last
                years[y]={'mdd':0.}
            last=row['nav']
            peak=max(peak,last)
            years[y].update(mdd=max(years[y]['mdd'],1-last/peak),net=last/initial-1,end=row['date'])
        result[route]=years
    return dict(**run.header(),years=result)
