from datetime import date
import os
import re
import subprocess
import sys
from threading import Lock, Thread
from uuid import uuid4

from fastapi import FastAPI, HTTPException, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import schema as s, views
from ...v3.api.router import router as research_api
from ...v3.api.etf_board import router as etf_api
from ...v3.operations.api import router as operations_api
from ..data_hub.parquet_store import ROOT, Store
from ..data_hub.symbol_registry import Registry
from ..ui_app import portfolio_store as ledger

app = FastAPI(title="StockLens AI", version="2.1.0", description="本地研究和记账，收盘模型与可选盘中展示分离。")
origin = r"https?://(localhost|127\.0\.0\.1|\[::1\])(:[0-9]+)?"
app.add_middleware(CORSMiddleware, allow_origin_regex=origin, allow_methods=["GET","POST"],
                   allow_headers=["Content-Type"])
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost","127.0.0.1","testserver"])
api = APIRouter(prefix="/api/v2")


@app.middleware("http")
async def local_only(request, call_next):
    source = request.headers.get("origin")
    if request.method == "POST" and source and not re.fullmatch(origin, source):
        return JSONResponse({"detail":"仅允许本机来源"}, status_code=403)
    return await call_next(request)


@app.exception_handler(FileNotFoundError)
async def missing(request, exc):
    return JSONResponse({"detail":"本地数据未就绪"}, status_code=503)


@api.get("/health")
def health() -> s.Health:
    b = views.bundle()
    from ..ai_briefing.coach import config
    api, _, key = config()
    state = b.get("deepseek_briefing",{}).get("status","unconfigured") if key else "unconfigured"
    active = "api.deepseek.com" in api and state=="ready"
    return s.Health(status="ok",date=b["date"],model=b["model"],deepseek_enabled=active,
                    deepseek_status=state if not key or "api.deepseek.com" in api else "compatible_"+state)


api.get("/today",response_model=s.Today)(views.today)
api.get("/backtest",response_model=s.Backtest)(views.backtest)
api.get("/pro/overview",response_model=s.Pro)(views.overview)


@api.get("/portfolio")
def portfolio() -> s.Portfolio:
    b = views.bundle()
    lots, sales = ledger.journal(ROOT)
    day = b["date"]
    quotes = dict(b["quotes"])
    if lots:
        frame = Store(ROOT).read(day, day, ["symbol","close","is_suspended"])
        for row in frame.itertuples():
            if row.symbol not in quotes and row.close > 0:
                quotes[row.symbol] = dict(close=row.close, suspended=bool(row.is_suspended))
    holdings = []
    live = ledger.presentation([x["symbol"] for x in lots],day)
    for lot in lots:
        q = quotes.get(lot["symbol"])
        if lot["entered"] > day or (q and q.get("stale")):
            q = None
        fields = live[lot["symbol"]]
        q = ledger.mark(q,fields)
        row = ledger.status(lot, q, b["sessions"], date.today().isoformat())
        if not q or not q.get("close"):
            row.update(current=None, value=None, pnl=None, pnl_pct=None, progress=None)
        else:
            row.update(pnl_pct=100*(row["current"]/lot["price"]-1),
                       progress=min(1,max(0,(row["current"]-lot["stop"])/(lot["target"]-lot["stop"]))))
        holdings.append(s.Holding(**row,**fields))
    return s.Portfolio(date=day, holdings=holdings, sales=sales, closed_count=len(sales),
                       realized_pnl=sum(t["pnl"] for t in sales),
                       win_rate=sum(t["pnl"]>0 for t in sales)/len(sales) if sales else None)


@api.post("/portfolio/calc")
def calc(item: s.Calc) -> s.Size:
    if item.stop >= item.price:
        raise HTTPException(422,"止损价应低于买入价")
    lots = portfolio().holdings
    amounts = [(x.symbol, x.value if x.value is not None else x.price*x.remaining) for x in lots]
    return s.Size(**ledger.size(item.total,item.price,item.stop,views.bundle()["weather"]["max_position_pct"],
                                sum(v for _,v in amounts),sum(v for k,v in amounts if k==item.symbol),
                                symbol=item.symbol))


@api.post("/portfolio/buy")
def buy(item: s.Buy) -> s.Receipt:
    row = Registry(ROOT).rows.get(item.symbol)
    if not row:
        raise HTTPException(422,"代码不在注册表")
    try:
        key = ledger.buy(item.symbol,row["name"],item.date.isoformat(),item.price,item.qty,
                         round(item.price*.93,2),round(item.price*1.15,2),ROOT)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    return s.Receipt(id=key)


@api.post("/portfolio/sell")
def sell(item: s.Sell) -> s.Receipt:
    try:
        key = ledger.sell(item.lot_id,item.date.isoformat(),item.price,item.qty,ROOT)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    if item.review:
        from ..ai_briefing.coach import review
        record=next(r for r in ledger.journal(ROOT)[1] if r["id"]==key)
        text,state=review(record,ROOT)
        return s.Receipt(id=key,review=text,review_status=state)
    return s.Receipt(id=key)


jobs = {}
guard = Lock()


def execute(job):
    try:
        with subprocess.Popen([sys.executable,"-X","utf8","-u","scripts/v2_daily_pipeline.py"],
                              cwd=ROOT.parents[1], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace",
                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
            for line in proc.stdout:
                if line.startswith(("STEP ","basic ","bars_daily ","indices_daily ","registry=")):
                    with guard:
                        job.logs = (job.logs+[line.strip()])[-100:]
                        if line.startswith("STEP "):
                            job.progress = int(line.split()[1])
            success = proc.wait() == 0
    except OSError:
        success = False
    with guard:
        job.status = "succeeded" if success else "failed"
        if success:
            job.progress = 100
        else:
            job.logs.append("更新失败，请核对本地数据及网络。")


@api.post("/ops/run-daily",status_code=202)
def run_daily() -> s.Job:
    with guard:
        for job in jobs.values():
            if job.status == "running":
                return job.model_copy(deep=True)
        job = s.Job(job_id=uuid4().hex, status="running",progress=0,logs=[])
        jobs[job.job_id] = job
        Thread(target=execute,args=(job,),daemon=True).start()
        return job.model_copy(deep=True)


@api.get("/ops/status/{job_id}")
def status(job_id: str) -> s.Job:
    with guard:
        if job_id not in jobs:
            raise HTTPException(404,"任务不存在或服务已重启")
        return jobs[job_id].model_copy(deep=True)


app.include_router(api)
app.include_router(research_api)
app.include_router(etf_api)
app.include_router(operations_api)
