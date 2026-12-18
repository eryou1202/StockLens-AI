"""Export one coherent set of validated GET responses. No network server required."""
import argparse
import asyncio
import json
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import FastAPI

from .router import Run,router

DOCS=Path(__file__).resolve().parents[3]/"docs"
SAMPLES=DOCS/"samples_v3"


async def get(app,path,params=None,method="GET"):
    """In-process HTTP exchange including FastAPI validation and middleware."""
    sent=[]
    received=False
    async def receive():
        nonlocal received
        if not received:
            received=True
            return {"type":"http.request","body":b"","more_body":False}
        await asyncio.Event().wait()

    async def send(message):
        sent.append(message)

    await app(dict(type="http",asgi={"version":"3.0","spec_version":"2.4"},
                   http_version="1.1",method=method,scheme="http",path=path,
                   raw_path=path.encode(),query_string=urlencode(params or {}).encode(),
                   root_path="",headers=[(b"host",b"127.0.0.1")],
                   client=("127.0.0.1",12345),server=("127.0.0.1",8000)),receive,send)
    body=b"".join(x.get("body",b"") for x in sent if x["type"]=="http.response.body")
    return sent[0]["status"],json.loads(body)


GLOSSARY={
 "as_of":"这份报告使用到哪个收盘日。历史回放不代表今天的行情。",
 "research_only":"模拟研究，不会把任何操作发送到证券账户。",
 "attack":"冲刺仓，波动可能较大，行情不利时也可能出现明显亏损。",
 "defense":"防御仓，优先考虑较小的波动，仍可能亏钱。",
 "cash":"现金比例，留着暂不参与股票波动的资金。",
 "ceiling":"天气规则给出的仓位参考上限，与模型自身预算分开展示。",
 "stop":"止损参考线。触发后仍要等到允许成交的时点，不保证按该价卖出。",
 "take":"止盈参考线。用于回放触发条件，不是承诺收益。",
 "atr":"最近一段时间股价每天通常波动多少元，包含隔夜跳空。",
 "up_probability":"未来观察期内，收盘先到上方目标的估计概率。",
 "down_probability":"未来观察期内，收盘先到下方风险线的估计概率。",
 "timeout_probability":"观察期结束时，上下两条线都没触发的估计概率。",
 "expected_return":"考虑上行、下行、参考费用与冻结摩擦后的估计值，真实成交可能不同。",
 "prior":"成熟样本不足时的规则估计，不能当作模型已验证的胜率。",
 "diffusion":"看同行的强势是否正在传给更多股票。",
 "missing_industry":"缺少当时可知的行业分类，行业路线暂停，不借用现在的分类。",
 "nav":"以元表示的账户净资产，含持仓和应收款。",
 "net":"期末相对初始资金的净变化，已计模拟费用和预计退出开销。",
 "drawdown":"从此前最高净值回落的幅度，越大表示损失越深。",
 "turnover":"当日买入加卖出的金额，除以两倍昨日净资产。越高通常越费钱。",
 "exposure":"实际持有的股票市值占净资产的比例。",
 "commission":"交易服务费，模拟每笔最低收取 5 元。",
 "stamp":"卖出时计入的印花税，回放依据历史日期计算。",
 "transfer":"过户费，按历史日期在买卖两边计算。",
 "slippage":"模拟成交价格与参考价格之间的不利差额。",
 "qfq":"前复权，按选定基日调整早期价格，使除权前后更方便比较。",
 "raw":"当日真实未复权价格，模拟买卖以此为基础。",
 "score":"同一路线内部的排序或考卷得分。不同路线的原始选股分数不可直接相加。",
 "E0":"机械基线，买入持满五个交易日后尝试退出。",
 "E1":"每天复核，排名略降时继续观察，跟随盈利提高止损线。",
 "E2":"按周复核，分批建仓，主选买不到时最早下一交易日考虑候补。",
 "T+1":"今天买入的股票，最早下一交易日才允许卖出。",
 "checkpoint":"前瞻检查点，仅显示冻结记录的存在性，不提前揭示考试收益。",
 "inactive":"没有可执行信号或数据不合格，不能据此声称策略有效。",
 "isolated":"全量采集与页面隔离，此处没有查询采集进程。"
}


async def export(run_id):
    run=Run(run_id)
    if run.q["dataset"]!="pilot":
        raise ValueError("offline fixtures are pilot only")
    app=FastAPI(title="StockLens AI v3 · 只读研究接口",version="3.0.0")
    app.include_router(router)
    SAMPLES.mkdir(parents=True,exist_ok=True)
    files=[]
    def dump(name,obj):
        f=SAMPLES/name
        f.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n","utf8")
        files.append(f)
    calls=[
        ("today","today",{}),("today_c","today",{"route":"C"}),
        ("ledger","ledger",{}),("lab","lab",{"limit":10}),
        ("stock","stocks/600519.SH",{}),("stock_raw","stocks/600519.SH",{"adjust":"raw"}),
        ("data_status","data/status",{})]
    for name,path,params in calls:
        status,obj=await get(app,"/api/v3/"+path,dict(run_id=run.folder.name,**params))
        if status!=200:
            raise ValueError((name,status,obj))
        dump("sample_"+name+".json",obj)
    dump("glossary.json",GLOSSARY)
    dump("openapi.json",app.openapi())
    with ZipFile(DOCS/"v3_frontend_samples.zip","w",compression=ZIP_DEFLATED) as out:
        out.write(DOCS/"v3_frontend_api_contract.md","v3_frontend_api_contract.md")
        for f in files:
            out.write(f,"samples_v3/"+f.name)
    print(run.folder.name,len(files),"files")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",required=True)
    asyncio.run(export(parser.parse_args().run_id))
