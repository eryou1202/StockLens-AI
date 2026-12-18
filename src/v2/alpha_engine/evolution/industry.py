"""Dated CNINFO classification changes. Never use latest registry values in replay."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import threading
import time

import pandas as pd
import requests

from ...data_hub.parquet_store import ROOT, Store, atomic, save_json
from ...data_hub.symbol_registry import Registry

FILE = ROOT/"meta/industry_history.parquet"
CACHE = ROOT/"meta/industry_sources"


def download(symbols, end):
    import akshare.stock.stock_industry_cninfo as cn
    js = cn.py_mini_racer.MiniRacer()
    js.eval(cn._get_file_content_ths("cninfo.js"))
    local = threading.local()
    lock = threading.Lock()
    def retrieve(symbol):
        path = CACHE / (symbol+".json")
        if path.exists() and json.loads(path.read_text("utf8"))["end"] == end:
            return True
        if not hasattr(local, "session"):
            local.session = requests.Session()
        for attempt in range(3):
            try:
                with lock:
                    code = js.call("getResCode1")
                resp = local.session.post("https://webapi.cninfo.com.cn/api/stock/p_stock2110",
                    params=dict(scode=symbol[:6],sdate="1990-01-01",edate=end),
                    headers={"Accept-Enckey":code,"Referer":"https://webapi.cninfo.com.cn/",
                             "Accept-Encoding":"gzip, deflate"}, timeout=9)
                resp.raise_for_status()
                records = resp.json()["records"]
                save_json(path,dict(end=end,records=[{k:r.get(k) for k in
                    ("VARYDATE","F001V","F002V","F004V","F006V","SECNAME")} for r in records
                    if r["SECCODE"]==symbol[:6]]))
                return True
            except Exception:
                time.sleep(1+attempt)
        return False
    failed = 0
    with ThreadPoolExecutor(6) as pool:
        for i,ok in enumerate(pool.map(retrieve,symbols,buffersize=60),1):
            failed += int(not ok)
            if i%250==0: print("industry",i,len(symbols),failed,flush=True)


def materialize():
    reg = Registry()
    items = []
    for s,r in reg.rows.items():
        path = CACHE/(s+".json")
        if not path.exists(): continue
        for row in json.loads(path.read_text("utf8"))["records"]:
            name = row["F006V"] or row["F004V"]
            std = row["F002V"] or ""
            if not name or not row["VARYDATE"]: continue
            priority = 3 if "证监会" in std or "上市公司协会" in std else 2 if "申银万国" in std else 1
            items.append((s,row["VARYDATE"][:10],name,std,priority))
    df = pd.DataFrame(items,columns=["symbol","effective","industry","standard","priority"])
    df = df.sort_values(["symbol","effective","priority"])
    df = df[df.priority == df.groupby("symbol").priority.cummax()].drop_duplicates(["symbol","effective"],keep="last")
    if not len(df): raise RuntimeError("no industry records")
    for t in df.drop_duplicates("symbol",keep="last").itertuples():
        reg.rows[t.symbol].update(industry=t.industry,industry_source=t.standard,industry_since=t.effective)
    atomic(FILE,lambda p:df.to_parquet(p,index=False))
    reg.save()
    print(df.symbol.nunique(),df.standard.value_counts().head(8))
    print("missing",[(s,r["name"]) for s,r in reg.rows.items() if r["industry"]=="Unknown"][:10])


if __name__ == "__main__":
    reg = Registry()
    end = json.loads((ROOT/"app_state/daily_bundle.json").read_text("utf8"))["date"]
    download(sorted(reg.rows,key=lambda s:reg.rows[s]["status"]=="delisted"),end)
    materialize()
