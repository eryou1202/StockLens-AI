"""Independent SSE and SZSE public disclosures. Own cache, no market store imports."""
import hashlib
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import requests

HOME=Path(__file__).resolve().parents[3]
ROOT=HOME/"data"/"v3_research"/"qualification"
CN=timezone(timedelta(hours=8))
SZ="https://www.szse.cn/api/report/"
SSE="https://query.sse.com.cn/"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path):
    # Reject escaping paths before accessing them, including junctions.
    if ".." in path.parts or not path.is_relative_to(ROOT):
        raise ValueError("仅允许独立资格目录")
    p=HOME
    for item in path.relative_to(HOME).parts:
        p=p/item
        if p.is_symlink() or p.is_junction():
            raise ValueError("拒绝重定向路径")
    return path


def atomic(path,data):
    checked(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(uuid4().hex+".tmp")
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def encode(obj):
    return (json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode()


# Effective dates from issuer implementation notices, not from trade history.
RENAMES=(
    ("000022.SZ","001872.SZ","2018-12-26","2018-12-26/1205690369.PDF"),
    ("000043.SZ","001914.SZ","2019-12-16","2019-12-16/1207164397.PDF"),
    ("300114.SZ","302132.SZ","2025-02-17","2025-02-15/1222544408.PDF"),
)
CDR="https://www.sse.com.cn/disclosure/announcement/listing/c/c_20201027_5242851.shtml"
SINA="https://finance.sina.com.cn/realstock/company/klc_td_sh.txt"


class Archive:
    def __init__(self,version=None,offline=False):
        self.version=version or datetime.now(CN).date().isoformat()
        if datetime.fromisoformat(self.version).date().isoformat()!=self.version:
            raise ValueError("归档版本应为 YYYY-MM-DD")
        self.offline=offline
        self.folder=checked(ROOT/"raw_sources"/self.version)
        self.receipts={}
        self.session=requests.Session()
        self.session.headers.update({"User-Agent":"Mozilla/5.0 StockLens-Research/3.0"})
        self.last=0

    def get(self,key,url,params,ext="json"):
        receipt=checked(self.folder/(key+".receipt.json"))
        endpoint=requests.Request("GET",url,params=params).prepare().url
        if receipt.is_file():
            meta=json.loads(receipt.read_bytes())
            if meta["url"]!=endpoint:
                raise ValueError("来源参数变化，请使用新的归档版本 "+key)
            body=checked(self.folder/(key+"."+ext)).read_bytes()
            if sha(body)!=meta["sha256"]:
                raise ValueError("原件哈希异常 "+key)
        else:
            if self.offline:
                raise FileNotFoundError(key)
            ref={"query.sse.com.cn":"https://www.sse.com.cn/assortment/stock/list/share/",
                 "www.sse.com.cn":"https://www.sse.com.cn/",
                 "static.cninfo.com.cn":"https://www.cninfo.com.cn/",
                 "finance.sina.com.cn":"https://finance.sina.com.cn/"}.get(url.split("/")[2],"https://www.szse.cn/")
            for attempt in range(4):
                time.sleep(max(0,.65+self.last-time.monotonic()))
                self.last=time.monotonic()
                try:
                    r=self.session.get(endpoint,headers={"Referer":ref},timeout=(6,20))
                    r.raise_for_status()
                    body=r.content
                    if ext=="pdf" and not body.startswith(b"%PDF-"):
                        raise ValueError("公告原件无效 "+key)
                    if ext=="html" and b"689009" not in body:
                        raise ValueError("存托凭证原件无效")
                    if ext=="txt" and b"=" not in body:
                        raise ValueError("复核日历无效")
                    if ext=="xlsx" and not body.startswith(b"PK"):
                        raise ValueError(key+" 非交易所工作簿")
                    if ext=="json" and not isinstance(json.loads(body),dict):
                        raise ValueError(key+" 意外响应")
                    break
                except (requests.ConnectionError,requests.Timeout,requests.HTTPError) as exc:
                    if attempt==3 or (exc.response is not None and exc.response.status_code<500):
                        raise
                    time.sleep(2**attempt)
            meta=dict(url=endpoint,version=self.version,sha256=sha(body),
                      fetched_at=datetime.now(CN).isoformat(timespec="seconds"),
                      agency={"query.sse.com.cn":"SSE","www.sse.com.cn":"SSE","www.szse.cn":"SZSE",
                              "static.cninfo.com.cn":"CNINFO","finance.sina.com.cn":"SINA"}[url.split("/")[2]],file=key+"."+ext)
            atomic(self.folder/meta["file"],body)
            atomic(receipt,encode(meta))
            print("已归档",key,len(body),flush=True)
        self.receipts[key]=meta
        return body

    def month(self,ym):
        return json.loads(self.get("calendar_"+ym,SZ+"exchange/onepersistenthour/monthList",
                                   {"month":ym}))["data"]

    def sz(self,ended):
        return self.get("sz_delisted" if ended else "sz_listed",SZ+"ShowReport",
                        dict(SHOWTYPE="xlsx",CATALOGID="1793_ssgs" if ended else "1110",
                             TABKEY="tab2" if ended else "tab1"),"xlsx")

    def sh(self,segment):
        ended=segment=="delisted"
        params={"STOCK_TYPE":"1,2,8" if ended else segment,"REG_PROVINCE":"","CSRC_CODE":"",
                "STOCK_CODE":"","sqlId":"COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L",
                "COMPANY_STATUS":"3" if ended else "2,4,5,7,8","type":"inParams",
                "isPagination":"true","pageHelp.cacheSize":"1","pageHelp.beginPage":"1",
                "pageHelp.pageSize":"10000","pageHelp.pageNo":"1","pageHelp.endPage":"1"}
        route="commonQuery.do" if ended else "sseQuery/commonQuery.do"
        obj=json.loads(self.get("sh_"+segment,SSE+route,params))
        rows=obj["result"]
        if not rows or len(rows)!=int(obj["pageHelp"]["total"]):
            raise ValueError("上交所返回截断 "+segment)
        return rows
