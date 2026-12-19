"""Single-threaded immutable ETF evidence cache, independent of equity feeds."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
from uuid import uuid4

import requests

BASE=Path(__file__).resolve().parents[3]/"data/v3_research"
ROOT=BASE/"etf_base"
CALENDAR=BASE/"qualification/reference.json"
BUCKETS={
    "broad":["510300.SH","510500.SH","512100.SH","159915.SZ"],
    "dividend":["510880.SH","512890.SH"],
    "gold":["518880.SH"],
    "bond_cash":["511010.SH","511260.SH","511880.SH"],
    "overseas":["513100.SH","513500.SH","159920.SZ","513180.SH"]}
SYMBOLS={s:g for g,ss in BUCKETS.items() for s in ss}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(o):
    return (json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+"\n").encode()


def safe(p):
    if not p.is_relative_to(ROOT) or ".." in p.parts:
        raise ValueError("ETF 路径越界")
    node=BASE
    for part in p.relative_to(BASE).parts:
        node/=part
        if node.is_symlink() or node.is_junction():
            raise ValueError("重定向路径")
    return p


def write(p,raw):
    safe(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()!=raw:
            raise ValueError("拒绝改写已存文件 "+str(p))
        return
    temp=p.with_name(uuid4().hex+".tmp")
    with temp.open("xb") as stream:
        stream.write(raw)
    temp.rename(p)


def urls(s):
    code=s[:6]
    sina="https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    return dict(events=f"https://fundf10.eastmoney.com/fhsp_{code}.html",
                sina=f"{sina}?symbol={s[-2:].lower()}{code}&scale=240&ma=no&datalen=6000")


class Cache:
    def __init__(self,offline):
        self.session=requests.Session()
        self.offline=offline
        self.last=0.
        self.used={}

    def get(self,key,url,check):
        receipt=safe(ROOT/"raw"/(key+".json"))
        if receipt.exists():
            meta=json.loads(receipt.read_bytes())
            data=safe(ROOT/"raw"/(meta["sha256"]+".bin")).read_bytes()
            if meta["url"]!=url or sha(data)!=meta["sha256"]:
                raise ValueError("原件不符 "+key)
        else:
            if self.offline:
                raise FileNotFoundError(key)
            for attempt in range(3):
                time.sleep(max(0,self.last+1.6-time.monotonic()))
                self.last=time.monotonic()
                try:
                    r=self.session.get(url,timeout=(6,18))
                    r.raise_for_status()
                    data=r.content
                    if not check(data):
                        raise ValueError("响应不完整 "+key)
                    break
                except (requests.Timeout,requests.ConnectionError,requests.HTTPError) as e:
                    if attempt==2 or e.response is not None and e.response.status_code<500:
                        raise
                    time.sleep(4*(attempt+1))
            meta=dict(url=url,sha256=sha(data),bytes=len(data),
                      fetched=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            write(ROOT/"raw"/(meta["sha256"]+".bin"),data)
            write(receipt,encode(meta))
            print(key,len(data),flush=True)
        self.used[key]=meta
        return data


def collect(cache,end):
    checks={"sina":lambda b:isinstance(json.loads(b),list) and len(json.loads(b))>100,
            "events":lambda b:"分红" in b.decode("utf8","ignore")}
    evidence={}
    for s in SYMBOLS:
        for k,url in urls(s).items():
            evidence[s+"_"+k]=cache.get(s+"_"+k,url,checks[k])
    cache.session.headers["Referer"]="https://fundf10.eastmoney.com/"
    for code in ("511260","159920","511880"):
        url=f"https://api.fund.eastmoney.com/f10/JJGG?fundCode={code}&pageIndex=1&pageSize=50&type=2"
        notices=json.loads(cache.get(code+"_notice",url,lambda b:bool(json.loads(b)["Data"])))
        for row in notices["Data"]:
            published=row["PUBLISHDATEDesc"]
            if "2018-01-01"<=published<=end and published!="2026-12-17":
                key=row["ID"]
                if not key.startswith("AN") or not key[2:].isdigit():
                    raise ValueError(key)
                evidence[code+"_"+published]=cache.get(key,f"https://pdf.dfcfw.com/pdf/H2_{key}_1.pdf",
                                                       lambda b:b.startswith(b"%PDF"))
    for key,suffix in [("510500_split","2022-08-23/510500_20220823_1_aMMa3ZNB.pdf"),
                       ("512100_split","2022-09-05/512100_20220905_1_UJdHwEYe.pdf"),
                       ("511010_listing","2025-02-14/511010_20250214_VCP1.pdf")]:
        evidence[key]=cache.get(key,"https://www.sse.com.cn/disclosure/fund/announcement/c/new/"+suffix,
                                lambda b:b.startswith(b"%PDF"))
    return evidence
