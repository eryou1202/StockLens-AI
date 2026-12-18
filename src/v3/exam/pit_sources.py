"""Public metadata only. No market database, no collector imports."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
from urllib.parse import urljoin
import hashlib
import json
import re
import time
from uuid import uuid4

import requests
from bs4 import BeautifulSoup

HOME=Path(__file__).resolve().parents[3]
BASE=HOME/"data/v3_research"
ROOT=BASE/"pit_meta"
RAW=ROOT/"raw"
REFERENCE=BASE/"qualification/reference.json"
CSRC="https://www.csrc.gov.cn/csrc/c100103/common_list.shtml"
SZ="https://www.szse.cn/api/report/ShowReport?SHOWTYPE=xlsx&CATALOGID=SSGSGMXX&TABKEY=tab2"
CN=timezone(timedelta(hours=8))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def safe(f):
    if not f.is_relative_to(ROOT) or ".." in f.parts:
        raise ValueError("metadata directory only")
    path=HOME
    for part in f.relative_to(HOME).parts:
        path=path/part
        if path.is_symlink() or path.is_junction():
            raise ValueError("redirected metadata")
    return f


def save(f,data):
    safe(f)
    if not isinstance(data,bytes):
        data=(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode()
    f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_name(uuid4().hex+".tmp")
    with tmp.open("xb") as handle:
        handle.write(data)
    tmp.replace(f)


class Cache:
    def __init__(self,offline=False):
        self.offline=offline
        self.session=requests.Session()
        self.session.headers.update({"User-Agent":"Mozilla/5.0 StockLens-Research/3.0"})
        self.used={}
        self.last=0

    def get(self,key,url,check=None,form=None):
        path=safe(RAW/key)
        receipt=safe(path.with_name(path.name+".source.json"))
        if receipt.exists():
            meta=json.loads(receipt.read_bytes())
            data=path.read_bytes()
            if meta["url"]!=url or meta.get("form")!=form or sha(data)!=meta["sha256"]:
                raise ValueError("原件或来源不符 "+key)
        else:
            if self.offline:
                raise FileNotFoundError(key)
            for attempt in range(4):
                time.sleep(max(0,.65+self.last-time.monotonic()))
                self.last=time.monotonic()
                try:
                    r=self.session.request("POST" if form else "GET",url,data=form,headers={"Referer":url.split("/",3)[0]+"//"+url.split("/")[2]+"/"},
                                       timeout=(6,18))
                    r.raise_for_status()
                    data=r.content
                    if not data or check and not check(data):
                        raise ValueError("unexpected response "+key)
                    break
                except (requests.ConnectionError,requests.Timeout,requests.HTTPError) as exc:
                    if attempt==3 or exc.response is not None and exc.response.status_code<500:
                        raise
                    time.sleep(2**attempt)
            meta=dict(url=url,form=form,sha256=sha(data),fetched=datetime.now(CN).isoformat(timespec="seconds"))
            save(path,data)
            save(receipt,meta)
            print(key,len(data),flush=True)
        if check and not check(data):
            raise ValueError("缓存内容异常 "+key)
        self.used[key]=meta
        return data


def soup(body):
    return BeautifulSoup(body.decode("utf-8","ignore"),"html.parser")

def csrc(c):
    page=soup(c.get("csrc.html",CSRC))
    out=[]
    for link in reversed(page.select("li a[href]")):
        stamp=link.parent.select_one("span.date")
        if stamp is None or not re.search("20[12]\\d",link.text):
            continue
        pub=stamp.get_text(strip=True)
        url=urljoin(CSRC,link["href"])
        doc=soup(c.get("csrc_"+pub+".html",url))
        files=[urljoin(url,x["href"]) for x in doc.select("a[href]") if
               x["href"].lower().endswith((".pdf",".xls",".xlsx"))]
        if not files:
            raise ValueError("缺附件 "+pub)
        for i,href in enumerate(dict.fromkeys(files)):
            key=f"csrc_{pub}_{i}."+href.rsplit(".",1)[-1]
            c.get(key,href,lambda b:b.startswith((b"%PDF",b"PK",b"\xd0\xcf")))
            out.append((pub,key))
    return out

def notices(cache,year,topic,end):
    url="https://www.cninfo.com.cn/new/hisAnnouncement/query"
    stop=min(end,str(year)+"-12-31")
    records=[]
    for i in range(1,101):
        sz=topic=="szipo"
        form=dict(pageNum=i,pageSize=30,column="szse" if sz else "sse",tabName="fulltext",plate="sz" if sz else "sh",
                  searchkey={"warning":"风险警示","exit":"退市整理期","ipo":"上市公告书","szipo":"上市公告书"}[topic],
                  seDate=f"{year}-01-01~{stop}",isHLtitle="true",stock="",secid="",
                  category="",trade="",sortName="",sortType="")
        key=f"notices/{topic}_{stop}_{i}.json"
        data=cache.get(key,url,lambda b:b"totalAnnouncement" in b,form)
        z=json.loads(data)
        records.extend(z["announcements"] or [])
        if len(records)>=z["totalAnnouncement"] or not z["announcements"]:
            break
    if not records or len(records)!=z["totalAnnouncement"] or len({
            (r["secCode"],r["announcementId"]) for r in records})!=len(records):
        raise ValueError("分页不全或重复 "+key)
    return records

def capco(c):
    host="https://www.capco.org.cn/"
    html=c.get("capco_home.html",host)
    path=soup(html).select_one('script[src*="assets/index-"]')["src"]
    js=c.get("capcoapp.js",urljoin(host,path)).decode()
    urls=re.findall('title:"([^"]+)",articleUrl:"(zsxfb/hyfl/hyfljg/[^"]+)",date:"([^"]+)"',js)
    out=[]
    for _,link,day in sorted(urls,key=lambda x:x[2]):
        if day<"2024":
            continue
        page=c.get("capco_"+day+".js",host+"dataFile/"+link).decode()
        href=next(url for url in re.findall(r'https://sp.capco.org.cn:82/[^"<> ]+?\.pdf',page,re.I)
                  if "gupiaodaima" in url)
        key=f"capco_{day}.pdf"
        c.get(key,href,lambda b:b.startswith(b"%PDF"))
        out.append((day,key))
    if len(out)<7:
        raise ValueError("中上协附件不全")
    return out

def announcement_list(c,end):
    rows={}
    for topic in ("warning","exit"):
        for year in range(2017 if topic=="warning" else 2018,int(end[:4])+1):
            for row in notices(c,year,topic,end):
                if re.fullmatch(r"6\d{5}",row["secCode"]):
                    rows[row["secCode"],row["announcementId"]]=row
    return list(rows.values())


def title(r):
    return re.sub("<.*?>","",r["announcementTitle"]).replace(" ","")


def supplement(r):
    line=title(r)
    return bool(re.search("实施|撤销",line) and "提示" in line
                and not re.search("申请|进展|可能|事项|专项|意见|不予|触及|回复|核查|审计|风险提示|预计|继续|符合",line))


def transition(r):
    if supplement(r):
        return True
    line=title(r)
    if re.search("可能|申请|进展|提示|风险说明|专项|回复|核查|问询|审计|异议|意见|不存在|符合|进度|风险事项|承诺|完成整改|不予|预计|说明书|交易的第",line):
        return False
    return bool(re.search(r"(实施|撤销|撤消|取消|变更|被戴|摘除|解除|调整|叠加).*风险警示|风险警示.*(撤销|实施|复牌|变更)|进入退市整理期",line))


def pdf(c,r):
    path=r["adjunctUrl"]
    if not re.fullmatch(r"finalpage/[\d-]+/[\w.-]+\.pdf",path,re.I):
        raise ValueError(path)
    return c.get("disclosures/"+r["announcementId"]+".pdf","https://static.cninfo.com.cn/"+path,
                 lambda b:b.startswith(b"%PDF"))

def fetch_notices(rows):
    """Bounded public disclosure downloads. No retries on 4xx or challenge pages."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    state=threading.local()
    stop=threading.Event()
    lock=threading.Lock()
    last=[0.]
    def worker(r):
        if not hasattr(state,"cache"):
            state.cache=Cache()
        if stop.is_set():
            return
        if not (RAW/"disclosures"/(r["announcementId"]+".pdf.source.json")).is_file():
            with lock:
                time.sleep(max(0,last[0]+.36-time.monotonic()))
                last[0]=time.monotonic()
        try:
            pdf(state.cache,r)
        except Exception as e:
            print("无法获取",r["announcementId"],str(e)[:150],flush=True)
            if isinstance(e,ValueError) or getattr(getattr(e,"response",None),"status_code",0) in (403,429):
                stop.set()
    unique={r["announcementId"]:r for r in rows}
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(worker,unique.values()))
