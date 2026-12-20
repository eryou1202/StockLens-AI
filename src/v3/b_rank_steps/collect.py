"""Download only dated public disclosure originals to this run."""
from datetime import date,timedelta
import sys,time,re
import requests
from .protocol import OUTPUT,SOURCE,read,digest,save

WINDOWS="""600270 20181212 20181228
600393 20230608 20230718
600723 20210915 20211022
000418 20190507 20190621
002503 20230522 20230811
000982 20240621 20240812
000413 20240430 20240709
000413 20240814 20241011
000836 20240617 20240812
600277 20240621 20240718
000040 20240430 20240709
000040 20250331 20250430
002288 20240626 20240819
002435 20240701 20240815
688311 20261215 20261217"""
URL="https://www.cninfo.com.cn/new/hisAnnouncement/query"

def collect(path,windows=WINDOWS,actions=False):
    root=path/"disclosures"
    root.mkdir(exist_ok=True)
    ids={r["code"]:r["orgId"] for r in read(SOURCE/"szse_stock.json")["stockList"]}
    session=requests.Session()
    session.trust_env=False
    session.headers.update({"Referer":"https://www.cninfo.com.cn/","User-Agent":"Mozilla/5.0 StockLens-Research/3.0"})
    def get(filename,url,data=None):
        f=root/filename
        if not f.exists():
            for i in range(2):
                time.sleep(.55+i*2)
                try:
                    r=session.request("POST" if data else "GET",url,data=data,timeout=12)
                    r.raise_for_status()
                    if not (r.json().get("announcements") is not None if data else r.content.startswith(b"%PDF")):
                        raise ValueError(filename)
                    f.write_bytes(r.content)
                    save(root/(filename+".json"),dict(url=url,form=data,sha=digest(f)))
                    break
                except Exception as exc:
                    print(filename,str(exc)[:80],flush=True)
        return f if f.exists() else None
    for line in windows.splitlines():
        s,lo,hi=line.split()
        if s not in ids:
            continue
        start=date.fromisoformat(lo)-timedelta(days=16 if actions else 5)
        end=date.fromisoformat(hi)+timedelta(days=0 if actions else 3)
        for page in range(1,6):
            form=dict(pageNum=page,pageSize=30,column="sse" if s.startswith("6") else "szse",tabName="fulltext",
                plate="",searchkey="",seDate=f"{start}~{end}",isHLtitle="false",stock=s+","+ids[s],
                secid="",category="",trade="",sortName="",sortType="")
            f=get(f"{s}_{lo}_{page}.json",URL,form)
            if not f: break
            listing=read(f)
            for row in listing["announcements"]:
                if row["secCode"]!=s:
                    raise ValueError(s)
                title=row["announcementTitle"]
                if actions:
                    if not re.search("分派公告|分派实施|分配实施|分红实施|实施权益分派",title):continue
                elif not re.search("摘牌|停牌|复牌|最后交易日|终止上市暨|终止上市的公告|终止上市公告|换股实施",title):continue
                url=row["adjunctUrl"]
                print(s,url,title,flush=True)
                get(s+"_"+row["announcementId"]+".pdf","https://static.cninfo.com.cn/"+url)
            if not listing.get("hasMore"):break

if __name__=="__main__":
    dest=OUTPUT/sys.argv[1]
    if len(sys.argv)>2:
        collect(dest,(dest/sys.argv[2]).read_text("utf8"),True)
    else:
        collect(dest)
