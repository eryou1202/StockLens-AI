"""Rate-limited review of public issuer filings. No price fetch."""
from datetime import date,timedelta
import json
import sys
import time
import requests
from .build import OUTPUT,OLD,read,digest,save

MORE=[("300109","2026-06-23"),("603611","2022-06-10"),("603611","2023-06-05"),
      ("603505","2022-07-07"),("603505","2023-06-13"),("301589","2025-09-01"),
      ("301589","2026-05-29"),("301589","2026-09-16")]
SPECIAL={"002118_exit":"2023-08-04/1217460135","002118_stop":"2023-06-16/1217074964",
         "300980_1225576557":"2026-09-22/1225576557",
         "002143_exit":"2019-11-29/1207121728"}
QUERY="https://www.cninfo.com.cn/new/hisAnnouncement/query"


FOLLOWUP=[("603093","2026-08-10"),("603858","2021-08-02"),("603858","2022-08-16")]


def collect(path,followup=False):
    root=path/"notices"
    root.mkdir(exist_ok=True)
    session=requests.Session()
    session.trust_env=False
    session.headers.update({"Referer":"https://www.cninfo.com.cn/","User-Agent":"Mozilla/5.0 StockLens-Research/3.0"})
    def get(name,url,form=None):
        file=root/name
        if not file.exists():
            for attempt in range(3):
                time.sleep(.7+attempt*3)
                try:
                    r=session.request("POST" if form else "GET",url,data=form,timeout=12)
                    r.raise_for_status()
                    if (not form and not r.content.startswith(b"%PDF")) or (form and not r.json().get("announcements")):
                        raise ValueError(name)
                    file.write_bytes(r.content)
                    break
                except Exception as e:
                    print(name,str(e)[:120],flush=True)
        if file.exists():
            savepath=root/(name+".meta.json")
            if not savepath.exists():
                save(savepath,dict(url=url,form=form,sha=digest(file)))
            return file
    for k,v in SPECIAL.items():
        get(k+".pdf","https://static.cninfo.com.cn/finalpage/"+v+".PDF")
    stocks=path/"szse_stock.json"
    if not stocks.exists():
        r=session.get("https://www.cninfo.com.cn/new/data/szse_stock.json",timeout=20)
        r.raise_for_status()
        stocks.write_bytes(r.content)
    ids={r["code"]:r["orgId"] for r in read(stocks)["stockList"]}
    cases={"002630":"2018-09-19","002721":"2023-05-05","600998":"2021-06-17"}
    cases.update({s[:6]:r["start"] for s,r in read(OLD/"previous_controls.json")["symbols"].items() if r["first_action"]})
    for s,d in (FOLLOWUP if followup else list(cases.items())+MORE):
        form=dict(pageNum=1,pageSize=30,column="sse" if s.startswith("6") else "szse",tabName="fulltext",
            plate="",searchkey="",seDate=f"{date.fromisoformat(d)-timedelta(days=15)}~{d}",
            isHLtitle="false",stock=s+","+ids[s],secid="",category="",trade="",sortName="",sortType="")
        file=get((s+"_"+d if (s,d) in MORE+FOLLOWUP else s)+".json",QUERY,form)
        if not file:
            continue
        for row in read(file)["announcements"]:
            title=row["announcementTitle"]
            if row["secCode"]!=s:
                raise ValueError(s)
            if s in ("002721","002630"):
                if not any(k in title for k in ("风险警示","复牌","停牌")):
                    continue
            elif not ("实施" in title and any(k in title for k in ("分派","分配","分红"))):
                continue
            print(s,title,row["adjunctUrl"],flush=True)
            get(s+"_"+row["announcementId"]+".pdf","https://static.cninfo.com.cn/"+row["adjunctUrl"])


if __name__=="__main__":
    collect(OUTPUT/sys.argv[1],"--followup" in sys.argv)
