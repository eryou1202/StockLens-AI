"""Company metadata for archives only. Undated records never enter training."""
from concurrent.futures import ThreadPoolExecutor
from curl_cffi import requests
from .industry import ROOT, Registry, save_json
import json

OUT = ROOT/"meta/archive_industry.json"


def download():
    rows = Registry().rows
    result = json.loads(OUT.read_text("utf8")) if OUT.exists() else {}
    def fetch(symbol):
        for _ in range(2):
            try:
                record = requests.get("https://emweb.eastmoney.com/PC_HSF10/CompanySurvey/CompanySurveyAjax",
                    params={"code":symbol[-2:]+symbol[:6]},timeout=7).json()["jbzl"]
                return symbol, {k:record.get(k) for k in ("gsmc","sszjhhy","sshy","zyyw","jyfw")}
            except Exception:
                pass
        return symbol, {}
    with ThreadPoolExecutor(4) as pool:
        for s,item in pool.map(fetch,[s for s,r in rows.items() if r["status"]=="delisted" and not result.get(s)]):
            result[s]=item
    save_json(OUT,result)
    print(len(result),sum(x.get("sszjhhy") not in (None,"","--") for x in result.values()))


if __name__=="__main__":
    download()
