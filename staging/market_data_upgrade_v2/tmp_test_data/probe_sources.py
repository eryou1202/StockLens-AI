import urllib.request, json, time


def get(url, timeout=8):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": "https://quote.eastmoney.com/",
    })
    with opener.open(req, timeout=timeout) as r:
        return r.read()


urls = [
    ("em5", "https://82.push2.eastmoney.com/api/qt/clist/get?pn=1&pz=5&po=1&np=1&ut=bd1d9ddb04089700cf9c27f6f7426281&fltt=2&invt=2&fid=f3&fs=m:0+t:6&fields=f12,f14,f2,f3"),
    ("em100", "https://82.push2.eastmoney.com/api/qt/clist/get?pn=1&pz=100&po=1&np=1&ut=bd1d9ddb04089700cf9c27f6f7426281&fltt=2&invt=2&fid=f3&fs=m:0+t:6&fields=f12,f14,f2,f3"),
    ("em500", "https://82.push2.eastmoney.com/api/qt/clist/get?pn=1&pz=500&po=1&np=1&ut=bd1d9ddb04089700cf9c27f6f7426281&fltt=2&invt=2&fid=f3&fs=m:0+t:6&fields=f12,f14,f2,f3"),
    ("em_old", "https://push2.eastmoney.com/api/qt/clist/get?pn=1&pz=5&po=1&np=1&ut=bd1d9ddb04089700cf9c27f6f7426281&fltt=2&invt=2&fid=f3&fs=m:0+t:6&fields=f12,f14,f2,f3"),
    ("em_hist", "https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.600519&fields1=f1,f2,f3&fields2=f51,f52,f53,f54,f55,f56,f57&klt=101&fqt=0&beg=20260801&end=20260820"),
    ("tx_kline_qfq", "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh600519,day,2026-08-01,2026-08-20,20,qfq"),
    ("tx_kline_bfq", "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sz000001,day,2026-08-01,2026-08-20,20,bfq"),
    ("sina_kline", "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData?symbol=sh600519&scale=240&ma=no&datalen=20"),
    ("tx_qt", "https://qt.gtimg.cn/q=sh600519,sz000001,sh000001"),
]
for name, u in urls:
    t = time.monotonic()
    try:
        d = get(u)
        ms = round((time.monotonic() - t) * 1000)
        print(f"OK {name} ms={ms} bytes={len(d)} head={d[:200]!r}")
    except Exception as e:
        ms = round((time.monotonic() - t) * 1000)
        print(f"ERR {name} ms={ms} {type(e).__name__} {e}")
