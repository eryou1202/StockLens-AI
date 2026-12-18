import urllib.request, json, sys
sys.stdout.reconfigure(encoding="utf-8")
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
tx = "sz000001"
start, end, count, adjust = "2026-08-11", "2026-08-14", 30, "qfq"
url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={tx},day,{start},{end},{count},{adjust}"
req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0","Referer":"https://gu.qq.com/"})
raw = opener.open(req, timeout=8).read().decode("utf-8", errors="replace")
print(raw[:1500])
