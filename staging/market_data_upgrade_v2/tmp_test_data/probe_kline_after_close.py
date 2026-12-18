import urllib.request, json

def get(url, timeout=10):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": "https://gu.qq.com/",
    })
    with opener.open(req, timeout=timeout) as r:
        return r.read()

url = ("https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?"
       "param=sh600519,day,2026-12-17,2026-12-17,5,qfq")
d = get(url)
print(d[:600])
payload = json.loads(d)
data = payload.get("data", {}).get("sh600519", {})
print(type(data), list(data.keys())[:10])
for k in data:
    if isinstance(data[k], list):
        print(k, data[k][:3])
