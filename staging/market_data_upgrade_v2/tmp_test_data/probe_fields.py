import sys, urllib.request, re, json
sys.stdout.reconfigure(encoding="utf-8")
url = "https://qt.gtimg.cn/q=sh600519,sz000001,sz000012"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0","Referer":"https://gu.qq.com/"})
text = opener.open(req, timeout=8).read().decode("gbk", errors="replace")
for m in re.finditer(r'v_([a-zA-Z0-9_]+)="([^"]*)"', text):
    f = m.group(2).split("~")
    print("KEY", m.group(1), "len", len(f))
    for i in [0,1,2,3,4,5,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55]:
        if i < len(f):
            print(i, repr(f[i]))
