import sys, urllib.request, re
sys.stdout.reconfigure(encoding="utf-8")
url = "https://qt.gtimg.cn/q=sh000300,sh000905,sh000001"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0","Referer":"https://gu.qq.com/"})
text = opener.open(req, timeout=8).read().decode("gbk", errors="replace")
for m in re.finditer(r'v_([a-zA-Z0-9_]+)="([^"]*)"', text):
    f = m.group(2).split("~")
    print("KEY", m.group(1), "len", len(f), "name", f[1] if len(f)>1 else "")
    print("  [3]latest=[%s] [4]prev=[%s] [5]open=[%s] [30]time=[%s] [32]pct=[%s] [36]vol=[%s] [37]amt=[%s] [38]turn=[%s] [39]pe=[%s] [46]pb=[%s]" % (
        f[3] if len(f)>3 else "", f[4] if len(f)>4 else "", f[5] if len(f)>5 else "",
        f[30] if len(f)>30 else "", f[32] if len(f)>32 else "", f[36] if len(f)>36 else "",
        f[37] if len(f)>37 else "", f[38] if len(f)>38 else "", f[39] if len(f)>39 else "",
        f[46] if len(f)>46 else ""))
