"""Historical data adapters. All dates are ISO exchange dates, never intraday."""
import json
import os
import random
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import requests


class CircuitError(Exception):
    """Stop using the source immediately."""

    def __init__(self, reason, retry_after=0):
        super().__init__(reason)
        self.retry_after = retry_after


class Empty(Exception):
    pass


@dataclass(frozen=True)
class Job:
    symbol: str
    start: str
    end: str
    kind: str = "stock"
    group: str = ""

    @property
    def code(self):
        return self.symbol[:6]

    @property
    def market(self):
        return int(self.symbol.endswith(".SH"))

    @property
    def tx(self):
        return self.symbol[-2:].lower() + self.code


class Bucket:
    """One-token capacity. Charge every request, including pagination."""
    def __init__(self, rate, jitter=0):
        self.rate = rate
        self.jitter = jitter
        self.next = 0

    def take(self):
        delay = self.jitter if isinstance(self.jitter, tuple) else (0, self.jitter)
        if self.jitter:
            time.sleep(random.uniform(*delay))
        time.sleep(max(0, self.next - time.monotonic()))
        self.next = time.monotonic() + 1 / self.rate


def num(s):
    if s is None or s in ("", "--", "-", "None"):
        return None
    return float(str(s).strip("%"))


def bar(day, op, close, high, low, shares, amount=None, turn=None, **extra):
    return dict(date=day, open=num(op), close=num(close), high=num(high), low=num(low),
                volume=num(shares), amount=num(amount), turn=num(turn), **extra)


class WafBlocked(CircuitError):
    """A host-specific WAF page (e.g. tencent HTTP 501) - try the next host first."""


class BaseMarketProvider(ABC):
    name = ""
    rate = 2
    workers = 1
    jitter = 0

    def __init__(self):
        self.bucket = Bucket(self.rate, self.jitter)
        self.session = requests.Session()
        self.session.trust_env = False
        self.calls = 0

    def charge(self):
        self.bucket.take()
        self.calls += 1

    def get(self, url, *, as_bytes=False, **kwargs):
        self.charge()
        method = "POST" if "json" in kwargs else "GET"
        r = self.session.request(method, url, timeout=(3, 7), **kwargs)
        if r.status_code == 501 and re.search(
                r"waf\.tencent\.com|501page|location\.href", r.text[:1500], re.I):
            # A host-specific WAF page; the caller may retry another host.
            raise WafBlocked(f"tencent WAF HTTP {r.status_code}")
        if r.status_code in (403, 429) or re.search(
                r"captcha|滑块|访问验证|安全验证", r.text[:1500], re.I):
            retry = getattr(r, "headers", {}).get("Retry-After", "")
            delay = int(retry) if retry.isdecimal() else 0
            if retry and not delay:
                from email.utils import parsedate_to_datetime
                try:
                    delay = max(0, parsedate_to_datetime(retry).timestamp()-time.time())
                except (TypeError,ValueError,OverflowError):
                    pass
            raise CircuitError(f"blocked HTTP {r.status_code}", delay)
        r.raise_for_status()
        if not r.content.strip():
            raise CircuitError("empty response")
        return r.content if as_bytes else r.json()

    @abstractmethod
    def fetch(self, j):
        """Return records. Event-only sources must use event as JSON text."""

    def close(self):
        self.session.close()


class Tencent(BaseMarketProvider):
    name = "tencent"
    rate = 1.1
    jitter = (0.05, 0.2)
    # Primary host first; web.ifzq is the historical host and is kept as a fallback.
    hosts = ("https://ifzq.gtimg.cn", "https://web.ifzq.gtimg.cn")
    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
        "Referer": "https://gu.qq.com/",
    }

    def fetch(self, j):
        def days(adj):
            last = None
            for host in self.hosts:
                try:
                    data = self.get(f"{host}/appstock/app/fqkline/get"
                                    f"?param={j.tx},day,{j.start},{j.end},500,{adj}",
                                    headers=self.headers)
                except WafBlocked as exc:
                    # Host-level WAF; try the next host, but never swallow a
                    # circuit break from another failure mode.
                    last = exc
                    continue
                except CircuitError:
                    raise
                except Exception as exc:
                    last = exc
                    continue
                block = (data.get("data") or {}).get(j.tx, {})
                return block.get(adj + "day", [])
            raise last or Empty("no tencent host reachable")
        raw = days("")
        if not raw:
            raise Empty("no raw day")
        # Do not silently substitute day for qfqday, even if the server returns both.
        adj = {} if j.kind == "index" else {r[0]: num(r[2]) for r in days("qfq")}
        out = []
        for r in raw:
            ev = next((x for x in r[6:] if isinstance(x, dict) and "cqr" in x), None)
            out.append(bar(*r[:5], num(r[5])*100, qfq_close=adj.get(r[0]),
                           event=json.dumps(ev, ensure_ascii=False) if ev else None))
        return out


class Eastmoney(BaseMarketProvider):
    name = "eastmoney"
    rate = 0.55

    def fetch(self, j):
        p = dict(secid=f"{j.market}.{j.code}", klt=101, fqt=0,
                 beg=j.start.replace("-", ""), end=j.end.replace("-", ""),
                 fields1="f1,f2,f3,f4,f5,f6", fields2="f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61")
        d = self.get("https://push2his.eastmoney.com/api/qt/stock/kline/get",
                     params=p, headers={"Referer": "https://quote.eastmoney.com/"})
        d = (d or {}).get("data")
        if not d or not d.get("klines"):
            raise CircuitError("empty kline")
        if d["code"] != j.code or int(d["market"]) != j.market:
            raise CircuitError("wrong security")
        return [bar(*v[:5], num(v[5])*100, v[6], v[10] if j.kind == "stock" else None)
                for v in (s.split(",") for s in d["klines"])]


class Sohu(BaseMarketProvider):
    name = "sohu"

    def fetch(self, j):
        code = "cn_" + j.code
        d = self.get("https://q.stock.sohu.com/hisHq",
                     params=dict(code=code, start=j.start.replace("-", ""),
                                 end=j.end.replace("-", ""), stat=0, order="A", type="D"))
        if not d or not isinstance(d, list) or d[0].get("code") != code:
            raise Empty("no matching stock")
        return [bar(v[0], v[1], v[2], v[6], v[5], num(v[7])*100,
                    num(v[8])*10000, v[9]) for v in d[0].get("hq", [])]


class Sina(BaseMarketProvider):
    name = "sina"
    rate = 1

    def fetch(self, j):
        rows = self.get("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
                        "CN_MarketData.getKLineData", params=dict(symbol=j.tx, scale=240,
                                                               ma="no", datalen=6000 if j.kind=="index" else 1023))
        return [bar(v["day"], v["open"], v["close"], v["high"], v["low"], v["volume"])
                for v in (rows or []) if j.start <= v["day"] <= j.end]


class Tdx(BaseMarketProvider):
    name = "tdx"
    api = None

    def connect(self):
        if self.api is None:
            from pytdx.hq import TdxHq_API
            from pytdx.config.hosts import hq_hosts
            for i in (5, 6, 8):
                _, ip, port = hq_hosts[i]
                a = TdxHq_API(raise_exception=True)
                self.charge()
                try:
                    if a.connect(ip, port, time_out=3):
                        self.api = a
                        return
                except Exception:
                    a.disconnect()
            raise CircuitError("no reachable TDX data service")

    def call(self, fn, *args):
        self.connect()
        self.charge()
        try:
            return getattr(self.api, fn)(*args)
        except Exception as exc:
            self.close()
            raise RuntimeError(str(getattr(exc, "original_exception", exc))) from exc

    def fetch(self, j):
        out = []
        for offset in range(0, 4000, 800):
            rows = self.call("get_security_bars", 9, j.market, j.code, offset, 800)
            if not rows:
                break
            out.extend(bar(v["datetime"][:10], v["open"], v["close"], v["high"], v["low"],
                           v["vol"]*100, v["amount"]) for v in rows
                       if j.start <= v["datetime"][:10] <= j.end)
            if rows[0]["datetime"][:10] <= j.start or len(rows) < 800:
                break
        return out

    def close(self):
        if self.api is not None:
            self.api.disconnect()
            self.api = None
        super().close()


class Xdxr(Tdx):
    name = "xdxr"

    def fetch(self, j):
        # The server returns all events. Reuse a symbol's reply across yearly jobs.
        if not hasattr(self, "_events"):
            self._events = {}
        if j.symbol not in self._events:
            rows = self.call("get_xdxr_info", j.market, j.code)
            if rows is not None:
                self._events[j.symbol] = [(f"{v['year']:04}-{v['month']:02}-{v['day']:02}",
                                           json.dumps(v, ensure_ascii=False)) for v in rows]
        rows = self._events.get(j.symbol)
        if rows is None:
            raise Empty("no event response")
        return [dict(date=d,event=payload) for d,payload in rows if j.start <= d <= j.end]


class BaoStock(BaseMarketProvider):
    name = "baostock"
    rate = 0.5

    def fetch(self, j):
        # SDK uses a process-global socket. One bounded child, only for spot checks.
        import subprocess
        import sys
        code = j.symbol[-2:].lower() + "." + j.code
        child = """
import json,sys,baostock as bs
lg=bs.login()
if lg.error_code!='0': raise RuntimeError(lg.error_msg)
r=bs.query_history_k_data_plus(sys.argv[1],'date,open,close,high,low,volume,amount,turn,isST,tradestatus',
    start_date=sys.argv[2],end_date=sys.argv[3],adjustflag='3')
if r.error_code!='0': raise RuntimeError(r.error_msg)
rows=[]
while r.next(): rows.append(r.get_row_data())
bs.logout()
print(json.dumps(rows))
"""
        self.charge()
        r = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", child, code, j.start, j.end],
                           capture_output=True, timeout=18, encoding="utf8")
        if r.returncode:
            raise CircuitError("BaoStock SDK login/query failure")
        return [bar(*v[:8], is_st=v[8]=="1") for v in json.loads(r.stdout.splitlines()[-1])
                if v[9]=="1"]


class TushareProvider(BaseMarketProvider):
    name = "tushare"
    rate = 0.8

    def __init__(self):
        super().__init__()
        self.token = os.getenv("TUSHARE_TOKEN")
        self.permissions = {}

    def table(self, endpoint, j, fields):
        if self.permissions.get(endpoint) is False:
            return {}
        d = self.get("https://api.tushare.pro", json=dict(api_name=endpoint, token=self.token,
                     params=dict(ts_code=j.symbol, start_date=j.start.replace("-", ""),
                                 end_date=j.end.replace("-", "")), fields=fields))
        if d["code"]:
            if "权限" in str(d.get("msg")) or d["code"] == 2002:
                self.permissions[endpoint] = False
                return {}
            raise CircuitError(f"Tushare {endpoint} error {d['code']}")
        self.permissions[endpoint] = True
        t = d["data"]
        return {v[0]: v[1:] for v in t["items"]}

    def fetch(self, j):
        if not self.token:
            raise CircuitError("missing token")
        d = self.table("daily", j, "trade_date,open,close,high,low,vol,amount")
        if not self.permissions.get("daily"):
            raise CircuitError("daily permission denied")
        t = self.table("daily_basic", j, "trade_date,turnover_rate")
        f = self.table("adj_factor", j, "trade_date,adj_factor")
        return [bar(k[:4]+"-"+k[4:6]+"-"+k[6:], *v[:4], v[4]*100, v[5]*1000,
                    t.get(k,[None])[0], adj_factor=f.get(k,[None])[0]) for k,v in d.items()]


class XtQuantProvider(BaseMarketProvider):
    name = "xtquant"

    def fetch(self, j):
        raise NotImplementedError("QMT historical data extension only")


SOURCES = (Tencent, Sohu, Eastmoney, Sina, Tdx, Xdxr, BaoStock, TushareProvider)
