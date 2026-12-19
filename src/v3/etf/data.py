"""Build separate raw-quote and forward-only total-return tracks."""
from bisect import bisect_right
from datetime import date
from decimal import Decimal,ROUND_HALF_UP
from io import BytesIO
import json
import re

from bs4 import BeautifulSoup
import pyarrow as pa
import pyarrow.parquet as pq
import pymupdf

from .sources import CALENDAR,ROOT,SYMBOLS,Cache,collect,encode,safe,sha,write

NAMES=dict(zip(SYMBOLS,("沪深300","中证500","中证1000","创业板","红利","红利低波","黄金",
                       "五年国债","十年国债","银华日利","纳斯达克100","标普500","恒生","恒生科技"),strict=True))
LISTED=dict(zip(SYMBOLS,("2012-05-28","2013-03-15","2016-11-04","2011-12-09",
              "2007-01-18","2019-01-18","2013-07-29","2013-03-25","2017-08-24",
              "2013-04-18","2013-07-31","2014-01-15","2012-10-22","2021-05-25"),strict=True))
SPLITS={"510500":("2022-08-26","1.14539"),"512100":("2022-09-02","0.36555"),
        "512890":("2021-10-22","2"),"513100":("2022-01-13","5"),"513500":("2022-03-29","2")}


def limit_pct(symbol,day):
    return .20 if symbol=="159915.SZ" and day>="2020-08-24" else .10


def metadata(s,group,end):
    return dict(name=NAMES[s],asset_bucket=group,list_date=LISTED[s],
                settlement_rule="T+1" if group in {"broad","dividend"} else "T+0",
                limit_pct=limit_pct(s,end),cross_border=group=="overseas",
                limit_history=([["2020-08-24",.20]] if s=="159915.SZ" else []),
                iopv=None,tick=.001,lot=100)


def pdftext(raw):
    with pymupdf.open(stream=raw,filetype="pdf") as doc:
        return re.sub(r"\s+","","".join(p.get_text() for p in doc))


def notice_dates(data):
    text=pdftext(data)
    def after(word):
        match=re.search(word+r"[:：]?(20\d\d)[年-](\d{1,2})[月-](\d{1,2})",text)
        if not match:
            raise ValueError(word+"未能核实")
        return date(*map(int,match.groups())).isoformat()
    return after("权益登记日"),after("除息日"),after("现金红利发放日")


def actions(s,days,evidence):
    code=s[:6]
    tabs=BeautifulSoup(evidence[s+"_events"].decode("utf8"),"html.parser").select("table")
    def records(title,n):
        tab=next(t for t in tabs if title in t.get_text(strip=True))
        for tr in tab.select("tr"):
            cells=[x.get_text(strip=True) for x in tr.select("td")]
            if not cells or len(cells)==1 and "暂无" in cells[0]:
                continue
            if len(cells)!=n:
                raise ValueError("基金事件版式变动 "+s)
            yield cells
    events={}
    notices={k[7:]:notice_dates(data) for k,data in evidence.items()
             if k.startswith(code+"_20")}
    for _,record,ex,amount,pay in records("权益登记日",5):
        if not days[0]<=ex<=days[-1]:
            continue
        src=s+"_events"
        if code in {"511260","159920","511880"}:
            matched=[(pub,v) for pub,v in notices.items() if ex in v[:2]]
            if len(matched)!=1:
                raise ValueError("场内事件需复核 "+s+ex)
            pub,(record,ex,pay)=matched[0]
            if pub>ex:
                raise ValueError("迟到公告")
            src=code+"_"+pub
        cash=Decimal(re.fullmatch(r"每10份派现金([\d.]+)元",amount)[1])/10
        if ex not in days or pay<ex or record>ex or ex in events:
            raise ValueError(ex)
        events[ex]=dict(type="dividend",record=record,ex=ex,pay=pay,
                        cash_per_unit=str(cash),source_hash=sha(evidence[src]))
    for _,day,_,ratio in records("拆分折算日",4):
        if not days[0]<=day<=days[-1]:
            continue
        announced,exact=SPLITS[code]
        if announced!=day or Decimal(exact).quantize(Decimal(".0001"),ROUND_HALF_UP)!=Decimal(ratio.split(":")[1]):
            raise ValueError("拆分比例不符 "+s)
        src=s+"_events"
        if code in ("510500","512100"):
            src=code+"_split"
            text=pdftext(evidence[src])
            if exact not in text or "上进位" not in text:
                raise ValueError("拆并公告不符 "+s)
        ex=days[bisect_right(days,day)]
        if ex in events:
            raise ValueError(ex)
        events[ex]=dict(type="split",record=day,ex=ex,ratio=exact,rounding="ceil",
                        source_hash=sha(evidence[src]))
    if (code in SPLITS)!=any(v["type"]=="split" for v in events.values()):
        raise ValueError("缺少拆并证据 "+s)
    return dict(sorted(events.items()))


def make_rows(s,days,prices,events):
    """Raw OHLC in yuan. A missing session never becomes a tradable price."""
    prev=None
    index=1.
    for d in days:
        if d<LISTED[s]:
            continue
        event=events.get(d,{})
        cash=Decimal(event.get("cash_per_unit","0"))
        ratio=Decimal(event.get("ratio","1"))
        ref=(prev-cash)/ratio if prev is not None else None
        bar=prices.get(d)
        o=h=l=c=vol=None
        if bar:
            o,h,l,c=[Decimal(bar[k]) for k in ("open","high","low","close")]
            vol=int(bar["volume"])
            if not 0<l<=min(o,c)<=max(o,c)<=h or vol<0:
                raise ValueError("价格无效 "+s+d)
            if prev is not None:
                ret=float((c*ratio+cash)/prev)-1
                if abs(ret)>limit_pct(s,d)+.005:
                    raise ValueError(f"疑似未核折算 {s} {d} {ret}")
                index*=1+ret
            prev=c
        elif event:
            raise ValueError("事件生效日缺少价格 "+s+d)
        yield dict(date=d,symbol=s,open=float(o) if o else None,high=float(h) if h else None,
                   low=float(l) if l else None,close=float(c) if c else None,volume=vol,
                   reference=float(ref) if ref else None,tradable=bool(vol),limit_pct=limit_pct(s,d),
                   total_return_index=index if c else None,split_ratio=float(ratio),dividend=float(cash),
                   pay_date=event.get("pay"),iopv=None)


def build(offline=False):
    raw=CALENDAR.read_bytes()
    ref=json.loads(raw)
    days=ref["sessions"]
    if days!=sorted(set(days)) or (ref["start"],ref["end"])!=("2018-01-01","2026-12-17"):
        raise ValueError("独立日历不符")
    cache=Cache(offline)
    evidence=collect(cache,ref["end"])
    if "2013年3月25日" not in pdftext(evidence["511010_listing"]):
        raise ValueError("国债上市日期复核失败")
    universe={}
    stats={}
    rows=[]
    for s,group in SYMBOLS.items():
        meta=metadata(s,group,days[-1])
        data=json.loads(evidence[s+"_sina"])
        if data[0]["day"]!=meta["list_date"] and s!="511010.SH":
            raise ValueError("首笔记录与上市日期不一致 "+s)
        prices={b["day"]:b for b in data if days[0]<=b["day"]<=days[-1]}
        if len(prices)!=sum(days[0]<=b["day"]<=days[-1] for b in data) or set(prices)-set(days):
            raise ValueError("日历冲突或重复 "+s)
        events=actions(s,days,evidence)
        meta["events"]=events
        universe[s]=meta
        part=list(make_rows(s,days,prices,events))
        rows.extend(part)
        stats[s]=dict(list_date=meta["list_date"],expected=len(part),bars=len(prices),
            missing=[r["date"] for r in part if r["close"] is None],
            zero_volume=[r["date"] for r in part if r["volume"]==0],
            dividends=sum(e["type"]=="dividend" for e in events.values()),
            splits=sum(e["type"]=="split" for e in events.values()))
    buf=BytesIO()
    table=pa.Table.from_pylist(rows)
    pq.write_table(table,buf,compression="zstd")
    audit=dict(start=ref["start"],end=ref["end"],sessions=len(days),expected=len(rows),
               observed=sum(v["bars"] for v in stats.values()),symbols=stats,
               dividends=sum(v["dividends"] for v in stats.values()),
               splits=sum(v["splits"] for v in stats.values()),iopv_coverage=0,
               zero_volume=sum(len(v["zero_volume"]) for v in stats.values()))
    parts={"etf_bars.parquet":buf.getvalue(),"etf_meta.json":encode(universe),
           "etf_audit.json":encode(audit),"etf_report.md":report(audit).encode()}
    parts["etf_manifest.json"]=encode(dict(calendar_sha256=sha(raw),sources=cache.used,
         files={k:sha(v) for k,v in parts.items()}))
    for name,b in parts.items():
        write(ROOT/name,b)
        print(name,sha(b))


def report(a):
    lines=["# ETF 独立历史库验收","",
        f"{a['start']} 至 {a['end']}，独立日历 {a['sessions']} 日。上市后应有 {a['expected']} 股日，实际 {a['observed']}，覆盖率 {a['observed']/a['expected']:.3%}。",
        f"分红 {a['dividends']} 笔，份额拆并 {a['splits']} 笔。缺行和 {a['zero_volume']} 条零量记录均不成交，不将缺行认定为已确认停牌。","",
        "|标的|上市日|原价行|缺行日|零量|分红|拆并|","|---|---|---:|---|---:|---:|---:|"]
    for s,x in a["symbols"].items():
        lines.append(f"|{s} {NAMES[s]}|{x['list_date']}|{x['bars']}|{'、'.join(x['missing']) or '—'}|{len(x['zero_volume'])}|{x['dividends']}|{x['splits']}|")
    lines+=["","## 使用边界","",
        "新浪原始日线裁剪至独立日历，未上市不入表。缺失日行情为空，持仓估值暂沿用最后标记价。成交量单位为份，价格单位为元。511010 上市日采用基金招募说明书，其余与首笔历史记录核对。",
        "东方财富分红拆分页结合场内公告核对。511880、511260、159920 以公告中的场内除息和发放日为准。拆并登记日收盘后转换，于次交易日开盘前计入。510500 与 512100 用公告精确比例和上进位规则。",
        "信号指数从上市后首个区间内报价起算，逐日乘以（原收盘价 × 拆并比例 + 每份现金）/ 上次收盘价。交易只用原价，派息到账前仅记应收。IOPV 留空，未测算跨境溢价。固定样本有事后选池偏差。",
        "规则参考[上交所回转交易说明](https://www.sse.com.cn/assortment/fund/etf/question/c/c_20240118_5734755.shtml)与[深交所创业板基金名单](https://docs.static.szse.cn/www/aboutus/trends/news/W020200821764606607644.pdf)。159915 从 2020-08-24 起按 20%，其余按常规 10% 估算，不含临时例外。原件 URL 和 SHA-256 见 etf_manifest.json。"]
    return "\n".join(lines)+"\n"


def load():
    proof=json.loads(safe(ROOT/"etf_manifest.json").read_bytes())
    if proof["calendar_sha256"]!=sha(CALENDAR.read_bytes()):
        raise ValueError("交易日历版本不一致")
    def read(name):
        b=safe(ROOT/name).read_bytes()
        if sha(b)!=proof["files"][name]:
            raise ValueError("行情指纹不一致 "+name)
        return b
    bars=pq.ParquetFile(BytesIO(read("etf_bars.parquet"))).read().to_pylist()
    market={}
    for r in bars:
        market.setdefault(r["date"],{})[r["symbol"]]=r
    return dict(sorted(market.items())),json.loads(read("etf_meta.json"))
