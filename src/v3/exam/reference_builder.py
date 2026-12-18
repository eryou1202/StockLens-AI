"""Build an independently sourced, closed-interval A-share master and session list."""
from bisect import bisect_left
from calendar import monthrange
from collections import Counter
from datetime import date
from io import BytesIO
import json
import re
import warnings

import openpyxl

from .reference_sources import Archive,CDR,RENAMES,ROOT,SINA,atomic,checked,encode,sha

# Reviewed lifecycle exceptions. Never splice a predecessor's K-line into a successor.
MERGED={"600270.SH","000418.SZ","600317.SH","600068.SH","600723.SH","002013.SZ",
        "600837.SH","601989.SH","601059.SH","601198.SH"}
RELISTED={"601975.SH":"2019-01-08","601399.SH":"2020-06-08","001267.SZ":"2021-11-17"}


def iso(value):
    return date.fromisoformat(str(value).strip()).isoformat()


def sessions(months,start,end):
    if start>end or iso(start)!=start or iso(end)!=end:
        raise ValueError("日期范围错误")
    flags={}
    for ym,rows in months.items():
        expected={f"{ym}-{d:02d}" for d in range(1,monthrange(*map(int,ym.split("-")))[1]+1)}
        actual=set()
        for item in rows:
            day=iso(item["jyrq"])
            flag=str(item["jybz"])
            if day not in expected or flag not in ("0","1") or flags.get(day,flag)!=flag:
                raise ValueError("月历越界或状态冲突 "+day)
            if flag=="1" and date.fromisoformat(day).weekday()>=5:
                raise ValueError("周末被标记为开市 "+day)
            flags[day]=flag
            actual.add(day)
        if actual!=expected:
            raise ValueError("日历自然日不全 "+ym)
    result=sorted(d for d,v in flags.items() if v=="1" and start<=d<=end)
    if not result:
        raise ValueError("无交易日")
    return result


def calendar(archive,start,end):
    months={}
    for y in range(int(start[:4]),int(end[:4])+1):
        for m in range(1,13):
            ym=f"{y}-{m:02d}"
            if start[:7]<=ym<=end[:7]:
                months[ym]=archive.month(ym)
    days=sessions(months,start,end)
    # Same decoder as AKShare's tool_trade_date_hist_sina, operating on the archived
    # payload only. No remote JavaScript is evaluated.
    import py_mini_racer
    from akshare.stock.cons import hk_js_decode
    payload=archive.get("calendar_review",SINA,{},"txt").decode("ascii")
    js=py_mini_racer.MiniRacer()
    js.eval(hk_js_decode)
    rows=js.call("d",payload.split("=")[1].split(";")[0].replace('"',""))
    review=sorted({r[:10] for r in rows if start<=r[:10]<=end})
    if review!=days:
        raise ValueError("沪深独立日历不符 "+str(sorted(set(review)^set(days))[:10]))
    return days


def excel(data):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Workbook contains no default style.*")
        book=openpyxl.load_workbook(BytesIO(data),read_only=True,data_only=True)
    try:
        sheet=book.active
        sheet.reset_dimensions()  # SZSE exports can advertise an A1:A1 used range.
        rows=iter(sheet.values)
        headers=next(rows)
        result=[dict(zip(headers,r)) for r in rows if any(r)]
        if not result:
            raise ValueError("空工作表")
        return result
    finally:
        book.close()


def sources(archive):
    rows=[]
    exclusions=Counter()
    for segment in ("1","8","delisted"):
        for r in archive.sh(segment):
            if r["STOCK_TYPE"]=="2":
                exclusions["B_SH"]+=1
                continue
            code=r["A_STOCK_CODE"]
            if code=="689009":
                archive.get("cdr",CDR,{},"html")
                exclusions["689009.SH_CDR"]+=1
                continue
            if r["STOCK_TYPE"] not in ("1","8") or not re.fullmatch(r"(60|688)\d{3,4}",code) or len(code)!=6:
                raise ValueError("沪市未核品种 "+code)
            ended=segment=="delisted"
            if ended!=(r["DELIST_DATE"] not in ("-",None,"")):
                raise ValueError("终止状态不符 "+code)
            rows.append((code+".SH",iso(r["LIST_DATE"]),iso(r["DELIST_DATE"]) if ended else None))
    for ended in (False,True):
        for r in excel(archive.sz(ended)):
            code=str(r["证券代码" if ended else "A股代码"]).strip().zfill(6)
            if code.startswith("20") and ended:
                exclusions["B_SZ"]+=1
                continue
            if not re.fullmatch(r"(00|30)\d{4}",code):
                raise ValueError("深市未核品种 "+code)
            rows.append((code+".SZ",iso(r["上市日期" if ended else "A股上市日期"]),
                         iso(r["终止上市日期"]) if ended else None))
    for old,new,day,file in RENAMES:
        archive.get("change_"+old[:6],"https://static.cninfo.com.cn/finalpage/"+file,{},"pdf")
    return rows,exclusions


def normalize(rows,days,start,end,renames=()):
    # A duplicate identity requires an explicit adjudication even if the dates agree.
    seen={}
    for symbol,first,effective in rows:
        if symbol in seen:
            raise ValueError(f"重复代码或多段在籍 {symbol}: {seen[symbol]} / {(first,effective)}")
        if effective and first>=effective:
            raise ValueError("上市区间冲突 "+symbol)
        if symbol in RELISTED and first!=RELISTED[symbol]:
            raise ValueError("重新上市日变化 "+symbol)
        seen[symbol]=(first,effective)
    changes={}
    for old,new,since,_ in renames:
        if old in seen or new not in seen:
            raise ValueError("换码需重新核定 "+old)
        first,stop=seen[new]
        if since<=first or (stop and since>=stop):
            raise ValueError("换码区间非法 "+new)
        seen[old]=(first,since)
        seen[new]=(since,stop)
        changes[old]=new
    securities=[]
    conversions=[]
    for s,(listed,effective) in sorted(seen.items()):
        if listed>end or (effective and effective<=start):
            continue
        last=None
        if effective and effective<=end:
            i=bisect_left(days,effective)
            if not i:
                continue
            last=days[i-1]
            if last<listed:
                raise ValueError("区间无在籍交易日 "+s)
            kind="换码至 "+changes[s] if s in changes else "吸收合并" if s in MERGED else "终止上市"
            conversions.append((s,effective,last,kind))
        if listed<=days[-1]:
            securities.append(dict(symbol=s,list_date=listed,delist_date=last))
    if not securities:
        raise ValueError("空证券母表")
    return securities,conversions
def summary(archive,category):
    rows=[r for key,r in sorted(archive.receipts.items()) if key.startswith("calendar_")==category]
    title="深交所 SZSE 月历，SINA 沪市复核" if category else "上交所 SSE、深交所 SZSE、巨潮 CNINFO 换码公告"
    return title+" | "+archive.version+" | 原件 SHA-256 | "+" | ".join(
        f"{r['file']} {r['fetched_at'][:10]} {r['sha256']}" for r in rows)


def build(archive,start,end,out):
    from .certify import validate_reference
    out=checked(out)
    if out.parent!=ROOT or out.name in {"pilot.json","full.json","reference_manifest.json"} or out.suffix!=".json":
        raise ValueError("输出需为 qualification 下独立 JSON 文件")
    if not ("2018-01-01"<=iso(start)<=iso(end)<=archive.version):
        raise ValueError("超出已核生命周期或取证日期")
    days=calendar(archive,start,end)
    rows,exclusions=sources(archive)
    stocks,changes=normalize(rows,days,start,end,RENAMES)
    obj=validate_reference(dict(start=start,end=end,sessions=days,securities=stocks,
                                calendar_source=summary(archive,True),master_source=summary(archive,False)))
    payload=encode(obj)
    # Counts derived independently from source events and normalized records.
    active=Counter(s["symbol"][-2:] for s in stocks if s["delist_date"] is None)
    ended=Counter(s[-2:] for s,_,_,reason in changes if not reason.startswith("换码"))
    old=sum(reason.startswith("换码") for *_,reason in changes)
    expected=Counter(s[-2:] for s,first,stop in rows if first<=days[-1] and (not stop or stop>end))
    if active!=expected or len(stocks)!=sum(active.values())+sum(ended.values())+old:
        raise ValueError("原始与清洗后证券计数不平")
    manifest=dict(version=archive.version,start=start,end=end,reference_sha256=sha(payload),
                  active=dict(active),delisted=dict(ended),renamed=old,excluded=dict(exclusions),
                  sessions=len(days),receipts=archive.receipts)
    report=[
        "# 沪深 A 股独立证据生成报告","",
        f"区间 {start} 至 {end}。版本 {archive.version}。清单 SHA-256 为 `{sha(payload)}`。",
        f"共 {len(days):,} 个交易日。深交所逐自然日核验通过，新浪沪市交易日历逐日复核一致。未使用行情指数或采集任务表。",
        f"逐年交易日数 {dict(Counter(d[:4] for d in days))}。末年只计截止日以前及当日。","",
        "|交易所|截止日在籍|区间内终止上市|换码旧号|","|---|---:|---:|---:|",
        f"|沪市|{active['SH']}|{ended['SH']}|0|",f"|深市|{active['SZ']}|{ended['SZ']}|{old}|","",
        f"清单共 {len(stocks)} 个唯一代码。实际终止上市 {sum(ended.values())} 只，另有 {old} 个旧号结束使用。"
        "分市场在籍数已与原表按生效日独立计数核对。重复主键 0，未做覆盖式去重。",
        f"按品种排除的原表行数 {dict(exclusions)}。沪市按 STOCK_TYPE 排除 B 股关联行，包括同一公司 A/B 双列。"
        "689009.SH 为科创板存托凭证。深市仅取 A 股在籍表，终止表排除 20 开头的 B 股。","",
        "## 生命周期核定","",
        "以交易所终止上市日为摘牌生效日。闭区间终点取严格早于生效日的最近交易日。"
        "该日仍属应核范围，最后成交可能在此前，停牌须另有证据。区间外尚未生效的终止不提前标记。",
        "三份实施公告按新号启用日切段，旧号止于此前一交易日，新号从启用日起有效。主体首次上市日期保留在工作簿，禁止新号历史倒灌。"
        "已识别的吸收合并保留被并方独立证券历史，未推定换股比例或现金回收。终止表不含统一原因列，普通终止项不推断退市原因。",
        "重新上市按交易所新代码与新上市日期核定，前身已在 2018 年前退出。"
        f"本期识别 {[(s,d) for s,d in RELISTED.items() if start<=d<=end]}。"
        "新增的同码多段与重复记录一律阻断，新增异码变更仍需按实施公告更新规则。",
        "上市、换码及终止上游证据为原表与实施公告。可参阅[同达摘牌公告](https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20240626_10759231.shtml)、"
        "[深市终止公告](https://www.szse.cn/disclosure/notice/company/t20240318_606349.html)、"
        "[国机重装重新上市](https://www.sse.com.cn/disclosure/announcement/listing/c/c_20200529_5113769.shtml)、"
        "[中国重工吸收合并](https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20250829_10790128.shtml)。","",
        "|证券代码|上游生效日|闭区间终点|处理|","|---|---|---|---|",
        *["|"+"|".join(c)+"|" for c in changes],"","## 原件 SHA-256","",
        "每份原件及时间戳回执保存在 raw_sources 对应版本目录。完整 URL 和哈希同时写入清单旁的 manifest。",
        "","|机构|抓取时间|原件|SHA-256|","|---|---|---|---|"]
    for key,r in sorted(archive.receipts.items()):
        report.append(f"|{r['agency']}|{r['fetched_at']}|[{r['file']}]({r['url']})|`{r['sha256']}`|")
    atomic(out.with_name(out.stem+"_manifest.json"),encode(manifest))
    atomic(out.with_name(out.stem+"_build_report.md"),("\n".join(report)+"\n").encode())
    atomic(out,payload)
    return manifest
