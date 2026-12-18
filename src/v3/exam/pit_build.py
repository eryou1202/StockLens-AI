"""Materialize provenance-preserving PIT sidecars. No join against price records."""
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
from datetime import date,timedelta
import json
import re
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq
import pymupdf

from .certify import validate_reference
from .reference_builder import excel
from .reference_sources import RENAMES
from .pit_sources import (HOME,ROOT,RAW,REFERENCE,Cache,SZ,capco,csrc,save,sha,announcement_list,
                          title,transition,pdf,notices)

META=HOME/"data/v2/meta"
SECTORS="农林牧渔业 采矿业 制造业 电力热力燃气及水生产和供应业 建筑业 批发和零售业 交通运输仓储和邮政业 住宿和餐饮业 信息传输软件和信息技术服务业 金融业 房地产业 租赁和商务服务业 科学研究和技术服务业 水利环境和公共设施管理业 居民服务修理和其他服务业 教育 卫生和社会工作 文化体育和娱乐业 综合".split()
CODES="ABCDEFGHIJKLMNOPQRS"
LIMITS=(5,12,43,46,50,52,60,62,65,69,70,72,75,78,81,82,84,89,90)
ALIASES={old:(new,d) for old,new,d,_ in RENAMES}


def stock(code):
    if re.fullmatch(r"60\d{4}|688\d{3}",code):
        return code+".SH"
    if re.fullmatch(r"00\d{4}|30\d{4}",code):
        return code+".SZ"


def clean(text):
    return re.sub(r"\s+|<.*?>","",unicodedata.normalize("NFKC",text or ""))


def parse_table(key):
    modern=key.startswith("capco")
    data={}
    failed=[]
    with pymupdf.open(RAW/key) as doc:
        for page in doc:
            words=page.get_text("words")
            labels=sorted((y,v) for x,y,_,_,v,*_ in words
                          if 140<x<215 and re.fullmatch(r"\d{2}",v))
            for x,y,_,_,code,*_ in words:
                if not (x<95 if modern else 320<x<430):
                    continue
                s=stock(code)
                if not s:
                    continue
                if modern:
                    letters=[v for a,b,_,_,v,*_ in words if x+76<a<x+135 and abs(b-y)<3.5
                             and re.fullmatch("[A-S]",v)]
                    group=letters[0] if len(letters)==1 else None
                    right=x+76
                else:
                    # The two-digit class is printed once at the first member of
                    # each block, including the first block of a continued page.
                    before=[int(v) for b,v in labels if b<=y+3.5]
                    group=CODES[bisect_left(LIMITS,before[-1])] if before and 0<before[-1]<=90 else None
                    right=550
                if not group:
                    failed.append(s)
                    continue
                name=clean("".join(v for a,b,_,_,v,*_ in words if x+25<a<right and abs(b-y)<3.5))
                if s in data and data[s][0]!=group:
                    raise ValueError("行业同日冲突 "+key+" "+s)
                data[s]=[group,name]
    if len(data)<2800:
        raise ValueError("行业附件版式异常 "+key+" "+str(len(data)))
    return dict(rows=data,skipped=failed)


def tables(cache):
    for pub,key in csrc(cache)+capco(cache):
        path=ROOT/"extracted"/(key+".json")
        origin=cache.used[key]["sha256"]
        # Re-extract from verified originals. Derived caches are evidence only.
        table=dict(sha256=origin,**parse_table(key))
        save(path,table)
        yield pub,key,table


def groups(sec):
    return {"active":[s for s,r in sec.items() if not r["delist_date"]],
            "delisted":[s for s,r in sec.items() if r["delist_date"] and s not in ALIASES],
            "renamed":[s for s in sec if s in ALIASES]}


def life(ref):
    days=ref["sessions"]
    return {r["symbol"]:(bisect_left(days,r["list_date"]),
                         bisect_right(days,r["delist_date"] or days[-1])) for r in ref["securities"]}


def parquet(name,records):
    out=pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(records),out,compression="zstd")
    raw=out.getvalue().to_pybytes()
    save(ROOT/name,raw)
    return sha(raw)


def sources(keys,cache):
    return {k:cache.used[k] for k in sorted(keys)}


def industry(ref,cache,releases):
    days=ref["sessions"]
    sec={r["symbol"]:r for r in ref["securities"]}
    windows=life(ref)
    original=pq.ParquetFile(META/"industry_history.parquet").read().to_pylist()
    existing={v["symbol"] for v in original}
    changes=defaultdict(list)
    for pub,key,table in releases:
        for s,(code,_) in table["rows"].items():
            if s in sec:
                changes[s].append((pub,key,code))
    # A rename is continuous only AFTER its documented activation.
    for old,(new,when) in ALIASES.items():
        known=[x for x in changes[old] if x[0]<when]
        if known and new in sec:
            changes[new].insert(0,known[-1])
    parts=groups(sec)
    dynamic,static=set(),set()
    counts=Counter()
    years=Counter(d[:4] for d in days)
    yearly={y:[0,0] for y in years}
    spans={y:(bisect_left(days,y),bisect_right(days,y+"-12-31")) for y in years}
    output=[]
    refs={}
    for s,(lo,hi) in sorted(windows.items()):
        raw=META/"industry_sources"/(s+".json")
        hist=json.loads(raw.read_bytes())["records"] if not changes[s] and raw.exists() else []
        official=[r for r in hist if r["F001V"] in {"008001","008021"} and r["F004V"]]
        prior={}
        for release in changes[s]:
            pub,key,group=release
            i=max(lo,bisect_right(days,pub))
            if i<hi:
                prior[i]=release
        points=sorted(prior)
        for y,(l,h) in spans.items():
            yearly[y][0]+=max(0,min(hi,h)-max(lo,l))
            if points:
                yearly[y][1]+=max(0,min(hi,h)-max(points[0],l))
        for i,j in zip(points,points[1:]+[hi]):
            pub,key,group=prior[i]
            name=SECTORS[CODES.index(group)]
            output.append(dict(symbol=s,industry=group+" "+name,industry_code=group,
                effective_date=days[i],end_date=days[j-1],published_date=pub,
                is_static_fallback=False,source=key,sha256=cache.used[key]["sha256"]))
            dynamic.add(s)
            counts["known"]+=j-i
        if not points and official:
            row=max(official,key=lambda x:x["VARYDATE"])
            name=re.sub(r"[、，,\s]","",row["F004V"])
            if name in SECTORS:
                key="cninfo/"+s+".json"
                data=raw.read_bytes()
                save(RAW/key,data)
                refs[key]=dict(sha256=sha(data),source="本地巨潮 p_stock2110 原记录",varydate=row["VARYDATE"])
                group=CODES[SECTORS.index(name)]
                output.append(dict(symbol=s,industry=group+" "+name,industry_code=group,
                    effective_date=None,end_date=None,published_date=None,is_static_fallback=True,
                    source=key,sha256=sha(data)))
                static.add(s)
    stats={}
    for k,syms in parts.items():
        names=set(syms)
        stats[k]=dict(total=len(names),original_missing=sorted(names-existing),
                      dynamic=len(names&dynamic),static=len(names&static),
                      dynamic_rate=len(names&dynamic)/max(1,len(names)),
                      inclusive_rate=len(names&(dynamic|static))/max(1,len(names)),
                      unresolved=sorted(names-dynamic-static))
    denom=sum(h-l for l,h in windows.values())
    return dict(reference_sha256=sha(REFERENCE.read_bytes()),rows=len(output),
        sha256=parquet("industry_pit.parquet",output),groups=stats,
        baseline_standards=dict(Counter(x["standard"] for x in original)),
        baseline_sha256=sha((META/"industry_history.parquet").read_bytes()),
        stock_days=denom,dynamic_days=counts["known"],dynamic_day_rate=counts["known"]/denom,
        yearly_expected_known=yearly,static_rate=len(static)/len(sec),static_symbols=sorted(static),
        static_reason="只有未核首发时点的巨潮分类。日期留空，不进入 PIT 特征。",
        missing={s:"没有区间内公开且可映射的分类" for s in sorted(set(sec)-dynamic-static)},
        mapping=dict(zip(CODES,SECTORS)),csrc_inclusive_upper_bounds=LIMITS,
        protocol="证监会 2012 大类按数字上界归入 A–S 门类，中上协采用门类字母。以公布后首交易日可用，保持至下一已公开版本。未用巨潮 VARYDATE 倒填。2021-11 至 2024-02 之间只有上次已知分类。",
        publications=[dict(date=d,source=k,rows=len(t["rows"]),skipped=t["skipped"]) for d,k,t in releases],
        sources=sources((k for k in cache.used if k.startswith(("capco","csrc"))),cache)|refs)

def status(name):
    n=re.sub(r"^(?:XD|XR|DR|N|C)","",clean(name).upper())
    if not n or n in ("-","--","未知","NULL"):
        return "unknown"
    if "退市" in n or n.endswith("退"):
        return "delisting"
    if re.match(r"^[GS]*\*ST",n):
        return "*ST"
    if re.match(r"^[GS]*?ST",n):
        return "ST"
    return "normal"


DATE=r"(20\d{2})年(\d{1,2})月(\d{1,2})日"


def effective(text,headline,pub):
    """Only explicit dates, no fixed lag proxy for a suspension or resumption."""
    exit_event="进入退市整理期" in headline
    patterns=([r"退市整理期(?:交易)?(?:起始日期?|起始时间|开始日期?|首个交易日|起算日)(?:为|:)?"+DATE,
               DATE+r".{0,9}进入退市整理期",r"退市整理期.{0,8}(?:为|自|起于|从|:|于)"+DATE]
              if exit_event else [r"警示.{0,16}?(?:起始日期?|开始日期?|起始时间|生效日期?|实施日期?|起算日)(?:为|:|自)?"+DATE,
               r"(?:起始日期?|起始时间|开始日期?)[:为]"+DATE,
               DATE+r"(?:开市|开盘|起|复牌|开始|交易|日|时|后|被|将|之日起|起被|起将){0,7}(?:实施|撤销|复牌|恢复交易)"])
    for pattern in patterns:
        for m in re.finditer(pattern,text[:2000]):
            try:
                d=date(*map(int,m.groups()))
            except ValueError:
                continue
            # An archived notice can follow the effective date. add() still
            # clamps availability to publication. Never backdate a late filing.
            lag=(d-date.fromisoformat(pub)).days
            if 0<=lag<=30 or -7<=lag<0 and "起始" in m.group():
                return d.isoformat()
    return None


def status_after(text,headline):
    if "进入退市整理期" in headline:
        return "delisting"
    for pattern in (r"简称.{0,20}?(?:变更为|改为|变为|调整为|恢复为|更名为|变更至|更改为|变为)[:“「\"]*([*A-Za-z\u4e00-\u9fff\d]{3,9})",
                    r"警示后.{0,12}?简称(?:为|仍为|:|是)[:“「\"]*([*A-Za-z\u4e00-\u9fff\d]{3,9})"):
        for m in re.finditer(pattern,text[:1600]):
            name=m.group(1)
            if status(name)!="normal":
                return status(name)
            if "撤销" in headline and not any(x in name for x in ("公司","股票","证券","仍为","简称")):
                return "normal"
    line=re.split("关于",headline)[-1]
    if "撤销" in line:
        if "实施其他风险警示" in line and "撤销其他风险警示" not in line:
            return "ST"
        if "继续" not in line and "实施" not in line:
            return "normal"
    if "实施退市风险警示" in line or "继续被实施退市" in line:
        return "*ST"
    if "实施其他风险警示" in line and "叠加" not in line:
        return "ST"
    return "unknown"


def parse_notice(cache,r):
    headline=title(r)
    pub=r["adjunctUrl"][10:20]
    try:
        body=pdf(cache,r)
    except FileNotFoundError:
        return None,"unknown","missing_pdf"
    path=ROOT/"extracted"/(sha(body)+".txt")
    with pymupdf.open(stream=body,filetype="pdf") as file:
        text=clean("".join(file[i].get_text() for i in range(min(3,len(file)))))
    save(path,text.encode())
    if r["secCode"] not in text[:1800]:
        return None,"unknown","unverified_symbol"
    d=effective(text,headline,pub)
    result=status_after(text,headline)
    if not d and "继续" in headline and "撤销" not in headline:
        name=clean(r["secName"])
        prior=status(name)
        if (prior in ("ST","*ST") and name in text[:220]
                and (prior=="*ST" or "其他风险警示" in headline and "退市风险警示" not in headline)):
            return pub,prior,"continued_observation"
    return d,result,"parsed" if d and result!="unknown" else "ambiguous"


def dated_events(cache,ref,releases):
    sec={r["symbol"]:r for r in ref["securities"]}
    days=ref["sessions"]
    windows=life(ref)
    events=defaultdict(list)
    review=[]
    def add(s,when,value,source,reason,pub,name="",priority=1):
        if s not in windows:
            return
        lo,hi=windows[s]
        i=max(lo,bisect_left(days,max(pub,when)))
        if i>=hi:
            return
        events[s].append(dict(day=days[i],source=source,state=value,kind=reason,
                              announced=pub,source_effective=when,name=name,priority=priority))
    # Older listings need an independently observed name. No backward inference
    # from a later change or today's registry. Use pre-window public classifications.
    for pub,key,table in releases:
        for s,(_,name) in table["rows"].items():
            if s in sec and name and pub>=sec[s]["list_date"]:
                d=(date.fromisoformat(pub)+timedelta(days=1)).isoformat()
                add(s,d,status(name),key,"snapshot_seed",pub,name,0)
    for topic in ("ipo","szipo"):
        for yr in range(2018,int(ref["end"][:4])+1):
            for r in notices(cache,yr,topic,ref["end"]):
                s=stock(r["secCode"])
                if s not in sec:
                    continue
                pub=r["adjunctUrl"][10:20]
                first=sec[s]["list_date"]
                if abs((date.fromisoformat(first)-date.fromisoformat(pub)).days)>10:
                    continue
                if not re.search("上市公告书",title(r)) or re.search("转债|债券|限售|认购|非公开",title(r)):
                    continue
                name=clean(r["secName"])
                add(s,first,status(name),"cninfo:"+r["announcementId"],"ipo_notice",pub,name)
    for old,new,d,file in RENAMES:
        if new in sec:
            path=REFERENCE.parent/"raw_sources/2026-12-18"/("change_"+old[:6]+".pdf")
            key="rename/"+path.name
            raw=path.read_bytes()
            with pymupdf.open(stream=raw,filetype="pdf") as doc:
                body=clean("".join(page.get_text() for page in doc))
            name={"001872.SZ":"招商港口","001914.SZ":"招商积余","302132.SZ":"中航成飞"}[new]
            if not all(v in body for v in (old[:6],new[:6],name)):
                raise ValueError("换码公告不符 "+old)
            save(RAW/key,raw)
            cache.used[key]=dict(sha256=sha(raw),url="https://static.cninfo.com.cn/finalpage/"+file)
            add(new,d,status(name),key,"rename",file[:10],name,3)
    sz=excel(cache.get("sz.xlsx",SZ,lambda b:b.startswith(b"PK")))
    if len(sz)<6000 or not any(r["变更日期"]>=ref["end"][:7] for r in sz):
        raise ValueError("深市更名清单不全")
    for row in sz:
        s=stock(str(row["证券代码"]).zfill(6))
        if s not in sec or s[-2:]!="SZ":
            continue
        d=str(row["变更日期"])[:10]
        if d<sec[s]["list_date"]:
            continue
        name=clean(row["变更后简称"])
        add(s,d,status(name),"sz.xlsx","exchange_change",d,name,3)
    for r in announcement_list(cache,ref["end"]):
        s=stock(r["secCode"])
        if s not in sec:
            continue
        pub=r["adjunctUrl"][10:20]
        name=clean(r["secName"])
        origin="cninfo:"+r["announcementId"]
        if transition(r):
            d,value,reason=parse_notice(cache,r)
            if reason=="continued_observation":
                add(s,d,value,origin,reason,pub,name,2)
            elif reason=="parsed":
                add(s,d,value,origin,"effective_notice",pub,"",4)
            else:
                review.append(dict(symbol=s,title=title(r),published=pub,source=origin,reason=reason))
                add(s,pub,"unknown",origin,reason,pub,"",2)
        elif name:
            # At most a dated observation; never infer normal from an empty query.
            d=(date.fromisoformat(pub)+timedelta(days=1)).isoformat()
            add(s,d,status(name),origin,"announcement_name",pub,name,1)
    return events,review

def period_end(pub):
    # Last completed reference quarter (CAPCO releases are semiannual).
    y,m=int(pub[:4]),int(pub[5:7])
    if pub=="2024-02-08":
        return "2023-06-30"
    if m<=3 or y>=2024 and m<=6:
        return f"{y-1}-12-31"
    return str(y)+("-03-31" if m<=6 else "-06-30" if m<=9 else "-09-30")


def timeline(days,s,lo,hi,items):
    """Past observations only. A stale report must not cancel a newer warning."""
    if hi<=lo:
        return
    changes={lo:dict(state="unknown",kind="no_observation",source="",announced=None)}
    latest=""
    for v in sorted(items,key=lambda r:(r["day"],r["source_effective"],r["priority"],r["announced"])):
        i=bisect_left(days,v["day"],lo,hi)
        if i>=hi:
            continue
        asof=v["source_effective"]
        if v["kind"]=="snapshot_seed":
            # Classification PDFs can contain stale abbreviations. They can
            # seed an unobserved name only, never reverse a dated transition.
            if latest:
                continue
            asof=period_end(v["announced"])
        elif v["kind"]=="announcement_name":
            asof=v["announced"]
        if asof<latest or v["announced"]>days[i]:
            continue
        prev=changes.get(i)
        if (prev and prev.get("priority")==v["priority"] and asof==latest
                and prev["state"]!=v["state"]):
            v=dict(v,state="unknown",kind="conflict")
        changes[i]=v
        latest=asof
    points=sorted(changes)
    for i,j in zip(points,points[1:]+[hi]):
        v=changes[i]
        state=v["state"]
        yield dict(symbol=s,effective_date=days[i],end_date=days[j-1],
                   state=state,is_st=None if state=="unknown" else state in ("ST","*ST"),
                   is_delisting=state=="delisting",known_at=v["announced"],
                   kind=v["kind"],source=v["source"])


def risk(ref,cache,releases):
    days=ref["sessions"]
    windows=life(ref)
    events,review=dated_events(cache,ref,releases)
    trace=parquet("st_events.parquet",[dict(symbol=s,**v) for s in sorted(events) for v in events[s]])
    rows=[]
    states=Counter()
    missing=Counter()
    buckets=defaultdict(Counter)
    for s,(lo,hi) in sorted(windows.items()):
        for r in timeline(days,s,lo,hi,events[s]):
            rows.append(r)
            i=bisect_left(days,r["effective_date"])
            j=bisect_right(days,r["end_date"])
            states[r["state"]]+=j-i
            if r["state"]=="unknown":
                missing[s]+=j-i
            while i<j:
                yr=days[i][:4]
                end=bisect_right(days,yr+"-12-31",i,j)
                buckets[yr+"_"+s[-2:]][r["state"]]+=end-i
                i=end
    total=sum(hi-lo for lo,hi in windows.values())
    if total!=sum(states.values()):
        raise ValueError("风险状态区间覆盖不守恒")
    rate=1-states["unknown"]/total
    return dict(reference_sha256=sha(REFERENCE.read_bytes()),rows=len(rows),
        sha256=parquet("st_history_pit.parquet",rows),events_sha256=trace,
        start=ref["start"],end=ref["end"],sessions=len(days),symbols=len(windows),
        stock_days=total,known_days=total-states["unknown"],unknown_days=states["unknown"],
        known_rate=rate,meets_99=rate>=.99,state_days=states,by_year_exchange=buckets,
        unknown_by_symbol=missing,review=review,
        event_counts=Counter(v["kind"] for a in events.values() for v in a),
        sources=sources(cache.used,cache),
        method="逐证券按独立交易日历与在籍闭区间展开。深市更名用变更后简称，沪市用巨潮公告明示生效日。上市与换码以已披露简称为锚，公告观察与分类表最早发布次日采用，分类表仅作首次锚点，不能覆盖已知变更。已知状态延续到下一证据，未获锚点、未解变更或同级冲突保留未知。退市整理单列，禁止新买。",
        limitations="观察延续口径。巨潮按关键词检索和规则解析有漏报与误判风险，不能替代官方逐日警示名册。继续警示须正文与公告简称相符才延续警示。上游缺页阻止发布，无法核定的变更从披露日起置未知，直至新证据。99% 仅为覆盖检查。cninfo: 后为原始分页中 announcementId，相关正文见 disclosures/同号.pdf。")


def build(offline):
    from .pit_sources import fetch_notices
    ref=validate_reference(json.loads(REFERENCE.read_bytes()))
    cache=Cache(offline)
    releases=list(tables(cache))
    if not offline:
        cache.get("sz.xlsx",SZ,lambda b:b.startswith(b"PK"))
        for topic in ("szipo","ipo"):
            for year in range(2018,int(ref["end"][:4])+1):
                notices(cache,year,topic,ref["end"])
        fetch_notices([r for r in announcement_list(cache,ref["end"]) if transition(r)])
        cache.offline=True
    a=industry(ref,cache,releases)
    b=risk(ref,cache,releases)
    save(ROOT/"industry_audit.json",a)
    save(ROOT/"st_audit.json",b)
    files=("industry_audit.json","st_audit.json","industry_pit.parquet",
           "st_history_pit.parquet","st_events.parquet")
    save(ROOT/"pit_manifest.json",dict(schema=1,reference_sha256=a["reference_sha256"],
         files={k:sha((ROOT/k).read_bytes()) for k in files}))
    print("行业动态覆盖",a["dynamic_days"],a["stock_days"],"风险已知",b["known_days"],
          b["stock_days"],b["known_rate"],b["state_days"])
