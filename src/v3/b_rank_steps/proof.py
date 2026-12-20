"""Strict, additive proof layer. No base files changed, no score or eligibility edits."""
from collections import defaultdict
from dataclasses import replace
from datetime import date
import json,sys,re
import numpy as np
from ..b_rank_clean import evidence as ev
from ..b_rank_clean.certify import restore
from ..b_rank_clean.verify import inputs
from ..b_cost_ablation.variants import bind
from ..backtest.ledger import cents
from ..holding_evidence import check
from .protocol import OLD, SOURCE, folder,read,save,digest

# Inclusive suspension start. End is the first resumed session, official delisting or sample boundary.
FACTS="""600270 2018-12-13 2018-12-28 merger 2099 1205666455 1205685377
600393 2023-06-09 2023-07-18 exit 37 1217023403 1217274140
600723 2021-09-16 2021-10-22 merger 893 1211065236 1211270389
000418 2019-05-08 2019-06-21 merger 5739 1206236978 1206364715
002503 2023-05-23 2023-08-11 exit 42 1216875882 1217499511
000982 2024-06-24 2024-08-12 exit 18 1220427455 1220834928
000413 2024-05-06 2024-07-09 resume 143 1219966556 1220543312
000413 2024-08-15 2024-10-11 exit 37 1220872662 1221359894
000836 2024-06-18 2024-08-12 exit 37 1220376717 1220835453
600277 2024-06-24 2024-07-18 exit 38 1220427774 1220616152
000040 2024-05-06 2024-07-09 resume 241 1219966314 1220543401
000040 2025-04-01 2025-04-30 exit 49 1222975989 1223405429
002288 2024-06-27 2024-08-19 exit 37 1220466745 1220895149
002435 2024-07-02 2024-08-15 exit 37 1220513113 1220872591
688311 2026-12-16 2026-12-18 boundary 2340 1225729019
300216 2019-04-26 2020-08-05 resume 381 1206101377 1208032472 1208445101
300216 2020-09-16 2020-09-16 exit 19 1208445101
603213 2026-12-04 2026-12-18 boundary 1475 1225702441"""


def symbol(code):
    return code+(".SH" if code.startswith("6") else ".SZ")


def evidence(root,key):
    q=root/(key+".pdf")
    info=read(root/(key+".pdf.json"))
    check(digest(q)==info["sha"] and info["url"].startswith("https://static.cninfo.com.cn/finalpage/") and
          info["url"].split("/")[-1].split(".")[0]==key.split("_")[1],key)
    return info


def apply_fact(p,master,s,start,end,kind,mark):
    i=p.days.index(start)
    k=p.days.index(end) if kind!="boundary" else len(p.days)
    col=p.ids[s]
    check(0<i<=k and p.days[k-1]<end and cents(p.close[i-1,col])==mark and
          p.factor[i-1,col]>0 and not np.isfinite(p.close[i:k,col]).any() and
          not np.isfinite(p.op[i:k,col]).any(),s+"停牌与价格冲突")
    if kind in ("exit","merger"):
        check(master[s]==p.days[k-1] and not np.isfinite(p.close[k:,col]).any() and
              not p.halt[k:,col].any(),s+"末次在籍日")
        events=[t for t in p.actions if t>=i and s in p.actions[t]]
        check(len(events)==1 and events[0] in (k,k+1),s+"摘牌事件")
        act=p.actions[events[0]][s]
        check(act.delist and act.recovery is None and not act.dividend and not act.bonus,s)
        p.actions[events[0]].pop(s)
        p.actions[k][s]=act
        p.terminal_evidence[s]=(i-1,k,mark)
    elif kind=="resume":
        check(p.close[k,col]>0 and p.op[k,col]>0,s)
    else:
        check(kind=="boundary" and p.days[-1]=="2026-12-17",s)
    added=int((~p.halt[i:k,col]).sum())
    p.halt[i:k,col]=True
    return dict(symbol=s,last=p.days[i-1],start=start,through=p.days[k-1],sessions=k-i,added=added,
                effective=end if k<len(p.days) else None,kind=kind,mark_fen=mark,recovery=None)


def compact(q):
    import pymupdf
    with pymupdf.open(q) as pdf:
        return re.sub(r"[\s,，]","","".join(x.get_text() for x in pdf))


def dates(t,d):
    day=date.fromisoformat(d)
    return re.search(fr"{day.year}[年/.-]0?{day.month}[月/.-]0?{day.day}(?!\d)",t)


def terms(text,day,c,b,prev,step):
    """Use only terms explicitly printed, never infer an entitlement from a price."""
    if not (dates(text,day) and "除" in text and re.search("差异|回购|折算|摊薄|总股本",text)):
        return None
    # Exclude digits in share counts. Both per-share and per-ten conventions occur.
    numbers={float(x) for x in re.findall(r"(?<![.\d])(\d{1,2}(?:\.\d{1,10})?)(?![.\d])",text)}
    vals={round(x/k,10) for x in numbers for k in (1,10)}
    if any(v and not any(abs(v-x)<1e-6 for x in vals) for v in (c,b)):
        return None
    def candidates(actual):
        return [0.] if not actual else [x for x in vals if 0<x<=actual and
            (len(str(x))>=5 or re.search(r"(?:参考价|红利|收盘价).{0,44}"+re.escape(str(x))+r"(?!\d)",text))]
    matches=[(u,v) for u in candidates(c) for v in candidates(b)
             if (not c*b or abs(u/c-v/b)<.002) and abs((prev-u)/(1+v)-step)<.00001]
    return matches[0] if len(matches)==1 else None


def actions(root,requests):
    proposals=defaultdict(list)
    unresolved=[]
    index={(r["symbol"],r["date"]):r for r in read(OLD/"event_inventory.json")["cases"]}
    for req in requests:
        code,d,_=req.split()
        r=index.get((symbol(code),d))
        reason="缺独立当日阶跃或其他校验冲突"
        if r and r["pattern"]=="higher_reference":
            c,b=(r["holder"][k] for k in ("dividend","bonus"))
            reason="缺原件或公告字段不能唯一复原参考价"
            for q in sorted(root.glob(code+"_*.pdf")):
                doc=evidence(root,q.stem)
                if not d[:4]<=doc["url"].split("/")[-2]<=d:
                    continue
                t=compact(q)
                if code not in t[:320] or not re.search("分派公告|分派实施|分配实施|分红实施|实施权益分派",t[:320]):
                    continue
                pair=terms(t,d,c,b,round(r["close_before"],2),r["independent"])
                if pair:
                    proposals[symbol(code)].append(" ".join(map(str,[code,d,q.stem.split("_")[1],c,b,*pair])))
                    reason=""
                    break
        if reason: unresolved.append([symbol(code),d,reason])
    return proposals,unresolved


GAPS="""000790 2023-06-13 .01 1217001784
000881 2022-06-29 .035 1213777777
002793 2019-04-24 .30 1206047198
300319 2023-06-20 .1269388 1217051651
600267 2020-07-15 .05 1208015860
603023 2023-07-18 .05 1217265080
603014 2025-10-24 .15756 1224715871"""


def interrupted(p,stock,by,root,docs):
    import pyarrow.parquet as pq
    events=[]
    for line in GAPS.splitlines():
        code,d,c,key=line.split()
        s=symbol(code)
        key=code+"_"+key
        docs[key]=evidence(root,key)
        c=float(c)
        j=p.ids[s]
        k=p.days.index(d)
        ts=np.flatnonzero(np.isfinite(p.close[:,j]))
        i=int(ts[ts<k][-1])
        t=int(ts[ts>k][0])
        a=p.actions[k][s]
        check(p.halt[i+1:t,j].all() and p.factor[i,j]>0 and not a.bonus and
              abs(a.dividend-c)<1e-6 and not a.delist and
              not any(s in p.actions.get(z,{}) for z in range(i+1,t+1) if z!=k),s)
        task=next(q["id"] for q in stock[s] if q["start"]<=d<=q["end"])
        tables=ev.raw(task,by)
        steps={r["date"]:r["divisor"] for r in tables["sina_factor"]}
        prev=round(float(p.close[i,j]),2)
        before=steps[max(z for z in steps if z<=p.days[i])]
        px=ev.step_reference(prev,c,0,before,steps[d])
        factor=float(p.factor[i,j])*prev/px
        quotes=pq.ParquetFile(SOURCE/"full/canonical"/f"{task}.parquet").read().to_pylist()
        check(all(any(r["date"]==p.days[u] and r["verified"] for r in quotes) for u in (i,t)),s)
        # Only bridge the verified suspension. Stop at the next broken link.
        last=i
        for z in ts[ts>=t]:
            if z>t and (z!=last+1 or s in p.actions.get(z,{})):
                break
            if np.isfinite(p.factor[z,j]):
                raise ValueError(s)
            p.factor[z,j]=factor
            last=int(z)
        p.ref[t,j]=px
        events.append(dict(symbol=s,day=d,doc=key,holder=c,ledger_dividend=a.dividend,step=steps[d],
                           prior=before,price=px,previous=prev,resumption=p.days[t],through=p.days[last]))
    return events


# Explicit terms transcribed from the ex-price formula where PDF layout
# or truncation prevents unambiguous token extraction. All strict checks still apply.
SUPPLEMENT="""688416 2026-06-24 1225370087 0 .3 0 .297
001268 2026-07-07 1225397160 .3 .4 .2971927 .3962569
002294 2023-05-09 1216613475 .5 0 .489479 0
301283 2026-05-21 1225307308 1.5 .45 1.484121 .4452363
301362 2024-06-04 1220184983 1.9263897 0 1.91 0
603208 2023-06-21 1217065804 2 .3 1.98 .3
688597 2025-06-23 1223887365 .153 .4 .14 .36
300791 2024-06-21 1220359202 1.1 .3 1.0922216 .2978786
300826 2026-06-10 1225348467 .03 .3 .0294243 .2942434
601228 2026-11-18 1225665749 .015 0 .015 0
605128 2025-05-22 1223557391 .388 .49 .38460 .48571
605189 2025-06-26 1223911240 .18 .3 .1775 .2959
605266 2025-06-18 1223848452 1.1 0 1.0546 0
688696 2026-05-19 1225300816 1.1844 0 1.14 0"""


def extra_step(root,s,day,prices):
    from ..audit import event_match
    from ..repair import factors
    def raw(task,by):
        tables=ev.raw(task,by)
        if "tencent" in tables:
            tx=next((r for r in tables["tencent"] if r["date"]==day and r.get("event")),None)
            if tx:
                x=next(json.loads(r["event"]) for r in tables["xdxr"] if r["date"]==day and json.loads(r["event"])["category"]==1)
                check(event_match(json.loads(tx["event"]),x),s+"实派不一致")
                q=root/(s+".js")
                code=s[-2:].lower()+s[:6]
                info=read(root/(q.name+".json"))
                check(digest(q)==info["sha"] and info["url"]=="https://finance.sina.com.cn/realstock/company/"+code+"/qfq.js",s)
                prices[s]=info
                # Preserve the independently agreed holder event above. Price check
                # uses the dated divisor rather than an affine qfq slope.
                tx["event"]=None
                tables["sina_factor"]=factors(q.read_bytes(),code,"qfq","2026-12-17")
        return tables
    return raw


def build(path):
    root=path/"disclosures"
    tasks,shards,ref=inputs(SOURCE)
    master={r["symbol"]:r["delist_date"] for r in ref["securities"]}
    a=restore(OLD)
    p=a.p
    for name in ("halt","factor","ref"):
        setattr(p,name,getattr(p,name).copy())
    facts=[]
    docs={}
    for line in FACTS.splitlines():
        code,start,end,kind,mark,*keys=line.split()
        ids=[code+"_"+k for k in keys]
        for key in ids:
            docs[key]=evidence(root,key)
            check(code in compact(root/(key+".pdf"))[:500],key)
        row=apply_fact(p,master,symbol(code),start,end,kind,int(mark))
        facts.append(dict(row,documents=ids))
    requests=sorted({v for q in path.glob("actions*.txt") for v in q.read_text("utf8").splitlines() if v})
    proposals,unresolved=actions(root,requests)
    prices={}
    for line in SUPPLEMENT.splitlines():
        code,d,id_,*_=line.split()
        s=symbol(code)
        check(evidence(root,code+"_"+id_)["url"].split("/")[-2]<=d,s)
        proposals[s]=[line]
        unresolved=[v for v in unresolved if v[:2]!=[s,d]]
    stock,by_id=ev.sources(tasks,shards)
    repairs={}
    for s,lines in proposals.items():
        # Strict independent-step replay. A failed proof cannot leave any partial mutation.
        j=p.ids[s]
        before={k:getattr(p,k)[:,j].copy() for k in ("factor","ref")}
        old={t:e[s] for t,e in p.actions.items() if s in e}
        try:
            result=bind(ev.repair,REVIEW="\n".join(lines),sources=lambda *_:(stock,by_id),
                        raw=extra_step(root,s,lines[0].split()[1],prices))(p,tasks,shards)
        except (ValueError,KeyError) as exc:
            for k,v in before.items():
                getattr(p,k)[:,j]=v
            for t,event in old.items():
                p.actions[t][s]=event
            unresolved.extend([s,line.split()[1],str(exc)] for line in lines)
            continue
        repairs.update(result)
        for r in result[s]["proofs"]:
            docs[r["document"]]=evidence(root,r["document"])
    bridges=interrupted(p,stock,by_id,root,docs)
    docs["300723_1209774233"]=evidence(root,"300723_1209774233")
    docs["002013_1213572663"]=evidence(root,"002013_1213572663")
    unresolved.append(["002013.SZ","2022-06-09","分红公告与独立阶跃差额超限"])
    conflicts=[dict(symbol="300723.SZ",day="2021-04-29",doc="300723_1209774233",
                    holder=[.25,.8],price_terms=[.245151,.784484],price=(50.5-.245151)/1.784484,
                    independent=27.916666666667197,archive_holder=[.25,.784484])]
    bundle_note="一品红实派与摊薄送转混用，独立阶跃与公告除权价冲突，保留阻断"
    conflicts.append(dict(symbol="002013.SZ",day="2022-06-09",doc="002013_1213572663",
                          holder=[.1,0],price=11.22,independent=11.32/1.0088604146256))
    bundle=dict(facts=facts,documents=docs,repairs=repairs,pending=unresolved,bridges=bridges,prices=prices,
                conflicts=conflicts,reason=bundle_note,
                terminal=p.terminal_evidence,registration=digest(path/"registration.json"))
    print(len(facts),len(repairs),len(unresolved),flush=True)
    return bundle,p


def publish(path):
    data,p=build(path)
    for key in ("factor","ref","halt"):
        q=path/(key+".npy")
        with q.open("xb") as f:np.save(f,getattr(p,key))
        data[key]=digest(q)
    save(path/"evidence.json",data)


def load(path):
    info=read(path/"evidence.json")
    check(info["registration"]==digest(path/"registration.json"),"登记")
    a=restore(OLD)
    p=a.p
    for key in ("factor","ref","halt"):
        q=path/(key+".npy")
        check(digest(q)==info[key],key)
        setattr(p,key,np.load(q,mmap_mode="r"))
    for s,(last,k,mark) in info["terminal"].items():
        if s not in p.terminal_evidence:
            old=next(t for t in p.actions if t>last and s in p.actions[t])
            act=p.actions[old].pop(s)
            p.actions[k][s]=act
    p.terminal_evidence=info["terminal"]
    return a


if __name__=="__main__":
    publish(folder(sys.argv[1]))
