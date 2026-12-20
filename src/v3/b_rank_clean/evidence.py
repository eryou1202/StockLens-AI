"""Reviewed CNINFO notices. Holder and ex-price terms are per share, not per ten."""
from collections import Counter,defaultdict
from dataclasses import replace
import io,json
import numpy as np
import pyarrow.parquet as pq
from ..audit import merge,carry
from ..holding_evidence import check,step_reference
from .build import read,digest,PARENT
from .verify import fingerprint

DOCS="b8a69450bf1316dc455d5d25528100afd51a0194ba22b84c250a2df07023e6a0"
REVIEW="""002043 2021-07-05 1210354491 .2 0 .1891548 0
002191 2023-08-31 1217633226 .4 0 .389658 0
002830 2026-06-04 1225335613 .2 .4 .1970751 .3941502
002881 2022-06-10 1213590295 .136 .3 .134333 .296323
002901 2026-07-07 1225395495 .6 0 .5860232 0
300109 2022-05-30 1213465041 .5055554 0 .488599 0
300685 2022-05-31 1213481837 .23 .8 .2292785 .7974906
300889 2025-06-09 1223720540 0 .4 0 .3978517
300980 2026-09-30 1225576557 0 .4 0 .3901769
301107 2025-06-06 1223713251 .7 .4 .6918489 .3953422
301229 2025-05-26 1223572275 .178 .4 .1766448 .3969546
301367 2026-05-28 1225319753 .66 .4 .6571337 .3982628
301589 2025-05-23 1223569200 .65 0 .6370177 0
600998 2021-06-17 1210183676 .5 0 .4880 0
603001 2021-06-07 1210130508 .5 0 .47731 0
603505 2021-06-28 1210301020 .3 .3 .2984 .2984
603566 2021-06-17 1210198457 .5 0 .4893 0
603611 2021-06-09 1210151227 .3 0 .2892 0
603879 2021-06-29 1210301361 .0079 .3 .0078 .2968
688239 2025-06-03 1223682735 .22 .3 .2189 .2985
688286 2026-07-02 1225388761 .27 .4 .2680 .3970
688311 2023-08-25 1217576321 0 .4 0 .39759
300109 2026-06-23 1225372068 .2 .2 .1933795 .1933795
603611 2022-06-10 1213612717 .55 0 .5303 0
603611 2023-06-05 1216935437 .55 0 .5303 0
603505 2022-07-07 1213897316 .24 .4 .2373 .3954
603505 2023-06-13 1217002122 .16 .4 .1587 .3967
301589 2025-09-01 1224570666 .56 0 .5488153 0
301589 2026-05-29 1225325923 .9 0 .8596843 0
301589 2026-09-16 1225556031 .68 0 .6538285 0"""

EXTRA="""603093 2026-08-10 1225448676 .069 .45 .0684 .4458
603858 2021-08-02 1210564848 .526 0 .510 0
603858 2022-08-16 1214250130 .36 0 .349 0"""
EXTRA_SHA={"603093_1225448676":"9682bfd31c2fdd66c9a4b1889ed1d47c503b73b7e81b099876fd408a40048d9c",
           "603858_1210564848":"ae4a52d0dc7435cd95ba6101b16e38f1546d6ae4984c0ce03ac6263ee14bb41b",
           "603858_1214250130":"49ee8b9533d89127f529840da56650512c95f55c08d55f628eb9ce9884653bd2"}


def notices(path,followup=False):
    docs={}
    for key in [a+"_"+b for a,_,b,*_ in map(str.split,REVIEW.splitlines())]+[
            "002118_stop","002118_exit","002143_exit","002630_1205447221","002721_1216729810"]:
        q=path/"notices"/(key+".pdf")
        doc=read(q.with_suffix(".pdf.meta.json"))
        check(digest(q)==doc["sha"],key)
        docs[key]=doc
    if not (path/"reviewed.json").exists():
        from .build import save
        special=["002118_stop","002118_exit","002143_exit","002630_1205447221","002721_1216729810"]
        save(path/"reviewed.json",{k:docs[k] for k in special}|docs)
    check(docs==read(path/"reviewed.json") and digest(path/"reviewed.json")==DOCS,"原公告")
    if followup:
        for key,h in EXTRA_SHA.items():
            q=path/"notices"/(key+".pdf")
            docs[key]=read(q.with_suffix(".pdf.meta.json"))
            check(digest(q)==docs[key]["sha"]==h,key)
    return docs


def raw(task,by_id):
    result={}
    for r in by_id[task]:
        src,sha=r["source"],r["sha"]
        buf=(PARENT/"raw"/src/f"{task:06d}_{sha}.parquet").read_bytes()
        check(__import__("hashlib").sha256(buf).hexdigest()==sha,src)
        result[src]=pq.ParquetFile(io.BytesIO(buf)).read(use_threads=False).to_pylist()
    return result


def sources(tasks,shards):
    by_id=defaultdict(list)
    stock=defaultdict(list)
    for r in shards:
        by_id[r["task"]].append(r)
    for r in sorted(tasks,key=lambda r:r["start"]):
        stock[r["symbol"]].append(r)
    return stock,by_id


def replay_prefix(p,tasks,shards,unpriced):
    stock,by_id=sources(tasks,shards)
    out={}
    for s,d in sorted(unpriced):
        key=s+"/"+d[:4]
        if key in out:
            continue
        prior=None
        for task in stock[s]:
            i=task["id"]
            tables=raw(i,by_id)
            rows,events=merge(s,tables,Counter(),prior)
            if task["start"]<=d<=task["end"]:
                part={src:[r for r in v if r["date"]<d] for src,v in tables.items()}
                left=merge(s,part,Counter(),prior)[0]
                right=[r for r in rows if r["date"]<d]
                check([r["date"] for r in left]==[r["date"] for r in right],key)
                out[key]=dict(task=i,event=d,rows=len(left),changed=sum(a!=b for a,b in zip(left,right)))
                break
            prior=carry(rows,events)
        check(key in out,key)
    examples={}
    for s,d in [("000881.SZ","2022-01-04"),("600717.SH","2026-01-05"),("603221.SH","2026-01-05")]:
        factor=float(p.factor[p.days.index(d),p.ids[s]])
        check(np.isfinite(factor) and factor>0,s)
        examples[s]=dict(date=d,factor=factor)
    return dict(shards=out,changed_shards=sum(bool(x["changed"]) for x in out.values()),
        changed_rows=sum(x["changed"] for x in out.values()),tested_rows=sum(x["rows"] for x in out.values()),
        examples=examples,conditional_mask_gain=0)


def repair(p,tasks,shards,followup=False):
    stock,by_id=sources(tasks,shards)
    ix={d:t for t,d in enumerate(p.days)}
    terms=defaultdict(dict)
    for line in (REVIEW+("\n"+EXTRA if followup else "")).splitlines():
        code,d,doc,*nums=line.split()
        terms[code+(".SH" if code.startswith("6") else ".SZ")][d]=(code+"_"+doc,*map(float,nums))
    review={}
    for s,actions in terms.items():
        j=p.ids[s]
        first=min(actions)
        prior=None
        proofs=[]
        restored=0
        for task in stock[s]:
            i=task["id"]
            tables=raw(i,by_id)
            # Virtual terms are used solely to replay the price factor. The ledger
            # receives actual entitlements from the original notice.
            for row in tables.get("xdxr",[]):
                d=row["date"]
                e=json.loads(row["event"])
                if d not in actions or e["category"]!=1:
                    continue
                doc,c,b,u,v=actions[d]
                check(not e.get("peigu") and abs((e.get("fenhong") or 0)/10-c)<1e-6 and
                      abs((e.get("songzhuangu") or 0)/10-b)<1e-6,s+d+"实派")
                row["event"]=json.dumps(dict(e,fenhong=10*u,songzhuangu=10*v))
            rows,events=merge(s,tables,Counter(),prior)
            steps={x["date"]:x["divisor"] for x in tables.get("sina_factor",[])}
            prev=prior
            for r in rows:
                d=r["date"]
                t=ix[d]
                if d in actions:
                    doc,c,b,u,v=actions[d]
                    a=p.actions[t][s]
                    check(r["verified"] and prev["verified"] and prev["event_factor"] and
                          r["event_factor"] and r["event_agreement"] and r["ex_check"] and
                          ix[prev["date"]]==t-1 and not a.delist and abs(a.dividend-c)<1e-6 and
                          abs(a.bonus-b)<1e-6 and not np.isfinite(p.factor[t,j]),s+d+"链")
                    old=steps[max(k for k in steps if k<=prev["date"])]
                    px=step_reference(prev["close"],u,v,old,steps[d])
                    check(abs(px-r["ex_reference"])<1e-9,s+d)
                    independent=prev["close"]*steps[d]/old
                    proofs.append(dict(day=d,document=doc,holder=[c,b],price_terms=[u,v],
                        previous=prev["close"],independent=independent,price=px,
                        original=float(p.ref[t,j]),difference=abs(px-independent),
                        task=i,sha={x["source"]:x["sha"] for x in by_id[i]}))
                    p.actions[t][s]=replace(a,dividend=c,bonus=b)
                    p.ref[t,j]=px
                if d>=first and r["event_factor"]:
                    check(np.float32(r["close"])==p.close[t,j] and not np.isfinite(p.factor[t,j]),s+d)
                    p.factor[t,j]=r["event_factor"]
                    restored+=1
                prev=r
            prior=carry(rows,events)
        check([r["day"] for r in proofs]==sorted(actions),s)
        review[s]=dict(proofs=proofs,restored=restored)
    return review


def custody(p,ref):
    stops=[]
    for s,lo,hi,key in [("002630.SZ","2018-06-20","2018-09-19","002630_1205447221"),
                        ("002721.SZ","2023-05-04","2023-05-05","002721_1216729810"),
                        ("002118.SZ","2023-06-16","2023-08-04","002118_stop")]:
        i,k,j=p.days.index(lo),p.days.index(hi),p.ids[s]
        check(p.close[i-1,j]>0 and (s=="002118.SZ" or p.close[k,j]>0)
              and not np.isfinite(p.close[i:k,j]).any(),s+"停牌")
        stops.append(dict(symbol=s,days=p.days[i:k],document=key,added=int((~p.halt[i:k,j]).sum())))
        p.halt[i:k,j]=True
    master={r["symbol"]:r["delist_date"] for r in ref["securities"]}
    frozen=[]
    for s,last,exit_day,mark in [("002143.SZ","2019-11-28","2019-11-29",25),
                                  ("002118.SZ","2023-06-15","2023-08-04",37)]:
        i,k,j=p.days.index(last),p.days.index(exit_day),p.ids[s]
        check(master[s]==p.days[k-1] and round(float(p.close[i,j])*100)==mark and
              p.factor[i,j]>0 and not np.isfinite(p.close[i+1:,j]).any() and
              p.halt[i+1:k,j].all() and not p.halt[k:,j].any(),s+"摘牌")
        check([t for t in sorted(p.actions) if t>i and s in p.actions[t]]==[k+1],s+"时点")
        action=p.actions[k+1].pop(s)
        check(action.delist and action.recovery is None and not action.bonus and not action.dividend,s)
        p.actions[k][s]=action
        p.terminal_evidence[s]=(i,k,mark)
        frozen.append(dict(symbol=s,last=last,exit=exit_day,mark_fen=mark,recovery=None,document=s[:6]+"_exit"))
    return stops,frozen
