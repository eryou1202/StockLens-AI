"""Reviewed public notices. In-memory overlay for the exact witnessed snapshot only."""
import hashlib
import io
import json
import math
import sqlite3
import numpy as np
import pyarrow.parquet as pq

PRICES="f53dba87f2c1e708915476aeb375a1a15c286d9a881efdb42663a1b9348e1c47"
RAW="fa0f7e87ad5ea9a1c447c3532436e82feaf2ef0c83755f7641435d8801a792d6"
NOTICES={
    "002806_resume.pdf": {
        "url": "https://static.cninfo.com.cn/finalpage/2018-08-28/1205342045.PDF",
        "sha256": "f8347b7b28ae319dc12e619660166a9ae367adf107bd593f69aecdb43fef1454"
    },
    "002806_stop.html": {
        "url": "https://www.szse.cn/disclosure/notice/temp/t20180629_553233.html",
        "sha256": "7d3623c0f2746e35da8b6fb21ea67f8d9bbcc425a23abbe893a248b3606c7490"
    },
    "003035_action.pdf": {
        "url": "https://static.cninfo.com.cn/finalpage/2025-01-18/1222366751.PDF",
        "sha256": "c5c9c7680dd30461b649490b8ca2665026f4ca41fff9091ba14a292ce494881a"
    },
    "003035_factor.js": {
        "url": "https://finance.sina.com.cn/realstock/company/sz003035/qfq.js",
        "sha256": "0bcbb2253b31deb4bc88f9c780f5bc3a2cc72f3b6b2d9e188e487b1dfc3a5a3d"
    },
    "300431_resume.pdf": {
        "url": "https://static.cninfo.com.cn/finalpage/2020-10-27/1208613418.PDF",
        "sha256": "aaa3c5d23ec6fe74c3475b71e5cee524a9488b94d43b277e609b860e2d541567"
    },
    "300431_stop.pdf": {
        "url": "https://static.cninfo.com.cn/finalpage/2020-07-07/1208012869.PDF",
        "sha256": "6da131949c52b6ab9e1ec5f0bfa30e3409a39505e0556424a74d69a84c71fb46"
    },
    "301310_action.pdf": {
        "url": "https://static.cninfo.com.cn/finalpage/2026-05-13/1225302534.PDF",
        "sha256": "9282a4fb1fbb00ce25d17cfce07aa3c71ad3a6337bc8c6ce8e1920136264a4cd"
    },
    "603056_exit.pdf": {
        "url": "https://static.cninfo.com.cn/finalpage/2026-03-26/1225030503.PDF",
        "sha256": "cc29deced35a496817c6ce6fa5c98bbea0063b72f2177e1023db9c3bc8afdc74"
    },
    "603056_option.pdf": {
        "url": "https://static.cninfo.com.cn/finalpage/2026-03-05/1224995924.PDF",
        "sha256": "ef360f083adcb7dda0edc90698a70fbe756849f7fbfc007a1bdfcf58ad3e2f37"
    }
}

# Symbol, first day without trading, first session back, reviewed length.
STOPS=(("300431.SZ","2020-07-01","2020-09-21",58),
       ("002806.SZ","2018-06-29","2018-07-06",5))
# Effective day, holder cash/bonus, reference cash/bonus, canonical years.
TERMS={"301310.SZ":("2026-05-19",.25,.4,.2490049,.3984079,[39358]),
       "003035.SZ":("2025-01-24",.006,0,.006,0,[32921,38142])}


def check(ok,message):
    if not ok:
        raise ValueError("持仓凭证不一致 "+message)


def verified_files(folder):
    for name,item in NOTICES.items():
        path=folder/name
        check(path.resolve()==path and hashlib.sha256(path.read_bytes()).hexdigest()==item["sha256"],name)


def step_reference(previous,cash,bonus,old,new,*,already_checked=False):
    price=(previous-cash)/(1+bonus)
    # Already verified later events keep their original reference. Cross-check
    # those to half a mill (original audit uses 0.01001 yuan).
    tolerance=.0005 if already_checked else .00001
    check(0<new<old and price>0 and abs(previous*new/old-price)<tolerance,"公告与独立因子阶跃")
    return price


def restore_chain(root,p,s,terms):
    # Normal raw replay has already proved canonical identity. Recheck all subsequent
    # action dates against independent divisor steps before propagating any factor.
    first,cash,bonus,virtual_cash,virtual_bonus,ids=terms
    with sqlite3.connect((root/"state.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        sha,=db.execute("SELECT sha FROM shards WHERE source='sina_factor' AND task=? AND status='ok'",
                        (ids[-1],)).fetchone()
    path=root/"raw/sina_factor"/f"{ids[-1]:06d}_{sha}.parquet"
    raw=path.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==sha,s)
    steps={r["date"]:r["divisor"] for r in pq.ParquetFile(io.BytesIO(raw)).read().to_pylist()}
    j=p.ids[s]
    start=p.days.index(first)
    ix={d:t for t,d in enumerate(p.days)}
    prior=start-1
    factor=float(p.factor[prior,j])
    check(math.isfinite(factor) and factor>0,s+" prior")
    actions={p.days[t]:v[s] for t,v in p.actions.items() if t>=start and s in v}
    check(set(actions)=={d for d in steps if first<=d<=p.days[-1]},s+" steps")
    check(actions[first].dividend==cash and actions[first].bonus==bonus,s+" payout")
    if s=="003035.SZ":
        from .repair import factors
        extra=factors((root.parent/"holding_review/notices/003035_factor.js").read_bytes(),"sz003035","qfq",first)
        check(all(steps[r["date"]]==r["divisor"] for r in extra if r["date"]>= "2024-06-27"),s+" factor")
    restored=[]
    checks=[]
    previous=None
    for task in ids:
        for r in pq.ParquetFile(root/"canonical"/f"{task}.parquet").read().to_pylist():
            d=r["date"]
            t=ix[d]
            check(r["symbol"]==s and np.float32(r["close"])==p.close[t,j],s+d)
            if t>=start:
                check(t==prior+1 and r["event_factor"] is None and previous is not None,s+d+" gap")
                if d in actions:
                    a=actions[d]
                    check(not a.delist and r["verified"] and previous["verified"],s+d)
                    if d==first:
                        c,b=virtual_cash,virtual_bonus
                        if s=="003035.SZ":
                            check(r["event_agreement"] is True and r["ex_check"] is None,s+d)
                    else:
                        check(r["event_agreement"] is True and r["ex_check"] is True,s+d)
                        c,b=a.dividend,a.bonus
                    old=steps[max(k for k in steps if k<=previous["date"])]
                    price=step_reference(previous["close"],c,b,old,steps[d],already_checked=d!=first)
                    if s=="003035.SZ" and d==first:
                        check(abs(r["qfq_close"]-previous["qfq_close"]-(r["close"]-price))<.002,s+d)
                    factor*=previous["close"]/price
                    checks.append(dict(date=d,previous=previous["close"],cash=a.dividend,bonus=a.bonus,
                                       price_cash=c,price_bonus=b,reference=price,divisors=[old,steps[d]]))
                else:
                    check(r["ex_reference"] is None and r["event_agreement"] is None,s+d)
                restored.append(factor)
                prior=t
            previous=r
    check(prior==len(p.days)-1 and len(checks)==len(actions),s+" incomplete")
    p.ref[start,j]=checks[0]["reference"]
    p.factor[start:,j]=restored
    return dict(rows=len(restored),steps=checks,factor_sha256=sha)


def install(root,p,ref,raw_hash):
    if p.quality.get("hash")!=PRICES:
        return None
    return _install_verified(root,p,ref,raw_hash)


def _install_verified(root,p,ref,raw_hash):
    """Caller verifies the derived snapshot. Notices and raw hashes remain mandatory."""
    check(raw_hash==RAW and ref["sessions"]==p.days,"snapshot")
    verified_files(root.parent/"holding_review/notices")
    events={s:restore_chain(root,p,s,v) for s,v in TERMS.items()}
    halts=[]
    added=0
    for s,lo,hi,n in STOPS:
        i,k,j=p.days.index(lo),p.days.index(hi),p.ids[s]
        check(k-i==n and p.close[i-1,j]>0 and p.close[k,j]>0 and
              not np.isfinite(p.close[i:k,j]).any(),s+" suspension")
        added+=int((~p.halt[i:k,j]).sum())
        p.halt[i:k,j]=True
        halts.extend([[s,d] for d in p.days[i:k]])
    s="603056.SH"
    j=p.ids[s]
    last=p.days.index("2026-01-20")
    exit_day=p.days.index("2026-03-31")
    check(next(r["delist_date"] for r in ref["securities"] if r["symbol"]==s)==p.days[exit_day-1],s)
    check(round(float(p.close[last,j])*100)==1885 and p.factor[last,j]>0 and
          p.halt[last+1:exit_day,j].all() and not np.isfinite(p.close[last+1:,j]).any()
          and not p.halt[exit_day:,j].any(),s+" terminal")
    check([t for t in sorted(p.actions) if t>last and s in p.actions[t]]==[exit_day+1],s+" action")
    action=p.actions[exit_day+1].pop(s)
    check(action.delist and action.recovery is None and not action.bonus and not action.dividend,s)
    p.actions[exit_day][s]=action
    p.terminal_evidence={s:(last,exit_day,1885)}
    return dict(notices=NOTICES,halts=halts,additional_halts=added,events=events,
                frozen=dict(symbol=s,last=p.days[last],exit=p.days[exit_day],mark_fen=1885,recovery=None))


def frozen_proof(p,book,fills,start):
    """Verify whole frozen custody sequence, never count it as a traded quote.

    Mark is the last verified closing price in fen. Zero recovery is a separate
    stress path. A prefix that lacks the anchor cannot prove custody.
    """
    proven=set()
    invalid=set()
    for s,(anchor,exit_day,mark) in getattr(p,"terminal_evidence",{}).items():
        if book.last<exit_day:
            continue
        j=p.ids[s]
        tail=book.daily[max(0,exit_day-start):]
        if start>anchor:
            continue  # unpriced rows still fail the ordinary audit
        before=book.daily[anchor-start]
        lot=before["holdings"].get(s)
        if not lot:
            continue
        event=p.actions.get(exit_day,{}).get(s)
        ok=(lot[0]>0 and lot[1]==mark and not p.halt[anchor,j] and
            round(float(p.close[anchor,j])*100)==mark and p.factor[anchor,j]>0 and
            event and event.delist and event.recovery is None and not event.bonus and not event.dividend)
        for t,row in enumerate(book.daily[anchor+1-start:],anchor+1):
            expected=[]
            if t==exit_day:
                expected=[dict(symbol=s,dividend=0,bonus=0,delist=True)]
                if getattr(book,"zero",False):
                    expected[0].update(liquidated=True,recovery=0)
            closed=t>=exit_day and getattr(book,"zero",False)
            ok=(ok and row["date"]==p.days[t] and s not in fills[row["date"]]
                and not np.isfinite(p.close[t,j]) and bool(p.halt[t,j])==(t<exit_day)
                and [a for a in row["actions"] if a["symbol"]==s]==expected
                and row["holdings"].get(s)==(None if closed else lot)
                and (closed or row["frozen"]>=lot[0]*mark) and row["delta"]==0)
            if not ok:
                invalid.add((row["date"],s))
                break
        if ok and not getattr(book,"zero",False):
            proven.update((row["date"],s) for row in tail)
    return proven,invalid
