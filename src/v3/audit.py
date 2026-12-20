"""Integrity checks and point-in-time raw/adjusted reconciliation."""
import json
import math
import re
from statistics import median
from collections import Counter, defaultdict

def reconcile(prev, current, event, slope=1):
    """Ex-reference price from a TDX category-1 event (cash and shares per ten)."""
    cash = (event.get("fenhong") or 0)/10
    shares = (event.get("songzhuangu") or 0)/10
    rights = (event.get("peigu") or 0)/10
    ref = (prev["close"]-cash+rights*(event.get("peigujia") or 0))/(1+shares+rights)
    if ref <= 0:
        return None, False
    if slope is None or prev.get("qfq_close") is None or current.get("qfq_close") is None:
        return ref, None
    # Audit only. Slope is estimated within the previous event-free segment.
    a = current["qfq_close"] - prev["qfq_close"]
    b = current["close"] - ref
    return ref, abs(a-b*slope) <= max(.03, abs(b*slope)*.015)


def event_match(tx, x):
    if not tx or not x:
        return None
    shares = sum(float(n) for n in re.findall(r"[送转]([0-9.]+)股",tx.get("FHcontent","")))
    return (abs(float(tx.get("fh_sh") or 0)-(x.get("fenhong") or 0)) < .001 and
            abs(shares-(x.get("songzhuangu") or 0)) < .001 and not x.get("peigu"))


def carry(rows,events):
    """A trailing unpriced action invalidates the NEXT shard, never the last quote."""
    if not rows:
        return {"event_factor":None}
    last=rows[-1]
    if any(e["source"]=="xdxr" and e["date"]>last["date"] and
           json.loads(e["payload"]).get("category")==1 for e in events):
        return dict(last,event_factor=None)
    return last


def merge(symbol, tables, counts, prior=None,*,legacy=False):
    by_day = defaultdict(dict)
    events = defaultdict(list)
    factors = {}
    for name,rows in tables.items():
        for row in rows:
            day = row["date"]
            if name=="sina_factor":
                v=row["divisor"]
                if day in factors or not math.isfinite(v) or v<=0:
                    raise ValueError(f"invalid factor {symbol} {day}")
                factors[day]=v
                continue
            if name != "xdxr":
                if name in by_day[day]:
                    raise ValueError(f"duplicate day {symbol} {name} {day}")
                by_day[day][name] = row
            if row.get("event"):
                events[day].append((name,json.loads(row["event"])))
    out = []
    previous = prior
    slopes = []
    factor = (prior or {}).get("event_factor",1.0)
    if prior and not prior.get("date"):
        previous = None
    off_calendar = {d for d,values in events.items() if d not in by_day and
                    any(s=="xdxr" and v.get("category")==1 for s,v in values)}
    counts["off_calendar_events"] += len(off_calendar)
    # legacy only replays sealed v1 derived files against their original hashes.
    if "xdxr" not in tables or (legacy and off_calendar):
        factor = None
    first_gap=min(off_calendar,default=None)
    changes=sorted(factors.items(), reverse=True)
    divisor=None
    for d in sorted(by_day):
        if first_gap and d>=first_gap:
            factor=None
        obs = by_day[d]
        order = [s for s in ("tencent","eastmoney","sohu","sina","tdx","tushare","baostock","sina_history","csi","eastmoney_check") if s in obs]
        order.extend(sorted(s for s in obs if s.startswith("moneytree_")))
        if sum(s.startswith("moneytree_") for s in order)>1:
            raise ValueError(f"重复成交额证据 {symbol} {d}")
        src = order[0]
        first = obs[src]
        match = all(abs(first[k]-row[k]) <= .01001 for k in ("open","high","low","close")
                    for row in obs.values())
        if len(obs)>1:
            counts["overlap"] += 1
            counts["agree"] += int(match)
        if not match:
            counts["conflict"] += 1
            previous = factor = None
            continue
        row = dict(symbol=symbol,date=d,source=src,verified=len(obs)>1,
                   sources=",".join(order),**{k:first[k] for k in ("open","high","low","close","volume")})
        for k in ("amount","turn","qfq_close","adj_factor","is_st"):
            s = next((s for s in order if obs[s].get(k) is not None),None)
            row[k] = obs[s][k] if s else None
            row[k+"_source"] = s
        row.update(ex_reference=None,ex_check=None,event_agreement=None)
        # Sina publishes a divisor, not a return or a PIT prediction feature.
        while changes and changes[-1][0]<=d:
            _,divisor=changes.pop()
        if divisor:
            if row["adj_factor"] is None:
                row.update(adj_factor=1/divisor,adj_factor_source="sina_factor")
            if row["qfq_close"] is None:
                row.update(qfq_close=row["close"]/divisor,qfq_close_source="sina_factor")
        e = next((v for s,v in events[d] if s=="xdxr" and v["category"]==1),None)
        tx = next((v for s,v in events[d] if s=="tencent"),None)
        # Require an independent factor step on exactly the event date.
        old=previous and previous.get("date")
        calibrated=old and divisor and any(k<=old for k in factors)
        jump=calibrated and d in factors and divisor!=factors[max(k for k in factors if k<=old)]
        step=None
        if jump:
            step=previous["close"]*divisor/factors[max(k for k in factors if k<=old)]
            if not e and not tx:
                counts["event_gap"]+=1
                factor=None
        if tx or e:
            row["event_agreement"] = event_match(tx,e)
        if e and previous:
            ratio = 1 + ((e.get("songzhuangu") or 0)+(e.get("peigu") or 0))/10
            slope = median(slopes[-20:])*ratio if slopes else None
            ref,check = reconcile(previous,row,e,slope)
            if calibrated and not tx:
                check=bool(ref and step and abs(step-ref)<=.01001) if step else None
                row["event_agreement"]=check
                if check:
                    counts["factor_reference_matches"]+=1
            row.update(ex_reference=ref,ex_check=check)
            counts["ex_ok" if check else "ex_unchecked" if check is None else "ex_review"]+=1
            if factor and ref and row["event_agreement"] and check is True:
                factor *= previous["close"]/ref
            else:
                factor = None
        elif tx or e:
            factor = None
            counts["ex_unchecked"] += 1
        if tx or e:
            counts["events_matched" if row["event_agreement"] else "event_gap"] += 1
            slopes = []
        elif previous and previous.get("qfq_close") and row.get("qfq_close"):
            delta = row["close"]-previous["close"]
            if abs(delta) >= .1:
                slopes.append((row["qfq_close"]-previous["qfq_close"])/delta)
        # Research factor only. Never promote an unverified chain after a discrepancy.
        row["event_factor"] = factor if symbol not in ("000300.SH","000905.SH","000852.SH","000985.SH","000001.SH") else None
        row["event_factor_source"] = "xdxr+tencent" if row["event_factor"] is not None else None
        if row["event_factor"] is not None and divisor and not tx:
            row["event_factor_source"]="xdxr+sina_factor"
        previous = row
        out.append(row)
    return out, [dict(symbol=symbol,date=d,source=s,payload=json.dumps(v,ensure_ascii=False))
                 for d,values in events.items() for s,v in values]


def audit(store,mode):
    from .report import build
    return build(store,mode)
