"""Opt-in read-only PIT metadata. No joins, no market data discovery."""
from bisect import bisect_left, bisect_right
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .pit_sources import HOME, ROOT, REFERENCE, safe, sha


def directory(value):
    # Check the lexical allow-list before any filesystem operation.
    if HOME/Path(value)!=ROOT:
        raise ValueError("只允许 data/v3_research/pit_meta")
    return safe(ROOT)


class Sectors:
    """Compact day/stock lookup, preserving gaps and point-in-time truncation."""
    def __init__(self,periods,n):
        self.periods=periods
        self.n=n
        self.first=min((rows[0][0] for rows in periods.values() if rows),default=n)
        self.first=min(n,self.first)

    def __bool__(self):
        return self.first<self.n

    def get(self,key,default=None):
        t,s=key
        if not 0<=t<self.n:
            return default
        rows=self.periods.get(s,())
        i=bisect_left(rows,(t+1,))-1
        if i>=0 and t<rows[i][1]:
            return rows[i][2]
        return default

    def truncate(self,n):
        return Sectors({s:[(lo,min(n,hi),g) for lo,hi,g in rows if lo<n]
                        for s,rows in self.periods.items()},min(self.n,n))


def intervals(market,rows,industry):
    ends={}
    for row in rows:
        s=row["symbol"]
        if s not in market.ids or industry and row["is_static_fallback"]:
            continue
        start,end=row["effective_date"],row["end_date"]
        if not start or not end or start>end or start<=ends.get(s,""):
            raise ValueError("PIT 区间重叠或逆序 "+s)
        ends[s]=end
        if industry:
            pub=row["published_date"]
            if not pub or pub>=start or not row["industry"]:
                raise ValueError("行业时点未通过 "+s)
        elif row["state"]!="unknown" and (not row["known_at"] or row["known_at"]>start):
            raise ValueError("警示时点未通过 "+s)
        lo=bisect_left(market.days,start)
        hi=bisect_right(market.days,end)
        if hi>lo:
            yield s,lo,hi,row


def overlay(p,industries,risks):
    groups={}
    for s,lo,hi,row in intervals(p,industries,True):
        groups.setdefault(s,[]).append((lo,hi,row["industry"]))
    p.sector=Sectors(groups,len(p.days))
    p.exit_only=np.zeros(p.st.shape,bool)
    values={"normal":0,"ST":1,"*ST":1,"delisting":0,"unknown":-1}
    conflicts=0
    # The sidecar is the authority in opt-in mode. Incompatible raw flags
    # become unknown. A missing sidecar interval cannot grant permission.
    flags=np.full_like(p.st,-1)
    for s,lo,hi,row in intervals(p,risks,False):
        flag=values[row["state"]]
        j=p.ids[s]
        raw=p.st[lo:hi,j]
        clash=(raw>=0)&(flag>=0)&(raw!=flag)
        conflicts+=int(clash.sum())
        flags[lo:hi,j]=np.where(clash,-1,flag)
        p.exit_only[lo:hi,j]=row["state"]=="delisting"
    p.st=flags
    p.quality["unknown_st"]=int(((p.st<0)&np.isfinite(p.close)).sum())
    raw_annual=p.quality.get("annual",{})
    annual={year:list(counts) for year,counts in raw_annual.items()}
    for year,counts in annual.items():
        ix=slice(bisect_left(p.days,year),bisect_right(p.days,year+"-12-31"))
        counts[2]=int(((flags[ix]>=0)&np.isfinite(p.close[ix])).sum())
    if annual:
        p.quality["annual"]=annual
    return dict(industry_symbols=len(groups),conflict_days=conflicts,raw_annual=raw_annual,
                exit_only_days=int(p.exit_only.sum()),static_used=False)


def attach(p,value):
    root=directory(value)
    raw=safe(root/"pit_manifest.json").read_bytes()
    manifest=json.loads(raw)
    if manifest["schema"]!=1 or manifest["reference_sha256"]!=sha(REFERENCE.read_bytes()):
        raise ValueError("PIT 与证券母表版本不一致")
    def read(name):
        buf=safe(root/name).read_bytes()
        if sha(buf)!=manifest["files"][name]:
            raise ValueError("PIT 哈希不一致 "+name)
        return buf
    def rows(name):
        from io import BytesIO
        for part in pq.ParquetFile(BytesIO(read(name))).iter_batches(batch_size=4096):
            yield from part.to_pylist()
    for name in ("industry_audit.json","st_audit.json","st_events.parquet"):
        read(name)
    info=overlay(p,rows("industry_pit.parquet"),rows("st_history_pit.parquet"))
    info.update(manifest_sha256=sha(raw),reference_sha256=manifest["reference_sha256"])
    p.quality["pit_meta"]=info
    return info
