"""Offline by default. Use --fetch to resume bounded public gap collection."""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.v3 import tier1 as t
from src.v3.harvest import exclusive, Store, atomic
from src.v3.halt_evidence import NOTICE_SHA, NOTICE_URL


def main():
    p=argparse.ArgumentParser(description="全库定点补证，默认只对缓存做离线核查")
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--apply",action="store_true")
    p.add_argument("--seconds",type=int,default=1080,choices=range(30,1141),metavar="30..1140")
    a=p.parse_args()
    with exclusive(t.FOLDER):
        store=Store(t.FOLDER)
        try:
            t.snapshot(store)
            if a.fetch:
                start=t.time.monotonic()
                for source in ("sse","em"):
                    for key,records in t.suspension_pages(source,False):
                        print(source,key,len(records),flush=True)
                list(t.szse(False))
                path=t.CACHE/"cninfo"/(NOTICE_SHA+".pdf")
                if not path.exists():
                    res=t.requests.get(NOTICE_URL,timeout=12)
                    res.raise_for_status()
                    if hashlib.sha256(res.content).hexdigest()!=NOTICE_SHA:
                        raise ValueError("公告需人工重新核验")
                    atomic(path,res.content)
                t.fetch_daily(a.seconds-(t.time.monotonic()-start))
            fixes=t.prepare()
            if a.apply:
                t.commit(store,fixes)
                from src.v3.audit import audit
                audit(store,"full")
        finally:
            store.db.close()


if __name__=="__main__":
    main()
