"""Isolated launcher. All experiment outputs are append-only under b_cost_ablation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

from .snapshot import restore, save, read, digest, CACHE, PIN, ROOT, CERT
from .variants import ARMS, forecasts
from .evaluation import examine, finalize, contrasts, tour
from .random_control import diagnose

SCOPES=("history","fitted","common")


def setup():
    global panel,streams
    panel=restore()
    streams=forecasts()


def compute(job):
    arm,rule,cap,scope,folder=job
    label=f"{arm}_{rule}_{cap}"
    start=time.monotonic()
    if scope=="matrix":
        table,delta=examine(panel,streams[arm],arm,rule,cap)
        save(folder/(label+".json"),table)
        print(label,"核账通过",round(time.monotonic()-start,1),flush=True)
        return label,delta
    path=folder/("placebo_"+label+"_"+scope+".json")
    if not path.exists():
        report=diagnose(panel,streams[arm],arm,rule,scope)
        save(path,report)
        print(label,scope,"随机对照",report["summary"]["status"],round(time.monotonic()-start,1),flush=True)
    return label,None


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--placebo",action="store_true",help="200 fixed seeds per rule and interval at 200k")
    p.add_argument("--workers",type=int,choices=range(1,9),default=4)
    return p


def run(args):
    folder=ROOT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(exist_ok=False)
    print("输出",folder,flush=True)
    # Freeze the full family before any performance calculation.
    matrix=[(arm,rule,cap,"matrix",folder) for rule in ("E2","E1","E0")
            for arm in ARMS for cap in tour.CAPITALS]
    controls=[(arm,rule,200000,s,folder) for s in SCOPES for rule in ("E2","E1","E0")
              for arm in ("B3","B1","B2","B_base")] if args.placebo else []
    prereg=dict(snapshot=PIN,certificate=digest(CERT),signals=read(CACHE/"signals.json"),
        matrix=[j[:4] for j in matrix],controls=[j[:4] for j in controls],
        version={f.name:digest(f) for f in Path(__file__).parent.glob("*.py")},
        primary="history 36 Holm, 2000 circular 20/60-day blocks",
        supplementary="fitted and common use separate 36-member families; 81 direct comparisons",
        seeds=[310000,310199],matching="industry x board x ADV quintile, fallback adjacent quintile")
    save(folder/"protocol.json",prereg)
    with ProcessPoolExecutor(args.workers,initializer=setup) as pool:
        jobs=[pool.submit(compute,j) for j in matrix+controls]
        delta=dict(j.result() for j in jobs[:len(matrix)])
        results={label:read(folder/(label+".json")) for label in delta}
        finalize(results)
        diffs=contrasts(delta)
        save(folder/"paired.json",diffs)
        save(folder/"matrix.json",results)
        for job in jobs[len(matrix):]:
            job.result()
    complete(folder)
    return folder


def complete(folder):
    protocol=read(folder/"protocol.json")
    results=read(folder/"matrix.json")
    for arm,rule,cap,s in protocol["controls"]:
        label=f"{arm}_{rule}_{cap}"
        row=read(folder/("placebo_"+label+"_"+s+".json"))["summary"]
        if abs(row["observed"]-results[label][s]["net"])>1e-10:
            raise ValueError("安慰剂与主账不一致")
        results[label][s]["placebo"]=row
    save(folder/"results.json",dict(protocol=protocol,results=results,paired=read(folder/"paired.json")))
    print("已完成",folder,flush=True)


if __name__=="__main__":
    run(parser().parse_args())
