"""Read-only research extension. The 3.0.0 stock schema stays frozen."""
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from . import release

router = APIRouter(prefix="/api/v3")
DATA = Path(__file__).resolve().parents[3] / "data/v3_research"
RUN = DATA / "stage2_5_etf_opt/20261220_193138_450691"
PREVIOUS = DATA / "stage2_etf_screen/20261220_191048_922741"


def checked(path, fingerprint):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != fingerprint:
        raise ValueError("snapshot checksum")
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


@lru_cache(maxsize=1)
def snapshot():
    manifest = json.loads((RUN / "manifest.json").read_bytes())

    def load(file):
        return checked(RUN / file, manifest[file])

    reg = load("registration.json")
    old = checked(PREVIOUS / "summary.json", reg["pins"][(PREVIOUS / "summary.json").relative_to(DATA.parents[1]).as_posix()])
    paths = load("paths.json.gz")
    summary = load("summary.json")
    years = load("yearly_metrics.json")
    if (summary["run"] != RUN.name or summary["prior"] != PREVIOUS.name or
            summary["yearly"] != years or summary["n"] != len(paths["dates"]) or
            summary["registration_sha256"] != manifest["registration.json"] or
            old["last"] != summary["last"]):
        raise ValueError("inconsistent runs")
    return reg, summary, years, paths, load("diagnostics.json"), load("bootstrap.json"), old


@lru_cache(maxsize=1)
def spectrum(rid):
    folder=release.STAGE3
    manifest=json.loads((folder/'manifest.json').read_bytes())
    def load(name):
        return checked(folder/name,manifest[name])
    reg,summary,paths,years,diag,tests=(
        load('registration.json'),load('summary.json'),load('paths.json.gz'),
        load('yearly_metrics.json'),load('diagnostics.json'),load('bootstrap.json'))
    if (summary['run']!=folder.name or summary['prior']!=RUN.name or years!=summary['yearly']
            or summary['registration_sha256']!=manifest['registration.json']
            or summary['last']!=release.current()['etf_backtest'] or reg['inputs']['snapshot']!=release.PIN):
        raise ValueError('mixed releases')
    return reg,summary,paths,years,diag,tests


# Kept out of the frozen five-endpoint OpenAPI export.
@router.get("/etf-board", include_in_schema=False)
def board(region: Literal["global", "ex513500", "domestic"] = "global",
          fee: Literal["base", "no_floor", "double"] = "base",
          study: Literal["stage25","stage3"]="stage25",release_id:str|None=None):
    try:
        r=release.current()
        if release_id and r['release_id']!=release_id:
            raise HTTPException(409,"发布已更新，请刷新页面")
        reg, s, years, paths, diag, boot, old = snapshot()
        quotes=diag['quotes']
        lot=reg['lot']
        prior_gates=s['gates']
        if study=='stage3':
            old=s
            reg,s,paths,years,newdiag,boot=spectrum(r['release_id'])
            diag={'checks':{**diag['checks'],**newdiag['checks']}}
            if old['last']!=s['last']:
                raise ValueError("mismatched ETF dates")
        items = {}
        missing = set()
        for name in s["strategies"]:
            key = f"{region}_{fee}_{name}"
            q = diag["checks"][key]
            plan = q["log"][-1]
            missing.update(map(tuple, q["unpriced"]))
            nav = paths["paths"][key]["nav_fen"]
            if len(nav) != s["n"] or len(years[region][fee][name]) != 9:
                raise ValueError("incomplete series")
            drawdowns = {}
            for window in ('walk','all'):
                peak = reg['capital'] * 100
                values = []
                for day, v in zip(paths['dates'],nav):
                    if window=='walk' and day[:4]<'2022':
                        peak=v
                        continue
                    if window=='walk' and day[:4]>'2025':
                        break
                    peak=max(peak,v)
                    values.append(v/peak-1)
                drawdowns[window]=values
            items[name] = dict(drawdowns=drawdowns,stats=s["stats"][region][fee][name], yearly=years[region][fee][name],
                               weights=plan["weights"], signal=plan["day"], nav=nav,
                               gate=s["gates"].get(name,prior_gates.get(name)),
                               band=reg["band_yuan"] if name not in ('B0','B1','Twin') else None)
        latest=None
        if study=='stage3':
            latest=next(x for x in reversed(newdiag['months']) if x['quarter'])
        return dict(run=s["run"], previous=s["prior"], as_of=s["last"], strategies=s["strategies"],gear=latest,
                    region=region, fee=fee, dates=paths["dates"], capital=reg["capital"], lot=lot,
                    quotes=quotes, missing=sorted(missing), items=items, tests=boot,
                    release_id=r['release_id'],study=study,window=reg.get("calendar",reg.get("windows")),
                    walk=[t for t in paths["dates"] if "2022" <= t[:4] <= "2025"],
                    ppm=reg["ppm"], cost=reg["fees"][fee],
                    prior_stats={key:{window:dict(v,cost_total=round(v['commission']+v['slippage'],2))
                                 for window,v in pair.items()} for key,pair in
                                 (old["stats"]["global"][fee] if study=="stage3" else old["stats"][fee]).items()},
                    ledger_error_fen=s["ledger_error_fen"])
    except (OSError, KeyError, IndexError, ValueError, EOFError) as exc:
        raise HTTPException(status_code=503, detail="ETF 快照缺失或校验未通过，已停止展示。") from exc
