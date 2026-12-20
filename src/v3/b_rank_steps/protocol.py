from datetime import datetime
from ..b_rank_clean.build import read,save,digest,BASE
from ..b_rank_clean.verify import fingerprint

OLD=BASE/"b_rank_clean_snapshot/20261220_004147_694298"
SOURCE=OLD.parent/"20261220_002632_607126"
OUTPUT=BASE/"b_rank_t1sell_t2buy"
PIN="7e2c481537b168b466a73887abfeaae996cb09a634dcb82e20f810879650ca95"
SCORE="98a1fb8cb93e96d37163462d48cde42de579bb01eb746076155467e02c52a915"
ARMS=["S1p0","S1p5","S1p10","S1p15","S2","S3"]
SEEDS=range(310000,310200)
RULES=dict(arms=ARMS,capital=200000,risk=.85,seeds=[310000,310199],
    schedule="First fitted T+1 and archived common segments (cash reset). Phase offset to sale. T close names, T+1 sell, T+2 buy once, same auction proceeds excluded. 20-session cycle incl. 1 transition day.",
    sizing="S1 6 slots. S2/S3 four cohorts of 2 in one cash book, staggered by 5 days. Keep other cohorts untouched. Use T NAV, close, lot targets; exclude live other-cohort names before selecting to avoid double counting. Net repeated expiring names. No redraw, leverage or redistribution. Original quote guards and 4% ceiling.",
    eligibility="Frozen T mask, no positive cutoff. S3 removes ADV Q1 on both sides. Same verified halts and custody checks. No retrospective exclusion. Unresolved delisting/merger: frozen quantity and last mark, no recovery.",
    placebo="T board x ADV quintile x PIT sector, no replacement, preserve same-name match when still eligible. Missing sector never exact. Carry other cohorts. Matched weight by main NAV. No rematch on rejection.",
    inference="Every arm 200 seeds. S1 mean pairs the same seeds across phases. One-sided (1+ge)/201. Holm across six arms plus S1 mean per scope, retaining invalid tests at p=1. No confirmatory p unless >=95% exact, mean absolute daily opening gap <=5pp, zero main and randomized holding errors, zero ledger discrepancy. S1 mean requires all phases valid.",
    controls="Original signed contribution decomposition on daily opening exposure. Track no-match, lots, rejection, cash, carry and drift, separating transition day. No model or horizon changes.")

def spec():
    cert=read(OLD/"qualification/full.json")
    if not (cert["snapshot_sha256"]==fingerprint(cert["inputs"])==PIN and
            cert["status"]=="research_tier1" and not cert["research_blockers"]
            and digest(OLD/"scores.npy")==SCORE==read(OLD/"summary.json")["fitted_scores"]):
        raise ValueError("快照或分数不符")
    return dict(snapshot=PIN,scores=SCORE,common=read(OLD/"registration.json")["common"],
                manifest=digest(OLD/"panel/manifest.json"),rules=RULES)

def folder(name):
    path=OUTPUT/name
    if path.parent!=OUTPUT or path.resolve()!=path or read(path/"registration.json")!=spec():
        raise ValueError("预注册变化")
    return path

if __name__=="__main__":
    path=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path.mkdir(parents=True)
    save(path/"registration.json",spec())
    print(path.name,digest(path/"registration.json"))
