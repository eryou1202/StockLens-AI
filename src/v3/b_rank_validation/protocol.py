"""Pre-registration precedes attribution and every trading simulation."""
from datetime import datetime
from pathlib import Path
from ..b_cost_ablation.snapshot import BASE, ROOT, CACHE, PIN, CERT, ARCHIVE, read, save, digest

PRIOR=ROOT/"20261219_234623_403410"
OUTPUT=BASE/"b_rank_validation"
NET="8159367e1ab7b58eec835b0f06d4164188366cca64d1921e22811a5a0ff3a0ce"
RULES={
 "capital":200000,"budget":.85,"K":6,"period":20,
 "arms":{"R1":"all","R2":"four separate 50k sleeves starting 0/5/10/15, each six tickets",
         "R3":"strictly positive net score only; missing slots stay cash","R4":"exclude ADV Q1 before ranking"},
 "rebalance":"T close PIT mask. Stable code tie-break. T+1 open. Rebalance every 20 sessions from each start. Net overlapping names to equal weight. Unfilled buys expire, blocked sells retry. No same-open sale proceeds or redraw. End marked less reserve.",
 "membership":"All current PIT investable names; R3 and R4 restrictions apply identically to both pools. No future validity requirement.",
 "matching":"Board x 20-session ADV quintile x PIT industry (unknown separate, flagged); exact only; no replacement, exclude actual picks, preserve still-eligible substitutes for repeated names. Unmatched slot cash.",
 "seeds":[310000,310199],"validity":"budget matched >=95%, mean absolute exposure gap <=5pp, zero holding errors in strategy and all controls, no unknown-industry match counted as exact",
 "metrics":"net after reserve, compounded restart at every segment, daily pooled sleeve NAV, per-fill floor fee. One-sided >=, add one correction. No omitted seeds. Holm across 4 arms per scope.",
 "ic":"Daily mean Spearman on executable net labels. Frozen top K first, missing outcomes never replaced; secondary zero-on-rejection vs executable median. Count rejects separately. Mean within-cell residual rank correlation via daily FWL. Additional controls: price and lag-free trailing 20d volatility quintile dummies. Groups >=10 for within-cell top decile spreads. ADV Q1..Q5 computed before buy filter.",
 "decay":"5/10/20/40 on common mature executable observations, net open to open, first sellable after due date, same distributions, no horizon search.",
 "scopes":"First T+1 fitted through end and four archived common segments with cash reset, training untouched. No test periods held out."
}


def spec():
    prior=read(PRIOR/"protocol.json")
    if not (prior["snapshot"]==read(CERT)["snapshot_sha256"]==PIN and
            prior["certificate"]==digest(CERT) and prior["signals"]["net.json"]==digest(CACHE/"net.json")==NET):
        raise ValueError("快照或冻结分数指纹不符")
    segments=read(ARCHIVE/"tournament.json")["research"]["segments"]
    return dict(snapshot=PIN,net=NET,cert=digest(CERT),panel=digest(CACHE/"manifest.json"),
                ic=digest(CACHE/"net_ic.json"),audit=digest(PRIOR/"placebo_audit.json"),
                common=[[s["start"],s["end"]] for s in segments],rules=RULES)


def register():
    plan=spec()
    path=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path.mkdir(parents=True,exist_ok=False)
    save(path/"registration.json",plan)
    print(path.name,digest(path/"registration.json"))


def folder(name):
    path=OUTPUT/name
    if path.resolve()!=path or path.parent!=OUTPUT or read(path/"registration.json")!=spec():
        raise ValueError("方案或输入已变更")
    return path


if __name__=="__main__":
    register()
