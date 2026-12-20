"""Single evidence addendum, no change to protocol, scoring or trading."""
import sys,shutil
from .build import OUTPUT,read,save,digest,REG
from .certify import stage
from .fit import fit
from .experiment import execute
from .evidence import EXTRA_SHA


def rerun(parent,dest):
    if parent.parent!=OUTPUT or dest.parent!=OUTPUT or parent==dest:
        raise ValueError("path")
    if not dest.exists():
        dest.mkdir()
        (dest/"qualification").mkdir()
        for key in ("registration.json","qualification/reference.json"):
            shutil.copyfile(parent/key,dest/key)
        save(dest/"lineage.json",dict(source=parent.name,parent=digest(parent/"summary.json"),
             derived=digest(parent/"verified.json"),registration=REG,extra=EXTRA_SHA,
             decision="只追加两只持仓的三份独立证据，冻结原规则；随机路径不删不换，不再按复算结果追加修正"))
    lineage=read(dest/"lineage.json")
    if lineage["parent"]!=digest(parent/"summary.json") or lineage["derived"]!=digest(parent/"verified.json"):
        raise ValueError("输入变更")
    if not (dest/"panel/manifest.json").exists():
        stage(dest,parent)
    if not (dest/"signal_attribution.json").exists():
        fit(dest)
    execute(dest)


if __name__=="__main__":
    rerun(OUTPUT/sys.argv[1],OUTPUT/sys.argv[2])
