"""New derived snapshot with immutable shared raw input and separate state manifest."""
from datetime import datetime
from types import SimpleNamespace
import shutil
import sqlite3
from ..b_cost_ablation.snapshot import BASE,CERT,PIN,read,save,digest
from ..harvest import safe
from ..report import build

PARENT=BASE/"full"
OUTPUT=BASE/"b_rank_clean_snapshot"
OLD=BASE/"b_rank_validation/20261220_000541_494814"
REG="261293a44004144f339a2f21875745b9e71eeeadd0c442ce49ceeb634502dab7"


def guard():
    if digest(OLD/"registration.json")!=REG or read(CERT)["snapshot_sha256"]!=PIN:
        raise ValueError("冻结证据不符")
    for k,h in read(OLD/"summary.json")["code"].items():
        if digest(__import__("pathlib").Path(__file__).parents[1]/"b_rank_validation"/k)!=h:
            raise ValueError(k)
    if any((PARENT/("state.sqlite"+ext)).exists() for ext in ("-wal","-journal")):
        raise ValueError("未封存")


def rebuild():
    guard()
    path=safe(OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    print(path,flush=True)
    work=path/"full"
    work.mkdir(parents=True,exist_ok=False)
    (path/"qualification").mkdir()
    for src,dest in [(BASE/"qualification/reference.json",path/"qualification/reference.json"),
                     (PARENT/"state.sqlite",work/"state.sqlite"),(OLD/"registration.json",path/"registration.json")]:
        shutil.copyfile(src,dest)
        if digest(src)!=digest(dest):
            raise IOError(src)
    save(path/"parent.json",dict(snapshot=PIN,cert=digest(CERT),state=digest(PARENT/"state.sqlite"),
        audit=digest(PARENT/"harvest_audit.json"),registration=REG,reference=digest(BASE/"qualification/reference.json")))
    db=sqlite3.connect((work/"state.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True)
    db.row_factory=sqlite3.Row
    def status():
        return dict(db.execute("SELECT status,count(*) FROM tasks GROUP BY status"))
    build(SimpleNamespace(db=db,folder=work,raw_root=PARENT,summary=status),"full")
    db.close()


if __name__=="__main__":
    rebuild()
