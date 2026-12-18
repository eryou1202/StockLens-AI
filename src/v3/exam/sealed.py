"""Write-once research commitments. No historical replay may populate F."""
import hashlib
import json
from datetime import date
from .grading import reasons
from .data import BASE


def pack(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False).encode("utf8")


def sha(obj):
    return hashlib.sha256(pack(obj)).hexdigest()


class SealedExam:
    """Forward-only, two-phase daily commitment. Files are tamper-evident, not encrypted."""
    def __init__(self,folder):
        if folder.resolve()!=folder or not folder.is_relative_to(BASE/"runs"):
            raise ValueError("archive must be an isolated run directory")
        self.folder=folder

    def _save(self,name,obj):
        path=self.folder/name
        if path.resolve()!=path.absolute():
            raise ValueError("redirected archive")
        with path.open("xb") as f:
            f.write(pack(obj))

    def _read(self,name):
        return json.loads((self.folder/name).read_bytes())

    def freeze(self,latest,signature,calendar):
        if len(calendar)!=252 or sorted(set(calendar))!=calendar or calendar[0]<=latest:
            raise ValueError("require 252 consecutive future exchange dates")
        if not all(signature.get(k) for k in ("code","data","policy","champion","costs")):
            raise ValueError("incomplete signature")
        for d in calendar:
            date.fromisoformat(d)
        self.folder.mkdir(parents=True,exist_ok=False)
        self._save("seal.json",dict(latest=latest,signature=signature,calendar=calendar))

    def verify(self):
        meta=self._read("seal.json")
        prev=sha(meta)
        n=0
        for i,d in enumerate(meta["calendar"],1):
            if not (self.folder/f"{i:03}.close").exists():
                break
            pred=self._read(f"{i:03}.plan")
            settled=self._read(f"{i:03}.close")
            if pred.get("previous")!=prev or pred.get("date")!=d or settled.get("plan")!=sha(pred):
                raise ValueError("broken commitment")
            n=i
            prev=sha(settled)
            if i in (20,60) and self._read(f"snapshot_{i}.json")["digest"]!=prev:
                raise ValueError("checkpoint mismatch")
        if len(list(self.folder.glob("*.close")))!=n:
            raise ValueError("missing intermediate daily settlement")
        return meta,n,prev

    def predict(self,day,as_of,model_hash,data_hash,orders):
        meta,n,prev=self.verify()
        expected=meta["calendar"][n-1] if n else meta["latest"]
        if n>=252 or meta["calendar"][n]!=day or as_of!=expected or not model_hash or not data_hash:
            raise ValueError("unexpected session")
        self._save(f"{n+1:03}.plan",dict(previous=prev,date=day,as_of=as_of,
                  model=model_hash,data=data_hash,orders=orders))

    def settle(self,day,fills,daily,stress):
        meta,n,prev=self.verify()
        if n>=252 or meta["calendar"][n]!=day:
            raise ValueError("unexpected close")
        pred=self._read(f"{n+1:03}.plan")
        if pred["previous"]!=prev or pred["date"]!=day or daily["date"]!=day or daily["delta"]!=0:
            raise ValueError("unmatched close")
        record=dict(plan=sha(pred),fills=fills,daily=daily,double_slip=stress)
        self._save(f"{n+1:03}.close",record)
        if n+1 in (20,60):
            self._save(f"snapshot_{n+1}.json",dict(count=n+1,date=day,digest=sha(record)))

    def reveal(self,grader):
        meta,n,prev=self.verify()
        if n!=252 or (self.folder/"final.json").exists():
            raise ValueError("F is sealed")
        rows=[self._read(f"{i:03}.close") for i in range(1,253)]
        metrics,stress=grader(rows)
        result=dict(metrics=metrics,stress=stress,failures=reasons(metrics,"F",stress),digest=prev)
        self._save("final.json",result)
        return result
