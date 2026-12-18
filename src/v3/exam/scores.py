"""Stream the full risk set to Parquet. Keep the compact v3 API order book unchanged."""
import hashlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


class Scores:
    def __init__(self,panel,routes,path):
        self.a=panel
        self.routes=routes
        self.symbols=pa.array(panel.p.symbols)
        self.path=path
        self.hashes={}
        self.repeated={}
        self.writer=None
        self.checking=False
        self.rows=0

    def __call__(self,route,t,first,second=None,selected=None,missing=None):
        if route not in self.routes:
            return
        mask=self.a.mask[t]
        size=len(mask)
        score=np.where(mask & np.isfinite(first),first,np.nan).astype(float)
        if second is not None:
            defense=np.where(mask & np.isfinite(second),second,np.nan).astype(float)
            def ranks(x):
                order=np.argsort(-x,kind="stable")
                return np.argsort(order)
            defensive=ranks(defense)<ranks(score)
            main=np.where(defensive,defense,score)
        else:
            defense=np.full(size,np.nan)
            main=score
        valid=np.isfinite(main)
        eligible=valid.copy()
        if selected is not None:
            eligible[:]=False
            eligible[selected]=True
        reason=missing or {"D":"no_industry_peers","C":"atr_unavailable"}.get(route,"missing_score")
        if missing is None:
            h=hashlib.sha256()
            for values in (mask,score,defense,eligible):
                h.update(values.tobytes())
            (self.repeated if self.checking else self.hashes)[route,t]=h.hexdigest()
        if self.checking:
            return
        table=pa.table(dict(
            date=pa.repeat(self.a.p.days[t],size),route=pa.repeat(route,size),symbol=self.symbols,
            investable=mask,eligible=eligible,score=pa.array(main,from_pandas=True),
            attack=pa.array(score if route=="A" else np.full(size,np.nan),from_pandas=True),
            defense=pa.array(defense,from_pandas=True),
            missing_reason=pa.array(np.where(mask,reason,"outside_pool"),mask=valid)))
        if self.writer is None:
            self.writer=pq.ParquetWriter(self.path,table.schema,compression="zstd")
        self.writer.write_table(table)
        self.rows+=size

    def finish(self,streams):
        try:
            for r in self.routes:
                for t in range(len(self.a.p.days)):
                    if (r,t) not in self.hashes:
                        sig=streams[r].get(t)
                        reason=sig.state if sig else "insufficient_history_or_pool"
                        self(r,t,np.full(len(self.symbols),np.nan),missing=reason)
        finally:
            self.writer.close()
        self.checking=True
        with self.path.open("rb") as f:
            return dict(rows=self.rows,sha256=hashlib.file_digest(f,"sha256").hexdigest())

    def verify(self,end):
        if {k:v for k,v in self.hashes.items() if k[1]<end}!=self.repeated:
            raise AssertionError("full cross-section changed after truncation")
