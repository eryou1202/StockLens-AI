"""Single-writer daily store. ISO dates sort chronologically, even across years."""
from __future__ import annotations

import json
import os
import re
import shutil
from uuid import uuid4
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3] / "data" / "v2"
CUTOFF = "2026-08-14"
KEY = ["symbol", "date"]
NUMBERS = "open high low close pre_close volume amount pct_chg turn pe_ttm pb_mrq".split()
FLAGS = ["is_st", "is_suspended"]
SCHEMA = pa.schema([("date", pa.string()), ("symbol", pa.string())] +
                   [(k, pa.float64()) for k in NUMBERS] +
                   [(k, pa.bool_()) for k in FLAGS] + [("adj_factor", pa.float64())])


def iso(value):
    return date.fromisoformat(str(value)).isoformat()


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, obj):
    atomic(path, lambda p: p.write_text(json.dumps(obj, ensure_ascii=False, indent=2),
                                       encoding="utf-8"))


def normalize(frame):
    df = frame.reindex(columns=SCHEMA.names).copy()
    for col in KEY:
        df[col] = df[col].astype("str")
    if df[KEY].isna().any().any() or not df.symbol.str.fullmatch(r"\d{6}\.(SH|SZ|BJ)").all():
        raise ValueError("invalid symbol/date")
    for day in df.date.unique():
        if iso(day) != day:
            raise ValueError(day)
    for col in NUMBERS + ["adj_factor"]:
        df[col] = pd.to_numeric(df[col].replace("", None), errors="raise").astype(float)
    for col in FLAGS:
        df[col] = df[col].astype("boolean")
    df = df.drop_duplicates()
    if df.duplicated(KEY).any():
        raise ValueError("conflicting input rows for symbol/date")
    return df


def source_rows(frame):
    """Map legacy and BaoStock flags. Unknown status never implies tradable."""
    df = frame.rename(columns={"turnover_rate": "turn", "pb": "pb_mrq",
                               "preclose": "pre_close", "pctChg": "pct_chg",
                               "peTTM": "pe_ttm", "pbMRQ": "pb_mrq",
                               "tradestatus": "trade_status", "isST": "is_st"})
    if "trade_time" in df:
        df["date"] = df.trade_time.str[:10]
    if "trade_status" in df:
        df["is_suspended"] = df.trade_status.map({"0": True, "1": False})
    if "is_st" in df:
        df["is_st"] = df.is_st.map({"1": True, "0": False, "True": True, "False": False})
    return normalize(df)


class Store:
    def __init__(self, root=ROOT, indices=False):
        self.root = Path(root)
        self.indices = indices
        self.path = self.root / ("indices_daily" if indices else "bars_daily")

    def read(self, as_of=CUTOFF, start="1900-01-01", columns=None):
        """Blind files are never opened by a development read."""
        end, start = iso(as_of), iso(start)
        cols = columns or SCHEMA.names
        parts = []
        for side in ("dev", "blind"):
            if (side == "blind" and end <= CUTOFF) or (side == "dev" and start > CUTOFF):
                continue
            for path in sorted((self.path / side).glob("year=*.parquet")):
                if start[:4] <= path.stem[5:] <= end[:4]:
                    parts.append(pd.read_parquet(path, columns=cols,
                                 filters=[("date", ">=", start), ("date", "<=", end)]))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)

    def write(self, frame, *, revision=None):
        if frame.empty:
            return 0
        if revision is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", revision):
            raise ValueError("revision must be a version identifier")
        df = normalize(frame)
        registry = self.root / "meta/symbol_registry.parquet"
        if not self.indices and registry.exists():
            meta = pd.read_parquet(registry, columns=["symbol", "status"])
            if df.symbol.isin(meta.loc[meta.status == "delisted", "symbol"]).any():
                raise PermissionError("delisted history is sealed")
        count = 0
        for (dev, year), batch in df.groupby([df.date <= CUTOFF, df.date.str[:4]]):
            path = self.path / ("dev" if dev else "blind") / f"year={year}.parquet"
            if path.exists():
                old = pd.read_parquet(path)
                left = old.set_index(KEY)
                right = batch.set_index(KEY)
                keys = right.index.intersection(left.index)
                if len(keys):
                    a, b = left.loc[keys], right.loc[keys]
                    same = (a.eq(b).fillna(False) | (a.isna() & b.isna())).all(axis=1)
                    changed = keys[~same]
                    if len(changed):
                        if not revision:
                            raise ValueError(f"historical conflict {changed[0]} requires --revision")
                        backup = self.root / "versions" / revision / path.relative_to(self.root)
                        backup.parent.mkdir(parents=True, exist_ok=True)
                        if not backup.exists():
                            atomic(backup, lambda p: shutil.copyfile(path, p))
                            save_json(backup.with_suffix(".json"), {"version": revision,
                                      "updated_at": now(), "policy": "explicit historical revision"})
                        else:
                            # Further batches in the same job can touch the same year.
                            # Retain the superseded rows even when a version is reused.
                            delta = backup.parent / "changes" / f"{year}-{uuid4().hex}.parquet"
                            before = left.loc[changed].reset_index()
                            atomic(delta, lambda p: before.to_parquet(p, index=False, compression="zstd"))
                            save_json(delta.with_suffix(".json"), {"version": revision,
                                      "updated_at": now(), "rows": len(changed)})
                        left = left.drop(changed)
                    batch = right.drop(keys[same]).reset_index()
                    if batch.empty:
                        continue
                old = left.reset_index()
                count += len(batch)
                batch = pd.concat([old, batch], ignore_index=True)
            else:
                count += len(batch)
            table = pa.Table.from_pandas(batch.sort_values(["date", "symbol"]),
                                         schema=SCHEMA, preserve_index=False)
            atomic(path, lambda p: pq.write_table(table, p, compression="zstd"))
        return count
