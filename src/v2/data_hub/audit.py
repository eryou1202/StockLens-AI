"""Coverage only. Do not compute or expose holdout performance."""
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from .parquet_store import ROOT, CUTOFF, SCHEMA, Store
from .symbol_registry import Registry


def coverage(store):
    days = set()
    symbols = set()
    missing = Counter()
    count = 0
    for path in store.path.glob("*/year=*.parquet"):
        for batch in pq.ParquetFile(path).iter_batches():
            dates = batch.column("date").unique().to_pylist()
            if any((d <= CUTOFF) != (path.parent.name == "dev") or
                   d[:4] != path.stem[5:] for d in dates):
                raise ValueError(f"partition boundary violation: {path}")
            days.update(dates)
            symbols.update(batch.column("symbol").unique().to_pylist())
            count += batch.num_rows
            for name in SCHEMA.names:
                missing[name] += batch.column(name).null_count
    dev = sum(d <= CUTOFF for d in days)
    return dict(rows=count, symbols=len(symbols), first=min(days, default=None),
                last=max(days, default=None), dev_days=dev, blind_days=len(days) - dev,
                missing_pct={k: round(100 * v / count, 5) for k, v in missing.items()})


def audit(root=ROOT):
    reg = Registry(root)
    statuses = Counter(r["status"] for r in reg.rows.values())
    return dict(dev_through=CUTOFF, blind_from="2026-08-15",
                registry={k: statuses[k] for k in ("active", "st", "suspended", "delisted")},
                unknown_listing_dates=sum(not r["list_date"] for r in reg.rows.values()),
                failures=len(reg.failures), isolated=sum(f["isolated"] for f in reg.failures.values()),
                bars=coverage(Store(root)), indices=coverage(Store(root, indices=True)),
                parquet_bytes=sum(p.stat().st_size for p in Path(root).rglob("*.parquet")))
