"""Offline import of canonical qfq daily columns only. Never consume v1 ML samples."""
import csv
import io
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pc

from .parquet_store import ROOT, Store, source_rows
from .symbol_registry import Registry, a_share

FIELDS = ("symbol trade_time adjust_type open high low close pre_close volume amount "
          "turnover_rate pct_chg trade_status is_st pe_ttm pb").split()


def migrate(data=ROOT.parent, root=ROOT, revision=None):
    data = Path(data)
    reg = Registry(root)
    reference = data / "reference/a_share_symbols.csv"
    if reference.exists():
        with reference.open(encoding="utf-8-sig", newline="") as f:
            for item in csv.DictReader(f):
                symbol = item["symbol"]
                if item["asset_type"] != "stock" or not a_share(symbol) or symbol in reg.rows:
                    continue
                row = reg.ensure(symbol)
                row["name"] = item["stock_name"]
                if item["list_status"] == "suspended":
                    row["status"] = "suspended"

    buf = io.BytesIO()
    header = None
    for cache in ("scans/cache", "cache"):
        for path in sorted((data / cache / "baostock/1d/qfq").glob("*.csv")):
            symbol = path.stem.replace("_", ".")
            if reg.rows.get(symbol, {}).get("status") == "delisted":
                continue
            with path.open("rb") as f:
                first = f.readline().removeprefix(b"\xef\xbb\xbf").strip()
                if header is None:
                    header = first
                    buf.write(header + b"\n")
                if first != header:
                    raise ValueError(f"unexpected CSV header: {path}")
                buf.write(f.read().rstrip(b"\r\n") + b"\n")
    if not header:
        raise FileNotFoundError("no eligible legacy qfq daily CSV files")
    buf.seek(0)
    table = pc.read_csv(buf, convert_options=pc.ConvertOptions(
        include_columns=FIELDS, column_types={k: pa.string() for k in FIELDS}))
    buf.close()
    raw = table.to_pandas()
    if not raw.adjust_type.eq("qfq").all() or not all(map(a_share, raw.symbol.unique())):
        raise ValueError("unexpected asset or adjustment")
    bars = source_rows(raw)
    if bars.is_suspended.isna().any():
        raise ValueError("unknown trade status")
    count = Store(root).write(bars, revision=revision)
    reg.observe(bars)
    reg.save()
    return {"source_rows": len(raw), "unique_rows": len(bars), "written": count,
            "registry": len(reg.rows), "symbols_with_bars": bars.symbol.nunique()}
