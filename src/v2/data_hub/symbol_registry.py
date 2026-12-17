"""Latest operational metadata. Only dated facts are suitable for historical selection."""
import json
import re
from pathlib import Path

import pandas as pd

from .parquet_store import ROOT, atomic, iso, now, save_json

LIMIT = 3


def a_share(symbol):
    return bool(re.fullmatch(r"(?:(?:60|68)\d{4}\.SH|(?:00|30)\d{4}\.SZ|[489]\d{5}\.BJ)", symbol))


class Registry:
    def __init__(self, root=ROOT):
        meta = Path(root) / "meta"
        self.path = meta / "symbol_registry.parquet"
        self.queue = meta / "fetch_failures.json"
        self.rows = {}
        if self.path.exists():
            for row in pd.read_parquet(self.path).to_dict("records"):
                self.rows[row["symbol"]] = row
        self.failures = json.loads(self.queue.read_text(encoding="utf-8")) if self.queue.exists() else {}

    def ensure(self, symbol):
        if not a_share(symbol):
            raise ValueError(symbol)
        if symbol not in self.rows:
            self.rows[symbol] = dict(symbol=symbol, name="", exchange=symbol[-2:],
                                     industry="Unknown", list_date=None, delist_date=None,
                                     status="active", last_valid_trade_date=None,
                                     consecutive_fail_count=0, updated_at=now(),
                                     last_observed_date=None)
        return self.rows[symbol]

    def basic(self, records):
        for item in records:
            ex, _, code = item["code"].partition(".")
            symbol = f"{code}.{ex.upper()}"
            if not a_share(symbol) or item["type"] != "1":
                continue
            row = self.ensure(symbol)
            if row["status"] == "delisted":
                continue
            row.update(name=item["code_name"], updated_at=now())
            if item["status"] == "0" or item.get("outDate"):
                row["status"] = "delisted"
            try:
                if item.get("outDate"):
                    row["delist_date"] = iso(item["outDate"])
                if item.get("ipoDate"):
                    row["list_date"] = iso(item["ipoDate"])
                if item["status"] not in ("0", "1"):
                    raise ValueError("unknown listing status")
            except ValueError as exc:
                self.fail(symbol, f"metadata: {exc}", immediate=True)

    def observe(self, bars):
        if bars.empty:
            return
        valid = bars.loc[bars.is_suspended.eq(False) & bars.close.gt(0)]
        dates = valid.groupby("symbol").date.max().to_dict()
        for bar in bars.sort_values("date").drop_duplicates("symbol", keep="last").itertuples():
            row = self.ensure(bar.symbol)
            if row["status"] == "delisted":
                continue
            last = max(row["last_valid_trade_date"] or "", dates.get(bar.symbol, ""))
            row["last_valid_trade_date"] = last or None
            if bar.date >= (row["last_observed_date"] or ""):
                row["last_observed_date"] = bar.date
                if pd.isna(bar.is_suspended) or bar.is_suspended:
                    row["status"] = "suspended"
                else:
                    row["status"] = "st" if pd.notna(bar.is_st) and bar.is_st else "active"
                row["updated_at"] = now()

    def skipped(self, symbol):
        row = self.rows.get(symbol, {})
        return (row.get("status") == "delisted" or
                row.get("consecutive_fail_count", 0) >= LIMIT or
                self.failures.get(symbol, {}).get("isolated", False))

    def fail(self, symbol, reason, immediate=False):
        prev = self.failures.get(symbol, {})
        count = prev.get("count", 0) + 1
        if symbol in self.rows:
            self.rows[symbol].update(consecutive_fail_count=count, updated_at=now())
        self.failures[symbol] = dict(reason=str(reason), count=count, updated_at=now(),
                                     isolated=immediate or count >= LIMIT)
        save_json(self.queue, self.failures)

    def success(self, symbol):
        self.failures.pop(symbol, None)
        if symbol in self.rows:
            self.rows[symbol]["consecutive_fail_count"] = 0

    def save(self):
        if self.rows:
            df = pd.DataFrame(self.rows.values())
            for col in ("list_date", "delist_date", "last_valid_trade_date", "last_observed_date"):
                df[col] = df[col].astype("string")
            atomic(self.path, lambda p: df.to_parquet(p, index=False, compression="zstd"))
        save_json(self.queue, self.failures)
