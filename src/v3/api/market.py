"""Optional display-only data. Never discover datasets or substitute today's classification."""
from functools import lru_cache
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

META = Path(__file__).resolve().parents[3] / "data/v2/meta/symbol_registry.parquet"
INDICES = {"000001.SH", "000300.SH", "000905.SH", "000852.SH", "000985.SH"}
SYMBOL = re.compile(r"[0-9]{6}\.(SH|SZ)")


def regular(path):
    return not path.is_symlink() and not path.is_junction()


@lru_cache(maxsize=1)
def display_names():
    try:
        if not all(regular(p) for p in (META.parents[2], META.parents[1], META.parent, META)):
            return {}
        table = pq.ParquetFile(META).read(columns=["symbol", "name"])
        return {s: n.strip() for s, n in zip(*[c.to_pylist() for c in table.columns])
                if isinstance(n, str) and n.strip().lower() not in ("", "unknown", "nan")}
    except (OSError, ValueError, KeyError):
        return {}


def summarize(bars, day):
    if not bars or bars[-1]["date"] != day:
        return {}
    tail = bars[-21:]
    price = tail[-1]["close"]
    result = {"close": price}
    if len(tail) >= 20 and all(b["amount"] is not None for b in tail[-20:]):
        result["amount20"] = sum(b["amount"] for b in tail[-20:]) / 20
    anchor = tail[-1]["event_factor"]
    for n in (5, 20):
        if len(tail) <= n or not all(b["event_factor"] for b in tail[-n-1:]):
            continue
        prices = [b["close"] * b["event_factor"] / anchor for b in tail[-n-1:]]
        if prices[0]:
            result[f"change{n}"] = price / prices[0] - 1
        if n == 20 and price:
            total = 0
            for i, b in enumerate(tail[1:]):
                k = b["event_factor"] / anchor
                total += max(b["high"] * k, prices[i]) - min(b["low"] * k, prices[i])
            result["atr_pct"] = total / 20 / price
    return result


@lru_cache(maxsize=4)
def pilot_quotes(folder, day):
    result = {}
    for file in sorted(folder.glob("*.parquet")):
        if not file.stem.isdigit() or not regular(file):
            continue
        table = pq.ParquetFile(file).read(columns=[
            "symbol", "date", "close", "high", "low", "amount", "event_factor"])
        symbol = table["symbol"][0].as_py()
        if symbol in INDICES or not SYMBOL.fullmatch(symbol):
            continue
        bars = sorted((b for b in table.to_pylist() if b["date"] <= day), key=lambda b: b["date"])
        result[symbol] = summarize(bars, day)
    return result


def snapshot(run, context, signals, allowed):
    if run.q["dataset"] == "pilot":
        quotes = pilot_quotes(allowed(run.pilot() / "canonical"), run.day)
    else:
        # Completed batches only. No collector database or working tree.
        quotes = {sym: {"close": row.get("close")} for sym, row in context["symbols"].items()}
        for s in signals.values():
            for sym in s["utility"]:
                quotes.setdefault(sym, {})
        archive = allowed(run.folder / "market.json")
        if archive.is_file():
            frozen = json.loads(archive.read_text(encoding="utf8"))
            if frozen.get("as_of") == run.day and frozen.get("run_id") == run.folder.name:
                for row in frozen["rows"]:
                    quotes[row["symbol"]] = {k: row.get(k) for k in
                        ("close", "change5", "change20", "atr_pct", "amount20")}
    states = {r: s["state"] for r, s in signals.items()}
    rows = []
    names = display_names()
    for sym, metrics in sorted(quotes.items()):
        if SYMBOL.fullmatch(sym):
            rows.append(dict(symbol=sym, name=names.get(sym), **metrics,
                             scores={r: s["utility"].get(sym) for r, s in signals.items()}))
    return dict(states=states, rows=rows)
