"""Deterministic standard-library tests, also collected by pytest."""
import tempfile
import time
import unittest
from pathlib import Path

import pandas as pd

from src.v2.data_hub.audit import audit
from src.v2.data_hub.fetcher import BaoStock, INDICES, sync
from src.v2.data_hub.migration import migrate
from src.v2.data_hub.parquet_store import CUTOFF, SCHEMA, Store
from src.v2.data_hub.symbol_registry import Registry
from src.v2.data_hub.universe import can_trade, get_tradable_universe

A, B = "000001.SZ", "600519.SH"
NEXT = "2026-08-17"


def stalled(pipe):
    time.sleep(60)


def bars(symbol=A, days=(CUTOFF, NEXT)):
    return pd.DataFrame(dict(date=list(days), symbol=symbol, close=10., amount=6e7,
                             is_st=False, is_suspended=False))


def basic(symbol, out=""):
    return dict(code=symbol[-2:].lower() + "." + symbol[:6], code_name="Test",
                type="1", ipoDate="2001-01-01", outDate=out, status="0" if out else "1")


class Fake:
    def __init__(self):
        self.requests = []
        self.meta = [basic(A), basic(B)]
        self.fail = {}
        self.days = [CUTOFF, NEXT]
        self.price = "10"

    def __call__(self, kind, symbol, start, end):
        days = [d for d in self.days if start <= d <= end]
        if kind == "basic":
            return self.meta
        if kind == "calendar":
            return [dict(calendar_date=d, is_trading_day="1") for d in days]
        self.requests.append(symbol)
        if symbol in self.fail:
            if self.fail[symbol]:
                raise self.fail[symbol]
            return []
        return [dict(date=d, code=basic(symbol)["code"], close=self.price, amount="60000000",
                     tradestatus="0" if symbol == B and d == NEXT else "1", isST="0")
                for d in days]


class DataHubTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "v2"
        self.store = Store(self.root)
        self.remote = Fake()

    def sync(self, end=NEXT, **kw):
        return sync(end, CUTOFF, root=self.root, provider=self.remote, **kw)

    def test_write_once_and_version(self):
        self.assertEqual(self.store.write(bars()), 2)
        paths = list(self.store.path.rglob("*.parquet"))
        self.assertEqual(len(paths), 2)
        original = [p.read_bytes() for p in paths]
        self.assertEqual(self.store.write(bars()), 0)
        self.assertEqual(original, [p.read_bytes() for p in paths])
        self.assertEqual(self.store.read().columns.tolist(), SCHEMA.names)
        self.assertEqual(self.store.read().date.tolist(), [CUTOFF])
        self.assertEqual(len(self.store.read(NEXT)), 2)
        changed = bars().assign(close=11)
        with self.assertRaises(ValueError):
            self.store.write(changed)
        self.store.write(changed, revision="qfq_2")
        saved = self.root / "versions/qfq_2/bars_daily/dev/year=2026.parquet"
        self.assertEqual(pd.read_parquet(saved).close.iloc[0], 10)
        self.assertTrue(saved.with_suffix(".json").exists())
        self.assertEqual(self.store.read().close.iloc[0], 11)
        self.assertEqual(audit(self.root)["bars"]["blind_days"], 1)

    def test_delisted_terminal_even_after_metadata_reversal(self):
        self.store.write(bars(A, [CUTOFF]))
        self.remote.meta = [basic(A, NEXT), basic(B)]
        self.sync()
        self.remote.meta = [basic(A), basic(B)]
        self.sync(retry=True)
        self.assertNotIn(A, self.remote.requests)
        self.assertIn(B, self.remote.requests)
        self.assertEqual(Registry(self.root).rows[A]["status"], "delisted")
        with self.assertRaises(PermissionError):
            self.store.write(bars(), revision="override")
        self.assertIn(A, self.store.read().symbol.tolist())

    def test_suspension_resume_and_index(self):
        self.sync(CUTOFF)
        self.sync()
        reg = Registry(self.root)
        self.assertEqual(reg.rows[B]["status"], "suspended")
        self.assertEqual(reg.rows[B]["last_valid_trade_date"], CUTOFF)
        day = self.store.read(NEXT, NEXT)
        self.assertFalse(can_trade(day.loc[day.symbol == B].iloc[0]))
        self.assertEqual(set(Store(self.root, True).read().symbol), set(INDICES))
        self.remote.requests.clear()
        self.sync()
        self.assertEqual(self.remote.requests, [])
        self.remote.days.append("2026-08-18")
        self.sync("2026-08-18")
        self.assertEqual(Registry(self.root).rows[B]["status"], "active")

    def test_failure_queue_and_circuit(self):
        self.remote.fail[A] = TimeoutError("slow")
        for _ in range(4):
            self.sync()
        self.assertEqual(self.remote.requests.count(A), 3)
        self.assertIn(B, self.store.read().symbol.tolist())
        self.assertEqual(Registry(self.root).failures[A]["reason"], "slow")
        self.remote.fail.clear()
        self.sync(retry=True)
        self.assertFalse(Registry(self.root).failures)

    def test_empty_and_repricing(self):
        self.remote.fail[A] = None
        self.sync(CUTOFF)
        self.assertTrue(Registry(self.root).skipped(A))
        self.remote.price = "12"
        self.sync()
        self.assertEqual(self.store.read().close.iloc[0], 10)
        self.assertTrue(Registry(self.root).skipped(B))
        self.sync(revision="new_basis", retry=True)
        self.assertEqual(self.store.read().close.iloc[0], 12)

    def test_hard_timeout(self):
        client = BaoStock(timeout=0.2, worker=stalled)
        self.addCleanup(client.close)
        with self.assertRaises(TimeoutError):
            client("stock", A, CUTOFF, NEXT)
        self.assertIsNone(client.process)

    def test_recover_gap_and_registry_after_interruption(self):
        self.store.write(bars(A, [NEXT]))
        self.sync()
        self.assertEqual(self.store.read().symbol.tolist(), [A, B])
        self.assertEqual(Registry(self.root).rows[A]["last_valid_trade_date"], NEXT)
        self.assertEqual(self.remote.requests.count(A), 1)

    def test_partial_response_retains_progress_and_retries_gap(self):
        def partial(kind, symbol, start, end):
            rows = self.remote(kind, symbol, start, end)
            return rows[:1] if symbol == A else rows

        sync(NEXT, CUTOFF, root=self.root, provider=partial)
        self.assertIn(A, self.store.read().symbol.tolist())
        self.assertIn(A, Registry(self.root).failures)
        self.assertEqual(self.sync()["bars_daily"], 1)
        self.assertFalse(Registry(self.root).failures)

    def test_invalid_metadata_isolated_and_no_provider_call(self):
        self.remote.meta[0]["ipoDate"] = "bad-date"
        self.sync()
        self.assertNotIn(A, self.remote.requests)
        self.assertTrue(Registry(self.root).skipped(A))
        self.assertIn(B, self.remote.requests)

    def test_dev_reader_does_not_open_blind_files(self):
        self.store.write(bars())
        (self.store.path / "blind/year=2026.parquet").write_bytes(b"invalid")
        self.assertEqual(self.store.read().date.tolist(), [CUTOFF])

    def test_st_liquidity_and_listing_age(self):
        dates = pd.bdate_range(end=CUTOFF, periods=20).strftime("%Y-%m-%d")
        reg = Registry(self.root)
        reg.basic([basic(A), basic(B)])
        reg.rows[B]["list_date"] = "2026-07-10"
        reg.save()
        self.store.write(pd.concat([bars(A, dates).assign(is_st=True),
                                    bars(B, dates).assign(amount=4e7)], ignore_index=True))
        self.assertEqual(get_tradable_universe(CUTOFF, root=self.root), [])
        self.assertEqual(get_tradable_universe(CUTOFF, exclude_st=False, root=self.root), [A])
        self.assertEqual(get_tradable_universe(CUTOFF, min_avg_amount_20d=3e7, root=self.root), [])
        self.assertEqual(get_tradable_universe(CUTOFF, 30, 3e7, root=self.root), [B])

    def test_point_in_time(self):
        dates = pd.bdate_range(end=CUTOFF, periods=20).strftime("%Y-%m-%d")
        reg = Registry(self.root)
        reg.basic([basic(A), basic(B)])
        reg.save()
        a, b = bars(A, dates), bars(B, dates)
        b.loc[19, "is_suspended"] = True
        self.store.write(pd.concat([a, b], ignore_index=True))
        self.assertEqual(get_tradable_universe(CUTOFF, root=self.root), [A])
        self.store.write(bars(A, [NEXT]).assign(amount=0., is_st=True))
        reg.basic([basic(A, NEXT)])
        reg.save()
        self.assertEqual(get_tradable_universe(CUTOFF, root=self.root), [A])
        self.assertEqual(get_tradable_universe(NEXT, root=self.root), [])
        self.assertEqual(get_tradable_universe(CUTOFF, root=self.root, live=True), [])
        self.assertEqual(get_tradable_universe("2026-08-13", root=self.root), [])

    def test_migration(self):
        data = self.root.parent
        for parent in ["cache", "scans/cache"]:
            folder = data / parent / "baostock/1d/qfq"
            folder.mkdir(parents=True)
            path = folder / "000001_SZ.csv"
            path.write_text("symbol,trade_time,adjust_type,open,high,low,close,pre_close,"
                            "volume,amount,turnover_rate,pct_chg,trade_status,is_st,pe_ttm,pb\n"
                            "000001.SZ,2026-08-14T00:00:00,qfq,1,1,1,1,1,,,,,0,False,9,2\n",
                            encoding="utf-8-sig")
        before = path.read_bytes()
        self.assertEqual(migrate(data, self.root)["written"], 1)
        self.assertEqual(migrate(data, self.root)["written"], 0)
        self.assertEqual(path.read_bytes(), before)
        row = self.store.read().iloc[0]
        self.assertTrue(row.is_suspended)
        self.assertEqual(row.pb_mrq, 2)
        self.assertTrue(pd.isna(row.amount))
