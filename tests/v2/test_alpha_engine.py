"""All inputs are synthetic. No working data, provider or model is opened."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.v2.alpha_engine.backtest import Rules, cashflow, executable, replay, ic_report
from src.v2.alpha_engine.features import Panel, features, BENCH
from src.v2.alpha_engine.labels import labels, mature, folds
from src.v2.alpha_engine.models import Ensemble, robust_weight
from src.v2.alpha_engine.pipeline import train, lockbox, infer, frozen, LOCK, REPORT
from src.v2.data_hub.parquet_store import Store, CUTOFF


def fixture(n=32, days=190):
    rng = np.random.default_rng(33)
    dates = pd.bdate_range(end=CUTOFF, periods=160).append(
        pd.bdate_range("2026-08-17", periods=30)).strftime("%Y-%m-%d")[:days]
    symbols = [f"{i:06}.SZ" for i in range(1, n+1)]
    bench = pd.Series(4000 * np.cumprod(1 + rng.normal(0, .007, days)), index=dates)
    frame = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]).to_frame(index=False)
    m = n * days
    c = 10 * (1 + rng.normal(0, .016, (days, n))).cumprod(axis=0)
    prev = np.vstack([np.full(n, 10.), c[:-1]]).ravel()
    frame["close"] = c.ravel()
    frame["pre_close"] = prev
    frame["open"] = prev * (1 + rng.normal(0, .008, m))
    frame["high"] = frame[["open", "close"]].max(axis=1) * 1.005
    frame["low"] = frame[["open", "close"]].min(axis=1) * .995
    frame["volume"] = rng.uniform(1e7, 2e7, m)
    frame["amount"] = frame.volume * frame.close
    frame["turn"] = rng.uniform(1, 5, m)
    frame["pe_ttm"] = rng.uniform(5, 60, m)
    frame["pb_mrq"] = rng.uniform(1, 8, m)
    frame["is_suspended"] = frame["is_st"] = False
    return frame, bench


class AlphaTests(unittest.TestCase):
    def test_future_mutation_and_prefix_invariance(self):
        bars, bench = fixture(10)
        p = Panel(bars, bench)
        before = features(p)
        self.assertTrue(25 <= len(before.columns) <= 35)
        later = bars.date > CUTOFF
        bars.loc[later, ["close", "open", "amount", "high"]] *= 5
        bars.loc[later, "is_st"] = True
        bench.loc[bench.index > CUTOFF] *= 2
        after = features(Panel(bars, bench))
        prefix = features(Panel(bars[~later], bench.loc[:CUTOFF]))
        pd.testing.assert_frame_equal(before.loc[:CUTOFF], after)
        pd.testing.assert_frame_equal(prefix, after)
        self.assertTrue(np.isfinite(after.values).all())

    def test_cross_section_and_optional_columns(self):
        bars, bench = fixture(10, 90)
        bars = bars.drop(columns=["pe_ttm", "pb_mrq", "turn"])
        bars["industry"] = np.where(bars.symbol < "000006.SZ", "A", "B")
        bars.loc[bars.symbol == "000001.SZ", "is_st"] = True
        x = features(Panel(bars, bench))
        self.assertFalse(x.pe.any())
        self.assertTrue(x.industry.abs().sum() > 0)
        self.assertNotIn("000001.SZ", x.index.get_level_values(1))
        self.assertLess(x.groupby(level=0).mean().abs().max().max(), 1e-5)

    def test_label_prices_and_maturity(self):
        bars, bench = fixture(6)
        p = Panel(bars, bench)
        y = labels(p)
        for h in (5, 10):
            expected = p.close.iloc[80+h] / p.open.iloc[81] - 1
            np.testing.assert_allclose(y.loc[p.days[80], f"excess{h}"], expected - expected.median())
        mask = mature(y.index, p.days, 100)
        self.assertEqual(p.i[mask].max(), 89)
        self.assertFalse(mask[p.i == 90].any())
        self.assertTrue(y.target.loc[p.days[-10]:].isna().all())
        for start, end in folds(p.days):
            self.assertLess(p.i[mature(y.index, p.days, start)].max()+10, start)
            self.assertLessEqual(end+10, len(p.days))

    def test_constraints_and_fees(self):
        s = "600001.SH"
        self.assertFalse(executable(s, 10, 10, False, False, False, age=0))
        self.assertTrue(executable(s, 10, 10, False, False, False, age=1))
        self.assertFalse(executable(s, 11, 10, False, False, True))
        self.assertFalse(executable("300001.SZ", 12, 10, False, False, True))
        self.assertFalse(executable(s, 9, 10, False, False, False, age=3))
        for buy in (True, False):
            self.assertFalse(executable(s, 10, 10, True, False, buy, age=3))
        self.assertAlmostEqual(cashflow(10, 100, True, Rules()), -1006.)
        self.assertAlmostEqual(cashflow(10, 100, False, Rules()), 999 - 5 - 999*.0005)
        self.assertAlmostEqual(cashflow(10, 10000, True, Rules()), -100100*1.0003)
        self.assertAlmostEqual(cashflow(10, 10000, False, Rules()), 99900*.9992)

    def test_deferred_exit_and_entry_filters(self):
        bars, bench = fixture(1, 80)
        bars[["open", "pre_close", "close"]] = 10.
        bars.loc[66, "close"] = 9.
        bars.loc[67, "is_suspended"] = True
        p = Panel(bars, bench)
        score = pd.Series(1., index=p.keys[p.i == 64])
        result = replay(p, score, 65, 1, Rules(hold=2))
        self.assertEqual(result["deferred_sales"], 2)
        self.assertEqual(result["trades"][0]["entry"], p.days[65])
        self.assertEqual(result["trades"][0]["exit"], p.days[68])
        self.assertLess(result["net"], 0)
        for field, value in (("open", 10.5), ("close", 12.), ("is_suspended", True)):
            copy = bars.copy()
            copy.loc[64 if field == "close" else 65, field] = value
            result = replay(Panel(copy, bench), score, 65, 1, Rules(hold=2))
            self.assertEqual(result["skipped_buys"], 1)
            self.assertEqual(result["trades"], [])

    def test_stop_and_take_use_next_open(self):
        bars, bench = fixture(1, 80)
        bars[["open", "pre_close", "close"]] = 10.
        for close, reason in ((9.2, "stop"), (11.6, "take")):
            bars.loc[65, "close"] = close
            p = Panel(bars, bench)
            score = pd.Series(1., index=p.keys[p.i == 64])
            trade = replay(p, score, 65, 1)["trades"][0]
            self.assertEqual(trade["exit"], p.days[66])
            self.assertEqual(trade["reason"], reason)
            self.assertEqual(trade["phase"], "open")

    def test_rank_ic_sign_and_weights(self):
        p = Panel(*fixture(8, 90))
        y = labels(p)
        self.assertAlmostEqual(ic_report(-y.rank5, y)["5"]["mean"], -1)
        self.assertEqual(robust_weight([(.1, .2), (.2, .1)]), .5)
        self.assertEqual(robust_weight([(.1, .2)]*3), .4)

    def test_missing_bar_marks_last_valid_close_without_fake_exit(self):
        bars, bench = fixture(1, 80)
        bars[["open", "pre_close", "close"]] = 10.
        bars.loc[65, "close"] = 10.5
        p = Panel(bars.iloc[:66], bench)
        score = pd.Series(1., index=p.keys[p.i == 64])
        result = replay(p, score, 65, 1)
        self.assertEqual(result["open_lots"], 1)
        self.assertFalse(result["trades"])
        self.assertEqual(result["stale_marks"], 14)
        self.assertEqual(result["daily"][0]["nav"], result["daily"][-1]["nav"])

    def test_blind_signal_not_backfilled_after_chase_filter(self):
        bars, bench = fixture(2, 80)
        bars[["open", "pre_close", "close"]] = 10.
        bars.loc[128, "close"] = 12.
        p = Panel(bars, bench)
        scores = pd.Series([.9, .8], index=p.keys[p.i == 64])
        result = replay(p, scores, 65, 1)
        self.assertFalse(result["trades"])
        self.assertEqual(result["net"], 0.)

    def test_pipeline_one_shot_and_no_blind_access_during_train(self):
        bars, bench = fixture()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stocks, index = Store(root), Store(root, indices=True)
            idx = pd.DataFrame(dict(date=bench.index, symbol=BENCH, close=bench.values))
            stocks.write(bars[bars.date <= CUTOFF])
            index.write(idx[idx.date <= CUTOFF])
            poison = stocks.path / "blind/year=2026.parquet"
            poison.parent.mkdir()
            poison.write_bytes(b"must never be read in dev")
            summary = train(root)
            self.assertEqual(len(summary["folds"]), 3)
            for fold in summary["folds"]:
                self.assertLess(fold["mature_through"], fold["validation_start"])
            with self.assertRaises(FileExistsError):
                train(root)
            with self.assertRaises(PermissionError):
                infer(bench.index[-1], root)
            poison.unlink()
            stocks.write(bars[bars.date > CUTOFF])
            index.write(idx[idx.date > CUTOFF])
            lockbox(root)
            report = json.loads((root / REPORT).with_suffix(".json").read_text(encoding="utf8"))
            self.assertEqual(report["sessions"], 30)
            self.assertEqual(report["ic"]["5"]["n"], 25)
            self.assertEqual(report["ic"]["10"]["n"], 20)
            self.assertTrue((root / REPORT).with_suffix(".md").exists())
            self.assertEqual(set(report["portfolios"]), {"5", "10", "20"})
            self.assertEqual(len(report["portfolios"]["10"]["daily"]), 30)
            with self.assertRaises(FileExistsError):
                lockbox(root)
            signal = infer(bench.index[-1], root)
            self.assertTrue(signal["candidates"])
            self.assertTrue(signal["candidates"][0]["positive"])
            model, _ = frozen(root)
            self.assertIsInstance(model, Ensemble)
            (root / LOCK / "model.joblib").write_bytes(b"altered")
            with self.assertRaises(RuntimeError):
                frozen(root)

