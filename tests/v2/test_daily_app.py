"""Offline contracts. All account and market writes go to temporary roots."""
from datetime import date
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.v2.ai_briefing.brief import brief, tags, headlines
from src.v2.data_hub import parquet_store
from src.v2.data_hub.fetcher import BaoStock, sync
from src.v2.data_hub.symbol_registry import Registry
from src.v2.market_weather.weather import evaluate, publish
from src.v2.ui_app import portfolio_store as ledger
from scripts.v2_daily_pipeline import card


class OfflineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sym = "000001.SZ"

    def test_retry_and_local_fallback(self):
        self.assertGreaterEqual(BaoStock().basic_timeout, 180)
        calls = []
        def provider(kind, *args):
            calls.append(kind)
            if kind == "basic":
                raise TimeoutError("slow")
            if kind == "calendar":
                return [dict(calendar_date="2026-08-14", is_trading_day="1")]
            return []
        with self.assertRaises(TimeoutError):
            sync("2026-08-14", root=self.root, provider=provider)
        self.assertEqual(calls.count("basic"), 2)
        reg = Registry(self.root)
        reg.ensure(self.sym)
        reg.save()
        with self.assertWarnsRegex(UserWarning, "local registry"):
            sync("2026-08-14", root=self.root, provider=provider)
        self.assertIn("stock", calls)
        calls.clear()
        sync("2026-08-14", root=self.root, provider=provider, skip_basic_refresh=True, retry_only=True)
        self.assertNotIn("basic", calls)
        self.assertIn("stock", calls)

    def test_ledger_t1_partial_and_undo(self):
        lot = ledger.buy(self.sym, "示例", "2026-08-13", 10, 300, 9, 11, self.root)
        for day, qty in [("2026-08-13", 100), ("2026-08-14", 400), ("2026-08-14", 15)]:
            with self.assertRaises(ValueError):
                ledger.sell(lot, day, 11, qty, self.root)
        sale = ledger.sell(lot, "2026-08-14", 11, 100, self.root)
        positions, sales = ledger.journal(self.root)
        self.assertEqual(positions[0]["remaining"], 200)
        self.assertEqual(sales[0]["pnl"], 100)
        s2 = ledger.sell(lot, "2026-08-14", 12, 200, self.root)
        self.assertFalse(ledger.journal(self.root)[0])
        ledger.undo("sales", s2, self.root)
        ledger.undo("sales", sale, self.root)
        ledger.undo("lots", lot, self.root)
        self.assertEqual(ledger.journal(self.root), ([], []))
        self.assertEqual(ledger.capital(9000, self.root), 9000)

    def test_size_and_alerts(self):
        self.assertEqual(ledger.size(100000, 10, 9, 60)["hands"], 15)
        self.assertEqual(ledger.size(100000, 10, 9, 0)["hands"], 0)
        self.assertEqual(ledger.size(100000, 10, 9.9, 60, 58500)["hands"], 1)
        self.assertEqual(ledger.size(100000, 10, 9.9, 60, 0, 16000)["hands"], 4)
        ledger.buy(self.sym, "示例", "2026-08-13", 10, 300, 9, 11, self.root)
        row = ledger.journal(self.root)[0][0]
        for price, expected in ((8, "RED"), (11, "YELLOW"), (10, "GREEN")):
            r = ledger.status(row, {"close":price}, ["2026-08-13"], "2026-08-13")
            self.assertFalse(r["unlocked"])
            self.assertEqual(r["color"], expected)

    @patch.dict(os.environ, {"OPENAI_API_KEY": ""})
    def test_news_fallback(self):
        flags = tags("2026-08-14", .15, .33, .9, 4e7)
        self.assertEqual(len(flags), 4)
        def broken(*args):
            raise TimeoutError
        self.assertFalse(brief(self.sym, "", [], broken)["titles"])
        fetch = lambda *args: ["标题"]
        self.assertEqual(brief(self.sym, "", [], fetch, broken)["titles"], ["标题"])
        with patch.dict(os.environ, {"OPENAI_API_KEY":"mock"}):
            self.assertEqual(brief(self.sym, "", [], fetch, broken)["mode"], "规则排雷")
            result = brief(self.sym, "", [], fetch, lambda _:dict(sentiment="中性", summary="字"*90,
                                                                 catalysts=["A"]*4, risks=[]))
            self.assertEqual(len(result["summary"]), 60)
            self.assertEqual(len(result["catalysts"]), 2)

    def test_weather(self):
        class Market:
            cols = ["000001.SZ", "000002.SZ"]
            bench = pd.Series(np.arange(100, 180), index=pd.bdate_range("2026-01-05", periods=80).strftime("%Y-%m-%d"))
            close = pd.DataFrame(10.1, index=bench.index, columns=cols)
            pre_close = close * 0 + 10
            active = close.gt(0)
        p = Market()
        w = evaluate(p, {"excess_pct":-1})
        self.assertEqual(w["model_health_badge"], "WARNING")
        self.assertEqual(w["signal"], "GREEN")
        publish(self.root, w)
        self.assertTrue((self.root/"weather/latest_weather.json").exists())
        p.bench = p.bench.astype(float)
        p.bench.iloc[-1] = 160
        self.assertEqual(evaluate(p, {})["max_position_pct"], 0)

    def test_headline_sources_independent(self):
        with patch("src.v2.ai_briefing.brief._news", side_effect=TimeoutError), \
                patch("src.v2.ai_briefing.brief._announcements", return_value=["公告"]) as announcements:
            self.assertEqual(headlines(self.sym, "2026-12-15"), ["公告"])
            announcements.assert_called_once_with(self.sym, "2026-12-09", "2026-12-15")

    @patch("src.v2.ui_app.portfolio_store.quotes_service.get", return_value={})
    def test_pages_and_calculator(self, quotes):
        today = date.today().isoformat()
        quote = dict(close=10., name="示例", industry="Unknown", change=.01)
        item = dict(rank=1, score=.42, symbol=self.sym, positive=[], risks=[])
        note = brief(self.sym, today, [], lambda *_: [])
        bundle = dict(date=today, sessions=[today], cards=[card(item, quote, note)], quotes={self.sym:quote},
                      briefings={self.sym:note}, weather=dict(headline="测试", reasons=["测试"], signal="GREEN",
                      max_position_pct=60, model_20d={"through":today, "excess_pct":-1}, model_health_badge="WARNING"))
        real_database = ledger.database
        with patch.object(parquet_store, "ROOT", self.root), patch.object(ledger, "database", lambda *_: real_database(self.root)):
            app = AppTest.from_file("src/v2/ui_app/app.py", default_timeout=25).run()
            self.assertFalse(app.exception)
            parquet_store.save_json(self.root/"app_state/daily_bundle.json", bundle)
            app.run()
            self.assertTrue(app.error)
            app.radio[0].set_value("今日精选").run()
            self.assertFalse(app.exception)
            self.assertTrue(app.button(key=self.sym+"buy").disabled)
            for checkbox in app.checkbox:
                checkbox.check()
            app.run()
            self.assertFalse(app.button(key=self.sym+"buy").disabled)
            app.button(key=self.sym+"buy").click().run()
            self.assertEqual(len(ledger.journal(self.root)[0]), 1)
            for page in ("我的持仓", "战绩复盘", "今日行动指南"):
                app.radio[0].set_value(page).run()
                self.assertFalse(app.exception)

