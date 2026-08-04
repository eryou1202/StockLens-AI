from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, contextmanager
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from scripts.update_sell_signal_outcomes import build_parser, execute
from src.data.market_data_provider import MarketDataProvider
from src.models.schemas import MarketBar, MarketDataBundle
from src.portfolio.position_schema import Position
from src.recommendation.recommendation_schema import (
    ActionLevel,
    Recommendation,
    RecommendationAction,
)
from src.tracking.sell_signal_outcome_tracker import (
    SellSignalOutcomeConfig,
    SellSignalOutcomeTracker,
)


FIXED_NOW = datetime(2026, 7, 20, 12, 0)
TRADING_DATES = [
    datetime(2026, 7, 3),
    datetime(2026, 7, 6),
    datetime(2026, 7, 7),
    datetime(2026, 7, 8),
    datetime(2026, 7, 9),
    datetime(2026, 7, 10),
    datetime(2026, 7, 13),
    datetime(2026, 7, 14),
    datetime(2026, 7, 15),
    datetime(2026, 7, 16),
    datetime(2026, 7, 17),
    datetime(2026, 7, 20),
    datetime(2026, 7, 21),
    datetime(2026, 7, 22),
    datetime(2026, 7, 23),
    datetime(2026, 7, 24),
]


def market_bars(symbol: str, missing: set[date] | None = None) -> list[MarketBar]:
    missing = missing or set()
    closes = {
        date(2026, 7, 3): 100.0,
        date(2026, 7, 6): 98.0,
        date(2026, 7, 7): 99.0,
        date(2026, 7, 8): 97.0,
        date(2026, 7, 9): 103.0,
        date(2026, 7, 10): 95.0,
        date(2026, 7, 13): 96.0,
        date(2026, 7, 14): 102.0,
        date(2026, 7, 15): 104.0,
        date(2026, 7, 16): 106.0,
        date(2026, 7, 17): 108.0,
        date(2026, 7, 20): 109.0,
        date(2026, 7, 21): 110.0,
        date(2026, 7, 22): 111.0,
        date(2026, 7, 23): 112.0,
        date(2026, 7, 24): 113.0,
    }
    highs = {
        date(2026, 7, 6): 101.0,
        date(2026, 7, 7): 102.0,
        date(2026, 7, 8): 100.0,
        date(2026, 7, 9): 105.0,
        date(2026, 7, 10): 99.0,
        date(2026, 7, 13): 100.0,
        date(2026, 7, 14): 104.0,
        date(2026, 7, 15): 106.0,
        date(2026, 7, 16): 108.0,
        date(2026, 7, 17): 110.0,
    }
    lows = {
        date(2026, 7, 6): 96.0,
        date(2026, 7, 7): 95.0,
        date(2026, 7, 8): 94.0,
        date(2026, 7, 9): 98.0,
        date(2026, 7, 10): 95.0,
        date(2026, 7, 13): 93.0,
        date(2026, 7, 14): 97.0,
        date(2026, 7, 15): 99.0,
        date(2026, 7, 16): 100.0,
        date(2026, 7, 17): 90.0,
    }
    return [
        MarketBar(
            symbol=symbol,
            trade_time=trade_time,
            close=close,
            high=highs.get(trade_time.date(), close + 1.0),
            low=lows.get(trade_time.date(), close - 1.0),
            provider="counting_mock",
        )
        for trade_time in TRADING_DATES
        if trade_time.date() not in missing
        for close in [closes[trade_time.date()]]
    ]


class CountingProvider(MarketDataProvider):
    provider_name = "counting_mock"

    def __init__(
        self,
        *,
        missing_by_symbol: dict[str, set[date]] | None = None,
        error_symbols: set[str] | None = None,
    ) -> None:
        self.missing_by_symbol = missing_by_symbol or {}
        self.error_symbols = error_symbols or set()
        self.session_depth = 0
        self.login_count = 0
        self.logout_count = 0
        self.calendar_query_count = 0
        self.bar_queries: list[str] = []
        self.close_overrides: dict[tuple[str, date], float] = {}

    @contextmanager
    def session(self):
        if self.session_depth == 0:
            self.login_count += 1
        self.session_depth += 1
        try:
            yield self
        finally:
            self.session_depth -= 1
            if self.session_depth == 0:
                self.logout_count += 1

    def get_trade_calendar(self, start_time: datetime, end_time: datetime) -> list[datetime]:
        self.calendar_query_count += 1
        return [
            item for item in TRADING_DATES
            if start_time.date() <= item.date() <= end_time.date()
        ]

    def get_bars(
        self,
        symbol: str,
        start_time: datetime,
        end_time: datetime,
        frequency: str = "1d",
        adjust_type: str = "qfq",
    ) -> MarketDataBundle:
        self.bar_queries.append(symbol)
        if symbol in self.error_symbols:
            raise RuntimeError("provider failed")
        bars = market_bars(symbol, self.missing_by_symbol.get(symbol))
        for bar in bars:
            override = self.close_overrides.get((symbol, bar.trade_time.date()))
            if override is not None:
                bar.close = override
                bar.high = max(float(bar.high or override), override)
                bar.low = min(float(bar.low or override), override)
        bars = [
            bar for bar in bars
            if start_time.date() <= bar.trade_time.date() <= end_time.date()
        ]
        return MarketDataBundle(
            symbol=symbol,
            start_time=start_time,
            end_time=end_time,
            provider=self.provider_name,
            bars=bars,
        )


def recommendation(
    *,
    symbol: str = "000001.SZ",
    signal_time: datetime = datetime(2026, 7, 3, 15, 30),
    reason_codes: list[str] | None = None,
    metadata: dict | None = None,
    action: RecommendationAction = RecommendationAction.SELL_ALERT,
) -> Recommendation:
    values = {
        "position_id": 7,
        "current_price": 100.0,
        "evaluation_anchor_price": 100.0,
        "price_time": signal_time.isoformat(),
        "is_realtime": False,
        "entry_price": 90.0,
        "unrealized_return": 100.0 / 90.0 - 1.0,
        "risk_score": 81.0,
        "quant_score": 44.0,
        "risk_level": "high",
        "peak_price": 110.0,
        "triggered_rules": reason_codes or ["trend_broken", "quant_reject"],
    }
    if metadata:
        values.update(metadata)
    return Recommendation(
        symbol=symbol,
        stock_name="Synthetic",
        source_type="position",
        as_of_time=signal_time,
        action=action,
        action_level=ActionLevel.HIGH,
        confidence=0.75,
        reason=["synthetic sell reason"],
        final_level="risky",
        final_score=44.0,
        metadata=values,
    )


def realtime_recommendation(
    *,
    symbol: str = "000001.SZ",
    signal_time: datetime = datetime(2026, 7, 3, 15, 30),
    signal_price: float = 97.25,
) -> Recommendation:
    return recommendation(
        symbol=symbol,
        signal_time=signal_time,
        metadata={
            "current_price": signal_price,
            "evaluation_anchor_price": None,
            "price_time": signal_time.isoformat(),
            "is_realtime": True,
        },
    )


def position(symbol: str = "000001.SZ") -> Position:
    return Position(
        id=7,
        symbol=symbol,
        stock_name="Synthetic",
        entry_date=datetime(2026, 6, 1),
        entry_price=90.0,
        metadata={"peak_price": 110.0},
    )


class SellSignalOutcomeTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.temp.name)
        self.database = self.root / "signals.sqlite"
        self.provider = CountingProvider()
        self.tracker = SellSignalOutcomeTracker(
            self.database,
            self.provider,
            clock=lambda: FIXED_NOW,
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _collect(self, item: Recommendation | None = None) -> dict:
        self.tracker.collect_signals([item or recommendation()], [position()])
        records = self.tracker.store.list_sell_signal_outcomes()
        self.assertEqual(len(records), 1)
        return records[0]

    def test_01_existing_signal_id_has_priority(self) -> None:
        item = recommendation(metadata={"sell_signal_id": "existing-sell-id"})
        self.assertEqual(
            self.tracker.stable_signal_id(item, position()), "existing-sell-id"
        )

    def test_02_fallback_signal_id_is_stable(self) -> None:
        first = self.tracker.stable_signal_id(recommendation(), position())
        second = self.tracker.stable_signal_id(recommendation(), position())
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("sell_"))

    def test_03_reason_code_order_does_not_change_signal_id(self) -> None:
        first = recommendation(reason_codes=["quant_reject", "trend_broken"])
        second = recommendation(reason_codes=["trend_broken", "quant_reject"])
        self.assertEqual(
            self.tracker.stable_signal_id(first, position()),
            self.tracker.stable_signal_id(second, position()),
        )

    def test_04_duplicate_collection_is_idempotent(self) -> None:
        first = self.tracker.collect_signals([recommendation()], [position()])
        second = self.tracker.collect_signals([recommendation()], [position()])
        self.assertEqual(first["new_signals_inserted"], 1)
        self.assertEqual(second["new_signals_inserted"], 0)
        self.assertEqual(second["unchanged_count"], 1)
        self.assertEqual(len(self.tracker.store.list_sell_signal_outcomes()), 1)

    def test_05_same_symbol_on_different_dates_can_coexist(self) -> None:
        later = recommendation(signal_time=datetime(2026, 7, 6, 15, 30))
        result = self.tracker.collect_signals(
            [recommendation(), later], [position()]
        )
        self.assertEqual(result["new_signals_inserted"], 2)
        self.assertEqual(len(self.tracker.store.list_sell_signal_outcomes()), 2)

    def test_06_maturity_uses_trading_days_not_calendar_days(self) -> None:
        self._collect()
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 6))
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(row["maturity_date_1d"], "2026-07-06")

    def test_07_all_maturity_dates_are_correct(self) -> None:
        self._collect()
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(row["maturity_date_1d"], "2026-07-06")
        self.assertEqual(row["maturity_date_3d"], "2026-07-08")
        self.assertEqual(row["maturity_date_5d"], "2026-07-10")
        self.assertEqual(row["maturity_date_10d"], "2026-07-17")

    def test_08_unmatured_horizon_remains_pending(self) -> None:
        self._collect()
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 8))
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(row["status_5d"], "pending")
        self.assertEqual(row["completed_5d"], 0)
        self.assertEqual(row["pending_5d"], 1)

    def test_09_one_day_does_not_wait_for_ten_day(self) -> None:
        self._collect()
        summary = self.tracker.update_outcomes(as_of_date=date(2026, 7, 6))
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(row["completed_1d"], 1)
        self.assertEqual(row["completed_10d"], 0)
        self.assertEqual(summary["filled_1d_count"], 1)

    def test_10_future_returns_are_correct(self) -> None:
        self._collect()
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertAlmostEqual(row["future_return_1d"], -0.02)
        self.assertAlmostEqual(row["future_return_3d"], -0.03)
        self.assertAlmostEqual(row["future_return_5d"], -0.05)
        self.assertAlmostEqual(row["future_return_10d"], 0.08)

    def test_11_mfe_and_mae_are_correct(self) -> None:
        self._collect()
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertAlmostEqual(row["max_favorable_excursion_5d"], 0.05)
        self.assertAlmostEqual(row["max_adverse_excursion_5d"], -0.06)
        self.assertAlmostEqual(row["max_favorable_excursion_10d"], 0.10)
        self.assertAlmostEqual(row["max_adverse_excursion_10d"], -0.10)

    def test_12_five_day_classification_is_correct(self) -> None:
        self.assertEqual(self.tracker._five_day_label(-0.04)["outcome_5d"], "effective")
        self.assertEqual(self.tracker._five_day_label(0.00)["outcome_5d"], "neutral")
        self.assertEqual(self.tracker._five_day_label(0.04)["outcome_5d"], "harmful")

    def test_13_thresholds_are_written_to_metadata(self) -> None:
        tracker = SellSignalOutcomeTracker(
            self.database,
            self.provider,
            SellSignalOutcomeConfig(
                effective_threshold_5d=-0.04,
                harmful_threshold_5d=0.05,
            ),
            clock=lambda: FIXED_NOW,
        )
        metadata = tracker.build_summary()["threshold_metadata"]
        self.assertEqual(metadata["effective_threshold_5d"], -0.04)
        self.assertEqual(metadata["harmful_threshold_5d"], 0.05)
        self.assertEqual(metadata["label_scope"], "research_only")

    def test_14_missing_anchor_is_explicit(self) -> None:
        self.provider.missing_by_symbol = {
            "000001.SZ": {date(2026, 7, 3)}
        }
        self._collect(realtime_recommendation())
        summary = self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(row["status_1d"], "missing_anchor")
        self.assertEqual(
            row["anchor_resolution_status"], "missing_signal_date_bar"
        )
        self.assertEqual(summary["missing_anchor_count"], 1)

    def test_15_missing_future_bar_does_not_fabricate_return(self) -> None:
        provider = CountingProvider(
            missing_by_symbol={"000001.SZ": {date(2026, 7, 10)}}
        )
        tracker = SellSignalOutcomeTracker(
            self.database, provider, clock=lambda: FIXED_NOW
        )
        tracker.collect_signals([recommendation()], [position()])
        tracker.update_outcomes(as_of_date=date(2026, 7, 10))
        row = tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(row["status_5d"], "insufficient_future_bars")
        self.assertIsNone(row["future_return_5d"])

    def test_16_completed_result_is_not_overwritten_by_default(self) -> None:
        self._collect()
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        before = self.tracker.store.list_sell_signal_outcomes()[0]["future_return_5d"]
        self.provider.close_overrides[("000001.SZ", date(2026, 7, 10))] = 120.0
        summary = self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        after = self.tracker.store.list_sell_signal_outcomes()[0]["future_return_5d"]
        self.assertEqual(after, before)
        self.assertEqual(summary["processed_count"], 0)

    def test_17_refresh_reports_actual_changed_rows(self) -> None:
        self._collect()
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        self.provider.close_overrides[("000001.SZ", date(2026, 7, 10))] = 120.0
        summary = self.tracker.update_outcomes(
            as_of_date=date(2026, 7, 17), refresh=True
        )
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(summary["rows_changed"], 1)
        self.assertAlmostEqual(row["future_return_5d"], 0.20)

    def test_18_processed_changed_and_unchanged_counts_are_correct(self) -> None:
        self._collect()
        first = self.tracker.update_outcomes(as_of_date=date(2026, 7, 8))
        second = self.tracker.update_outcomes(as_of_date=date(2026, 7, 8))
        self.assertEqual(first["processed_count"], 1)
        self.assertEqual(first["rows_changed"], 1)
        self.assertEqual(second["processed_count"], 1)
        self.assertEqual(second["rows_changed"], 0)
        self.assertEqual(second["unchanged_count"], 1)

    def test_19_multi_reason_split_does_not_duplicate_overall_count(self) -> None:
        self._collect()
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        summary = self.tracker.build_summary()
        reason_rows = summary["aggregations"]["by_sell_reason_code"]
        self.assertEqual(summary["unique_signal_count"], 1)
        self.assertEqual(len(reason_rows), 2)
        self.assertTrue(all(row["unique_signal_count"] == 1 for row in reason_rows))

    def test_20_reason_risk_and_date_summaries_are_correct(self) -> None:
        self._collect()
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        output = self.tracker.export_reports(self.root / "reports")
        summary = output["summary"]
        self.assertEqual(
            summary["aggregations"]["by_risk_level"][0]["risk_level"], "high"
        )
        reason = pd.read_csv(output["files"]["by_reason"], encoding="utf-8-sig")
        risk = pd.read_csv(output["files"]["by_risk"], encoding="utf-8-sig")
        by_date = pd.read_csv(output["files"]["by_date"], encoding="utf-8-sig")
        self.assertEqual(set(reason["sell_reason_code"]), {"trend_broken", "quant_reject"})
        self.assertEqual(risk.loc[0, "risk_level"], "high")
        self.assertEqual(by_date.loc[0, "signal_date"], "2026-07-03")

    def test_21_provider_session_is_opened_once_per_update(self) -> None:
        self._collect()
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        self.assertEqual(self.provider.login_count, 1)
        self.assertEqual(self.provider.logout_count, 1)
        self.assertEqual(self.provider.calendar_query_count, 1)

    def test_22_same_symbol_market_query_is_merged(self) -> None:
        later = recommendation(signal_time=datetime(2026, 7, 6, 15, 30))
        later.metadata["evaluation_anchor_price"] = 98.0
        self.tracker.collect_signals(
            [recommendation(), later], [position()]
        )
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        self.assertEqual(self.provider.bar_queries.count("000001.SZ"), 1)

    def test_23_sqlite_migration_preserves_old_rows(self) -> None:
        legacy_db = self.root / "legacy.sqlite"
        with closing(sqlite3.connect(legacy_db)) as connection, connection:
            connection.execute(
                "CREATE TABLE sell_signal_outcomes "
                "(signal_id TEXT PRIMARY KEY, symbol TEXT, legacy_note TEXT)"
            )
            connection.execute(
                "INSERT INTO sell_signal_outcomes VALUES (?, ?, ?)",
                ("legacy-id", "000099.SZ", "keep-me"),
            )
        SellSignalOutcomeTracker(
            legacy_db, self.provider, clock=lambda: FIXED_NOW
        )
        with closing(sqlite3.connect(legacy_db)) as connection, connection:
            row = connection.execute(
                "SELECT signal_id, symbol, legacy_note FROM sell_signal_outcomes"
            ).fetchone()
        self.assertEqual(row, ("legacy-id", "000099.SZ", "keep-me"))

    def test_24_atomic_failure_preserves_existing_output(self) -> None:
        self._collect()
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        output_dir = self.root / "reports"
        self.tracker.export_reports(output_dir)
        protected = output_dir / "sell_signal_outcomes.csv"
        before = protected.read_bytes()
        with patch(
            "src.ml.shadow_manifest.os.replace",
            side_effect=OSError("replace failed"),
        ):
            with self.assertRaises(OSError):
                self.tracker.export_reports(output_dir)
        self.assertEqual(protected.read_bytes(), before)
        self.assertEqual(list(output_dir.glob("*.tmp")), [])

    def test_25_positions_shadow_feedback_and_rules_are_not_modified(self) -> None:
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(
                """
                INSERT INTO positions (
                    symbol, stock_name, entry_date, entry_price, status,
                    created_at, updated_at, metadata_json
                ) VALUES ('000777.SZ', 'Sentinel', '2026-01-01', 10, 'open',
                          'fixed', 'fixed', '{}')
                """
            )
            connection.execute(
                """
                INSERT INTO signal_feedback (
                    symbol, as_of_time, feedback_status, created_at, updated_at
                ) VALUES ('000777.SZ', '2026-01-01T15:00:00', 'pending',
                          'fixed', 'fixed')
                """
            )
        shadow = self.root / "shadow.csv"
        rules = self.root / "sell_rules.py"
        shadow.write_bytes(b"shadow-sentinel")
        rules.write_bytes(b"rules-sentinel")
        with closing(sqlite3.connect(self.database)) as connection, connection:
            positions_before = connection.execute(
                "SELECT * FROM positions"
            ).fetchall()
            feedback_before = connection.execute(
                "SELECT * FROM signal_feedback"
            ).fetchall()
        self._collect()
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        with closing(sqlite3.connect(self.database)) as connection, connection:
            self.assertEqual(
                connection.execute("SELECT * FROM positions").fetchall(),
                positions_before,
            )
            self.assertEqual(
                connection.execute("SELECT * FROM signal_feedback").fetchall(),
                feedback_before,
            )
        self.assertEqual(shadow.read_bytes(), b"shadow-sentinel")
        self.assertEqual(rules.read_bytes(), b"rules-sentinel")

    def test_26_identical_inputs_produce_deterministic_reports(self) -> None:
        outputs: list[dict[str, bytes]] = []
        for index in range(2):
            root = self.root / f"run-{index}"
            tracker = SellSignalOutcomeTracker(
                root / "signals.sqlite",
                CountingProvider(),
                clock=lambda: FIXED_NOW,
            )
            tracker.collect_signals([recommendation()], [position()])
            tracker.update_outcomes(as_of_date=date(2026, 7, 17))
            report_dir = root / "reports"
            tracker.export_reports(report_dir)
            outputs.append({
                path.name: path.read_bytes()
                for path in sorted(report_dir.iterdir())
            })
        self.assertEqual(outputs[0], outputs[1])

    def test_27_cli_dry_run_uses_temporary_database_and_no_outputs(self) -> None:
        args = build_parser().parse_args([
            "--mode",
            "all",
            "--as-of-date",
            "2026-07-17",
            "--dry-run",
            "--database",
            str(self.database),
            "--output-dir",
            str(self.root / "dry-output"),
        ])
        before = self.database.read_bytes()
        result = execute(
            args,
            provider=CountingProvider(),
            recommendations=[recommendation()],
            positions=[position()],
            settings=SimpleNamespace(
                database_path=str(self.database),
                market_provider="mock",
                cache_dir=str(self.root / "cache"),
                market_adjust_type="qfq",
            ),
        )
        self.assertTrue(result["dry_run"])
        self.assertEqual(self.database.read_bytes(), before)
        self.assertFalse((self.root / "dry-output").exists())

    def test_28_existing_signal_snapshot_conflict_is_rejected(self) -> None:
        self.tracker.collect_signals(
            [recommendation(metadata={"sell_signal_id": "fixed-id"})],
            [position()],
        )
        conflicting = recommendation(metadata={
            "sell_signal_id": "fixed-id",
            "evaluation_anchor_price": 101.0,
            "current_price": 101.0,
        })
        with self.assertRaisesRegex(ValueError, "snapshot conflict"):
            self.tracker.collect_signals([conflicting], [position()])
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(row["evaluation_anchor_price"], 100.0)
        self.assertEqual(row["formal_trade_executed"], 0)

    def test_29_provider_error_is_explicit_and_has_no_return(self) -> None:
        provider = CountingProvider(error_symbols={"000001.SZ"})
        tracker = SellSignalOutcomeTracker(
            self.database, provider, clock=lambda: FIXED_NOW
        )
        tracker.collect_signals([recommendation()], [position()])
        summary = tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        row = tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(row["status_1d"], "provider_error")
        self.assertIsNone(row["future_return_1d"])
        self.assertEqual(summary["provider_error_count"], 1)

    def test_30_realtime_after_close_resolves_anchor_and_outcome(self) -> None:
        self._collect(realtime_recommendation())
        summary = self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(row["resolved_evaluation_anchor_price"], 100.0)
        self.assertEqual(row["resolved_evaluation_anchor_date"], "2026-07-03")
        self.assertEqual(row["anchor_resolution_source"], "market_daily_close")
        self.assertEqual(row["anchor_resolution_status"], "resolved")
        self.assertAlmostEqual(row["future_return_5d"], -0.05)
        self.assertEqual(summary["anchor_resolved_count"], 1)

    def test_31_realtime_signal_price_remains_immutable_snapshot(self) -> None:
        self._collect(realtime_recommendation(signal_price=97.25))
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(row["signal_price"], 97.25)
        self.assertIsNone(row["evaluation_anchor_price"])
        self.assertEqual(row["resolved_evaluation_anchor_price"], 100.0)

    def test_32_anchor_and_future_bars_share_one_symbol_query(self) -> None:
        self._collect(realtime_recommendation())
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        self.assertEqual(self.provider.bar_queries, ["000001.SZ"])

    def test_33_multiple_missing_anchors_for_symbol_share_one_query(self) -> None:
        first = realtime_recommendation()
        second = realtime_recommendation(
            signal_time=datetime(2026, 7, 6, 15, 30),
            signal_price=96.5,
        )
        self.tracker.collect_signals([first, second], [position()])
        summary = self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        rows = self.tracker.store.list_sell_signal_outcomes()
        self.assertEqual(self.provider.bar_queries, ["000001.SZ"])
        self.assertEqual(
            [row["resolved_evaluation_anchor_price"] for row in rows],
            [100.0, 98.0],
        )
        self.assertEqual(summary["anchor_resolved_count"], 2)

    def test_34_missing_signal_date_bar_does_not_fabricate_anchor(self) -> None:
        provider = CountingProvider(
            missing_by_symbol={"000001.SZ": {date(2026, 7, 3)}}
        )
        tracker = SellSignalOutcomeTracker(
            self.database, provider, clock=lambda: FIXED_NOW
        )
        tracker.collect_signals([realtime_recommendation()], [position()])
        summary = tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        row = tracker.store.list_sell_signal_outcomes()[0]
        self.assertIsNone(row["resolved_evaluation_anchor_price"])
        self.assertEqual(
            row["anchor_resolution_status"], "missing_signal_date_bar"
        )
        self.assertEqual(row["status_5d"], "missing_anchor")
        self.assertIsNone(row["future_return_5d"])
        self.assertEqual(summary["missing_anchor_count"], 1)

    def test_35_intraday_signal_does_not_use_future_known_close(self) -> None:
        item = realtime_recommendation(
            signal_time=datetime(2026, 7, 3, 14, 30)
        )
        self._collect(item)
        summary = self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(
            row["anchor_resolution_status"], "unsupported_intraday_anchor"
        )
        self.assertIsNone(row["resolved_evaluation_anchor_price"])
        self.assertIsNone(row["future_return_5d"])
        self.assertEqual(summary["unsupported_intraday_anchor_count"], 1)
        self.assertEqual(summary["missing_anchor_count"], 0)
        self.assertEqual(self.provider.bar_queries, [])

    def test_36_existing_reliable_evaluation_anchor_keeps_priority(self) -> None:
        self._collect(recommendation())
        self.provider.close_overrides[("000001.SZ", date(2026, 7, 3))] = 120.0
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(row["evaluation_anchor_price"], 100.0)
        self.assertEqual(
            row["anchor_resolution_source"], "snapshot_evaluation_anchor"
        )
        self.assertAlmostEqual(row["future_return_5d"], -0.05)

    def test_37_resolved_anchor_is_idempotent_on_repeated_update(self) -> None:
        self._collect(realtime_recommendation())
        first = self.tracker.update_outcomes(as_of_date=date(2026, 7, 8))
        before = self.tracker.store.list_sell_signal_outcomes()[0]
        second = self.tracker.update_outcomes(as_of_date=date(2026, 7, 8))
        after = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(first["anchor_resolved_count"], 1)
        self.assertEqual(second["anchor_resolved_count"], 0)
        self.assertEqual(second["rows_changed"], 0)
        self.assertEqual(
            before["resolved_evaluation_anchor_price"],
            after["resolved_evaluation_anchor_price"],
        )

    def test_38_refresh_does_not_change_signal_price_snapshot(self) -> None:
        self._collect(realtime_recommendation(signal_price=97.25))
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        self.provider.close_overrides[("000001.SZ", date(2026, 7, 10))] = 120.0
        self.tracker.update_outcomes(
            as_of_date=date(2026, 7, 17), refresh=True
        )
        row = self.tracker.store.list_sell_signal_outcomes()[0]
        self.assertEqual(row["signal_price"], 97.25)
        self.assertIsNone(row["evaluation_anchor_price"])
        self.assertEqual(row["resolved_evaluation_anchor_price"], 100.0)
        self.assertAlmostEqual(row["future_return_5d"], 0.20)

    def test_39_anchor_migration_preserves_legacy_outcome_row(self) -> None:
        legacy_db = self.root / "legacy-anchor.sqlite"
        with closing(sqlite3.connect(legacy_db)) as connection, connection:
            connection.execute(
                "CREATE TABLE sell_signal_outcomes "
                "(signal_id TEXT PRIMARY KEY, symbol TEXT, legacy_note TEXT)"
            )
            connection.execute(
                "INSERT INTO sell_signal_outcomes VALUES (?, ?, ?)",
                ("legacy-anchor", "000099.SZ", "unchanged"),
            )
        tracker = SellSignalOutcomeTracker(
            legacy_db, self.provider, clock=lambda: FIXED_NOW
        )
        row = tracker.store.get_sell_signal_outcome("legacy-anchor")
        self.assertEqual(row["legacy_note"], "unchanged")
        self.assertIsNone(row["resolved_evaluation_anchor_price"])
        self.assertIsNone(row["resolved_evaluation_anchor_date"])
        self.assertIsNone(row["anchor_resolution_source"])
        self.assertIsNone(row["anchor_resolution_status"])

    def test_40_anchor_fields_are_exported_to_csv_and_summary(self) -> None:
        self._collect(realtime_recommendation())
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        report = self.tracker.export_reports(self.root / "anchor-reports")
        frame = pd.read_csv(
            report["files"]["outcomes"], encoding="utf-8-sig"
        )
        for column in (
            "resolved_evaluation_anchor_price",
            "resolved_evaluation_anchor_date",
            "anchor_resolution_source",
            "anchor_resolution_status",
        ):
            self.assertIn(column, frame.columns)
        summary = report["summary"]
        self.assertEqual(summary["anchor_resolution_counts"]["resolved"], 1)
        self.assertIn("immutable", summary["anchor_semantics"]["signal_price"])
        self.assertIn(
            "future-known closing prices",
            summary["intraday_signal_policy"],
        )

    def test_41_realtime_anchor_resolution_uses_one_provider_session(self) -> None:
        self._collect(realtime_recommendation())
        self.tracker.update_outcomes(as_of_date=date(2026, 7, 17))
        self.assertEqual(self.provider.login_count, 1)
        self.assertEqual(self.provider.logout_count, 1)
        self.assertEqual(self.provider.calendar_query_count, 1)
        self.assertEqual(self.provider.bar_queries, ["000001.SZ"])


if __name__ == "__main__":
    unittest.main()
