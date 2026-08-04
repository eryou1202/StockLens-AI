from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.data.local_market_cache_refresh import (
    LocalMarketCacheRefreshService,
    LocalMarketRefreshConfig,
    REQUESTED_FIELDS,
)
from src.market.a_share_tradability import AShareTradabilityRuleService
from src.ml.executable_evaluation import ExecutableEvaluator
from src.ml.shadow_manifest import file_sha256
from src.models.schemas import MarketBar, MarketDataBundle


class MockRefreshProvider:
    def __init__(self, rows_by_symbol: dict[str, list[dict]]) -> None:
        self.rows_by_symbol = rows_by_symbol
        self.session_enter_count = 0
        self.session_exit_count = 0
        self.query_count = 0

    @contextmanager
    def session(self):
        self.session_enter_count += 1
        try:
            yield self
        finally:
            self.session_exit_count += 1

    def get_bars(
        self,
        symbol: str,
        start_time: datetime,
        end_time: datetime,
        frequency: str = "1d",
        adjust_type: str = "qfq",
    ) -> MarketDataBundle:
        self.query_count += 1
        bars: list[MarketBar] = []
        for raw in self.rows_by_symbol.get(symbol, []):
            trade_time = pd.Timestamp(raw["date"]).to_pydatetime()
            if not start_time <= trade_time <= end_time:
                continue
            bars.append(MarketBar(
                symbol=symbol,
                trade_time=trade_time,
                frequency=frequency,
                adjust_type=adjust_type,
                open=float(raw["open"]),
                high=float(raw["high"]),
                low=float(raw["low"]),
                close=float(raw["close"]),
                pre_close=float(raw["preclose"]),
                volume=float(raw["volume"]),
                amount=float(raw["amount"]),
                turnover_rate=float(raw["turn"]),
                pct_chg=float(raw["pctChg"]),
                trade_status=str(raw["tradestatus"]),
                is_st=str(raw["isST"]) == "1",
                provider="baostock",
                raw_symbol=str(raw["code"]),
                raw=raw,
            ))
        return MarketDataBundle(
            symbol=symbol,
            start_time=start_time,
            end_time=end_time,
            frequency=frequency,
            adjust_type=adjust_type,
            provider="baostock",
            bars=bars,
        )

    def session_stats(self) -> dict[str, int]:
        return {
            "login_count": self.session_enter_count,
            "logout_count": self.session_exit_count,
            "history_query_count": self.query_count,
        }


class LocalMarketCacheRefreshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.oof = self.root / "oof.csv"
        self.plan = self.root / "plan.json"
        self.coverage = self.root / "coverage.json"
        self.coverage_index = self.root / "coverage.csv"
        self.conflicts = self.root / "conflicts.csv"
        self.output = self.root / "output"
        self.cache = self.root / "cache"
        self.plan.write_text("{}", encoding="utf-8")
        self.coverage.write_text("{}", encoding="utf-8")
        pd.DataFrame().to_csv(self.coverage_index, index=False)
        pd.DataFrame().to_csv(self.conflicts, index=False)
        self._write_oof(["000001.SZ"])

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _write_oof(self, symbols: list[str]) -> None:
        pd.DataFrame([
            {
                "prediction_date": "2026-07-09",
                "symbol": symbol,
                "prediction_timing": "after_close",
                "model_score": 0.5,
                "rank": index + 1,
            }
            for index, symbol in enumerate(symbols)
        ]).to_csv(self.oof, index=False)

    def _config(self, **updates) -> LocalMarketRefreshConfig:
        values = {
            "plan_path": self.plan,
            "oof_path": self.oof,
            "cache_dir": self.cache,
            "mode": "dry-run",
            "symbols": ("000001.SZ",),
            "start": "2026-07-10",
            "end": "2026-07-13",
            "conflict_details_path": self.conflicts,
            "coverage_index_path": self.coverage_index,
            "coverage_summary_path": self.coverage,
            "output_dir": self.output,
        }
        values.update(updates)
        return LocalMarketRefreshConfig(**values)

    @staticmethod
    def _raw(
        symbol: str,
        trade_date: str,
        close: float = 10.0,
        *,
        remove_field: str | None = None,
    ) -> dict:
        code, exchange = symbol.split(".")
        raw = {
            "date": trade_date,
            "code": f"{exchange.lower()}.{code}",
            "open": str(close),
            "high": str(close + 0.2),
            "low": str(close - 0.2),
            "close": str(close),
            "preclose": str(close - 0.1),
            "volume": "1000",
            "amount": "10000",
            "adjustflag": "2",
            "turn": "1.2",
            "tradestatus": "1",
            "pctChg": "1.0",
            "isST": "0",
        }
        if remove_field is not None:
            raw.pop(remove_field)
        return raw

    def _canonical_path(self, symbol: str = "000001.SZ") -> Path:
        return (
            self.cache
            / "baostock"
            / "1d"
            / "qfq"
            / f"{symbol.replace('.', '_')}.csv"
        )

    def _write_canonical(
        self,
        rows: list[tuple[str, float]],
        symbol: str = "000001.SZ",
    ) -> Path:
        path = self._canonical_path(symbol)
        path.parent.mkdir(parents=True, exist_ok=True)
        records = []
        for trade_date, close in rows:
            raw = self._raw(symbol, trade_date, close)
            records.append({
                "symbol": symbol,
                "trade_time": trade_date,
                "frequency": "1d",
                "adjust_type": "qfq",
                "open": close,
                "high": close + 0.2,
                "low": close - 0.2,
                "close": close,
                "pre_close": close - 0.1,
                "volume": 1000,
                "amount": 10000,
                "turnover_rate": 1.2,
                "pct_chg": 1.0,
                "trade_status": "1",
                "is_st": False,
                "provider": "baostock",
                "raw_symbol": raw["code"],
                "fetched_at": "2026-07-01T00:00:00",
            })
        pd.DataFrame(records).to_csv(path, index=False)
        return path

    def test_01_dry_run_does_not_open_provider_session(self) -> None:
        provider = MockRefreshProvider({})
        result = LocalMarketCacheRefreshService(
            self._config(), provider=provider
        ).run()
        self.assertEqual(result["summary"]["status"], "dry_run")
        self.assertEqual(provider.session_enter_count, 0)
        self.assertEqual(provider.query_count, 0)

    def test_02_execute_reuses_one_session_for_batch(self) -> None:
        symbols = ["000001.SZ", "000002.SZ"]
        self._write_oof(symbols)
        provider = MockRefreshProvider({
            symbol: [self._raw(symbol, "2026-07-10")]
            for symbol in symbols
        })
        service = LocalMarketCacheRefreshService(
            self._config(mode="execute", symbols=tuple(symbols)),
            provider=provider,
        )
        result = service.run()
        self.assertEqual(result["summary"]["status"], "completed")
        self.assertEqual(provider.session_enter_count, 1)
        self.assertEqual(provider.query_count, 2)
        self.assertEqual(provider.session_exit_count, 1)

    def test_03_plan_requests_only_missing_ranges(self) -> None:
        self.coverage.write_text(json.dumps({
            "per_symbol_date_coverage": [{
                "symbol": "000001.SZ",
                "missing_trading_dates": ["2026-07-10", "2026-07-13"],
            }]
        }), encoding="utf-8")
        self.plan.write_text(json.dumps({
            "missing_start_date": "2026-07-10",
        }), encoding="utf-8")
        self._write_oof(["000001.SZ"])
        pd.DataFrame([
            {"prediction_date": value, "symbol": "000001.SZ"}
            for value in ("2026-07-10", "2026-07-13")
        ]).to_csv(self.oof, index=False)
        tasks, _ = LocalMarketCacheRefreshService(
            self._config(start=None, end=None)
        ).build_task_matrix()
        recent = tasks.loc[tasks["reason"].eq("missing_recent_range")]
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent.iloc[0]["requested_start"], "2026-07-10")
        self.assertEqual(recent.iloc[0]["requested_end"], "2026-07-13")

    def test_04_partial_provider_response_preserves_old_rows(self) -> None:
        self._write_canonical([("2026-07-10", 10.0)])
        provider = MockRefreshProvider({
            "000001.SZ": [self._raw("000001.SZ", "2026-07-13", 11.0)]
        })
        LocalMarketCacheRefreshService(
            self._config(mode="execute"), provider=provider
        ).run()
        frame = pd.read_csv(self._canonical_path(), low_memory=False)
        self.assertEqual(len(frame), 2)
        self.assertIn("2026-07-10", "|".join(frame["trade_time"].astype(str)))

    def test_05_new_provider_row_overwrites_same_date(self) -> None:
        self._write_canonical([("2026-07-10", 10.0)])
        provider = MockRefreshProvider({
            "000001.SZ": [self._raw("000001.SZ", "2026-07-10", 12.0)]
        })
        LocalMarketCacheRefreshService(
            self._config(mode="execute"), provider=provider
        ).run()
        frame = pd.read_csv(self._canonical_path(), low_memory=False)
        self.assertEqual(float(frame.iloc[0]["close"]), 12.0)

    def test_06_legacy_directory_is_read_only(self) -> None:
        legacy = self.root / "data" / "cache" / "000001_SZ.csv"
        legacy.parent.mkdir(parents=True)
        legacy.write_text("date,close\n2026-07-10,9\n", encoding="utf-8")
        before = file_sha256(legacy)
        provider = MockRefreshProvider({
            "000001.SZ": [self._raw("000001.SZ", "2026-07-10")]
        })
        LocalMarketCacheRefreshService(
            self._config(mode="execute"), provider=provider
        ).run()
        self.assertEqual(file_sha256(legacy), before)

    def test_07_atomic_failure_restores_old_file(self) -> None:
        path = self._write_canonical([("2026-07-10", 10.0)])
        before = file_sha256(path)

        def fail_replace(source, destination):
            raise OSError("synthetic replace failure")

        service = LocalMarketCacheRefreshService(
            self._config(mode="execute"),
            provider=MockRefreshProvider({}),
            replace_func=fail_replace,
        )
        frame = pd.read_csv(path, low_memory=False)
        manifest = service._manifest_payload(
            "000001.SZ",
            frame,
            fetch_start="2026-07-10",
            fetch_end="2026-07-10",
            source_request_hash="x",
        )
        with self.assertRaises(OSError):
            service._atomic_commit(path, frame, manifest)
        self.assertEqual(file_sha256(path), before)

    def test_08_manifest_hash_matches_canonical_file(self) -> None:
        provider = MockRefreshProvider({
            "000001.SZ": [self._raw("000001.SZ", "2026-07-10")]
        })
        LocalMarketCacheRefreshService(
            self._config(mode="execute"), provider=provider
        ).run()
        path = self._canonical_path()
        manifest = json.loads(
            path.with_suffix(".csv.manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["file_sha256"], file_sha256(path))
        self.assertEqual(manifest["requested_fields"], list(REQUESTED_FIELDS))

    def test_09_material_conflict_requires_provider_refresh(self) -> None:
        self._write_canonical([("2026-07-10", 10.0)])
        pd.DataFrame([{
            "symbol": "000001.SZ",
            "trade_date": "2026-07-10",
            "field": "close",
            "conflict_classification": "material_price_conflict",
        }]).to_csv(self.conflicts, index=False)
        provider = MockRefreshProvider({
            "000001.SZ": [self._raw("000001.SZ", "2026-07-10", 12.0)]
        })
        result = LocalMarketCacheRefreshService(
            self._config(
                mode="execute",
                start=None,
                end=None,
                repair_conflicts=True,
            ),
            provider=provider,
        ).run()
        self.assertGreater(
            result["repair_summary"]["resolved_by_provider_count"], 0
        )
        self.assertTrue(
            result["repairs"]["selected_resolution"]
            .eq("provider_refresh")
            .all()
        )

    def test_10_incomplete_provider_schema_fails_update(self) -> None:
        provider = MockRefreshProvider({
            "000001.SZ": [
                self._raw(
                    "000001.SZ",
                    "2026-07-10",
                    remove_field="adjustflag",
                )
            ]
        })
        result = LocalMarketCacheRefreshService(
            self._config(mode="execute"), provider=provider
        ).run()
        self.assertEqual(result["summary"]["status"], "failed")
        self.assertFalse(self._canonical_path().exists())


class PointInTimeTradabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rules = AShareTradabilityRuleService()

    def _evaluate(self, **updates):
        values = {
            "symbol": "600000.SH",
            "trade_date": "2026-07-07",
            "board_or_market_segment": None,
            "is_st": False,
            "pre_close": 10.0,
            "open": 10.1,
            "high": 10.3,
            "low": 9.9,
            "close": 10.2,
            "trade_status": "1",
            "listing_date": "2000-01-01",
        }
        values.update(updates)
        return self.rules.evaluate(**values)

    def test_11_rule_version_changes_on_2026_07_06(self) -> None:
        before = self._evaluate(trade_date="2026-07-03")
        after = self._evaluate(trade_date="2026-07-06")
        self.assertEqual(before.rule_version, "pre_2026_07_06")
        self.assertEqual(after.rule_version, "from_2026_07_06")

    def test_12_st_status_changes_main_board_ratio(self) -> None:
        normal = self._evaluate(is_st=False)
        st = self._evaluate(is_st=True)
        self.assertEqual(normal.price_limit_ratio, 0.1)
        self.assertEqual(st.price_limit_ratio, 0.05)

    def test_13_board_routing_uses_data_rules(self) -> None:
        cases = {
            "600000.SH": 0.1,
            "688001.SH": 0.2,
            "300001.SZ": 0.2,
            "830001.BJ": 0.3,
        }
        for symbol, ratio in cases.items():
            with self.subTest(symbol=symbol):
                result = self._evaluate(symbol=symbol)
                self.assertEqual(result.price_limit_ratio, ratio)

    def test_14_unknown_board_remains_unknown(self) -> None:
        result = self._evaluate(symbol="123456.XX")
        self.assertEqual(result.tradability_tier, "unknown")
        self.assertIn(
            "board_or_market_segment", result.required_field_missing
        )

    def test_15_missing_listing_state_is_unknown(self) -> None:
        result = self._evaluate(listing_date=None)
        self.assertEqual(result.tradability_tier, "unknown")
        self.assertIn(
            "listing_date_or_safe_historical_listing_bound",
            result.required_field_missing,
        )

    def test_15b_old_historical_bar_is_safe_listing_bound(self) -> None:
        result = self._evaluate(
            listing_date=None,
            known_listed_on_or_before_date="2025-01-01",
        )
        self.assertEqual(result.tradability_tier, "validated_rule")

    def test_16_suspended_stock_is_not_executable(self) -> None:
        result = self._evaluate(trade_status="0")
        self.assertEqual(result.tradability_status, "not_executable")
        self.assertFalse(result.entry_open_executable)

    def test_17_one_price_limit_up_is_not_buyable(self) -> None:
        result = self._evaluate(open=11, high=11, low=11, close=11)
        self.assertEqual(result.tradability_reason, "one_price_limit_up")
        self.assertFalse(result.entry_open_executable)

    def test_18_limit_up_open_then_intraday_open_is_unknown(self) -> None:
        result = self._evaluate(open=11, high=11, low=10.5, close=10.8)
        self.assertEqual(
            result.tradability_reason,
            "limit_up_open_but_opened_intraday",
        )
        self.assertIsNone(result.entry_open_executable)

    def test_19_ordinary_open_is_validated_executable(self) -> None:
        result = self._evaluate()
        self.assertEqual(
            result.tradability_status,
            "validated_rule_executable",
        )
        self.assertTrue(result.entry_open_executable)

    def test_20_one_price_limit_down_blocks_exit(self) -> None:
        result = self._evaluate(open=9, high=9, low=9, close=9)
        self.assertEqual(result.tradability_reason, "one_price_limit_down")
        self.assertFalse(result.exit_close_executable)

    def test_21_price_rounding_is_half_up_to_tick(self) -> None:
        result = self._evaluate(
            pre_close=10.05,
            open=10.2,
            high=10.4,
            low=10.0,
            close=10.3,
        )
        self.assertEqual(result.calculated_limit_up, 11.06)

    def test_22_permissive_cannot_enter_research_direction(self) -> None:
        outcomes = pd.DataFrame([{
            "prediction_date": "2026-07-01",
            "gross_return": 0.1,
            "strict_executable": False,
            "validated_rule_executable": False,
            "permissive_executable": True,
        }])
        decision = ExecutableEvaluator._research_decision_gate(
            {
                "any_historical_replay_allowed": True,
                "strict_tradability_supported": False,
                "validated_rule_supported": False,
            },
            pd.DataFrame(),
            {},
            pd.DataFrame(),
            outcomes,
        )
        self.assertEqual(
            decision["next_model_direction"],
            "wait_for_tradability_resolution",
        )

    def test_23_validated_rule_can_enter_research_gate(self) -> None:
        dates = pd.date_range("2026-05-01", periods=20, freq="B")
        outcomes = pd.DataFrame([
            {
                "prediction_date": value.date().isoformat(),
                "gross_return": 0.01,
                "strict_executable": False,
                "validated_rule_executable": True,
                "permissive_executable": True,
            }
            for value in dates
        ])
        periods = pd.DataFrame([
            {
                "period": name,
                "horizon": 5,
                "validated_rule_top20_net_excess_vs_outside": 0.01,
                "permissive_top20_net_excess_vs_outside": 0.02,
            }
            for name in (
                "full_history",
                "pre_design_history",
                "diagnostic_july",
                "last_40_trading_days",
            )
        ])
        weekly = pd.DataFrame([
            {
                "week_type": "full_week",
                "validated_rule_top20_net_return": 0.01,
                "validated_rule_net_excess_vs_outside": 0.005,
                "validated_rule_top20_execution_count": 20,
                "validated_rule_drawdown": 0.0,
            }
            for _ in range(4)
        ])
        decision = ExecutableEvaluator._research_decision_gate(
            {
                "any_historical_replay_allowed": True,
                "strict_tradability_supported": False,
                "validated_rule_supported": True,
            },
            periods,
            {},
            weekly,
            outcomes,
        )
        self.assertEqual(
            decision["authoritative_research_execution_tier"],
            "validated_rule",
        )
        self.assertEqual(
            decision["next_model_direction"],
            "nonlinear_same_target_candidate",
        )

    def test_24_rule_version_audit_rejects_future_rule_for_history(self) -> None:
        outcomes = pd.DataFrame([
            {
                "symbol": "600000.SH",
                "entry_date": "2026-07-03",
                "prediction_date": "2026-07-02",
                "horizon": 1,
                "entry_rule_version": "pre_2026_07_06",
                "board_or_market_segment": "main_board",
                "security_status": "normal",
                "tradability_reason": "ordinary_trading_open",
            },
            {
                "symbol": "600000.SH",
                "entry_date": "2026-07-06",
                "prediction_date": "2026-07-03",
                "horizon": 1,
                "entry_rule_version": "from_2026_07_06",
                "board_or_market_segment": "main_board",
                "security_status": "normal",
                "tradability_reason": "ordinary_trading_open",
            },
        ])
        _, summary = ExecutableEvaluator._tradability_rule_version_audit(
            outcomes
        )
        self.assertTrue(
            summary["point_in_time_version_transition_verified"]
        )
        self.assertEqual(
            summary["future_rule_used_for_pre_transition_date_count"], 0
        )

    def test_25_dry_run_preserves_baseline_hashes(self) -> None:
        paths = [
            Path("data/ml/evaluation/unified_oof_predictions.csv"),
            Path("data/ml/evaluation/unified_model_evaluation_summary.json"),
            Path("data/ml/evaluation/unified_model_evaluation_metadata.json"),
        ]
        before = {
            str(path): file_sha256(path)
            for path in paths if path.exists()
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            LocalMarketCacheRefreshService(
                LocalMarketRefreshConfig(
                    plan_path=root / "missing-plan.json",
                    oof_path=root / "oof.csv",
                    cache_dir=root / "cache",
                    mode="dry-run",
                    symbols=("000001.SZ",),
                    start="2026-07-10",
                    end="2026-07-10",
                    output_dir=root / "output",
                )
            ).run()
        after = {
            str(path): file_sha256(path)
            for path in paths if path.exists()
        }
        self.assertEqual(after, before)

    def test_26_same_rule_input_is_deterministic(self) -> None:
        first = self._evaluate().as_dict()
        second = self._evaluate().as_dict()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
