from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data.local_market_cache_refresh import (
    LocalMarketCacheRefreshService,
    LocalMarketRefreshConfig,
    NORMALIZED_REQUIRED_FIELDS,
    TASK_COLUMNS,
)
from src.data.cache_store import MarketDataCache
from src.data.market_cache_contract import (
    MARKET_CACHE_READER_CONTRACT_VERSION,
    MarketCacheContractError,
    inspect_market_cache_file,
    market_cache_file_sha256,
    normalize_market_cache_frame,
)
from src.ml.executable_evaluation import LocalMarketDataRepository
from src.research.july_research_archive import ARCHIVE_MANIFEST


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_ROOT = (
    PROJECT_ROOT / "data" / "ml" / "cache" / "baostock" / "1d" / "qfq"
)
CURRENT_SAMPLE = CANONICAL_ROOT / "000021_SZ.csv"

def archived_baseline_hashes() -> dict[str, str]:
    manifest = json.loads(
        (PROJECT_ROOT / ARCHIVE_MANIFEST).read_text(encoding="utf-8")
    )
    return {
        "unified_oof_predictions.csv": manifest["baseline"]["oof"]["sha256"],
        "unified_model_evaluation_summary.json": manifest["baseline"]["summary"]["sha256"],
        "unified_model_evaluation_metadata.json": manifest["baseline"]["metadata"]["sha256"],
    }


def alias_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "symbol": ["000001.SZ", "000001.SZ"],
        "trade_time": ["2026-07-23", "2026-07-24"],
        "date": ["2020-01-01", "2020-01-02"],
        "frequency": ["1d", "1d"],
        "adjust_type": ["qfq", "qfq"],
        "open": ["10", "11"],
        "high": ["11", "12"],
        "low": ["9", "10"],
        "close": ["10.5", "11.5"],
        "pre_close": ["9.8", None],
        "preclose": ["1.0", "10.5"],
        "volume": ["100", "200"],
        "amount": ["1000", "2000"],
        "turn": ["1.1", "1.2"],
        "pctChg": ["2.0", "3.0"],
        "trade_status": [None, "1"],
        "tradestatus": [True, "0"],
        "is_st": [None, False],
        "isST": ["0", "1"],
        "provider": ["baostock", "baostock"],
    })


def write_manifest(path: Path, *, file_hash: str | None = None) -> None:
    payload = {
        "schema_version": "market_data_cache_v2",
        "file_sha256": file_hash or market_cache_file_sha256(path),
        "provider": "baostock",
        "frequency": "1d",
        "adjustment": "qfq",
        "symbols": [path.stem.replace("_", ".").upper()],
    }
    path.with_suffix(".csv.manifest.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


class MarketCacheReaderContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.current_record, cls.current_frame = inspect_market_cache_file(
            CURRENT_SAMPLE,
            fallback_symbol="000021.SZ",
            expected_provider="baostock",
            expected_frequency="1d",
            expected_adjustment="qfq",
            required_fields=NORMALIZED_REQUIRED_FIELDS,
            require_manifest=True,
        )

    def test_01_trade_time_and_date_create_one_trade_date(self) -> None:
        result = normalize_market_cache_frame(
            alias_frame(),
            fallback_symbol="000001.SZ",
        )
        self.assertEqual(list(result.columns).count("trade_date"), 1)

    def test_02_trade_time_precedes_date(self) -> None:
        result = normalize_market_cache_frame(
            alias_frame(),
            fallback_symbol="000001.SZ",
        )
        self.assertEqual(result.iloc[0]["trade_date"], pd.Timestamp("2026-07-23"))

    def test_03_date_is_fallback_without_trade_time(self) -> None:
        result = normalize_market_cache_frame(
            pd.DataFrame({"date": ["2026-07-24"]}),
            fallback_symbol="000001.SZ",
        )
        self.assertEqual(result.iloc[0]["trade_date"], pd.Timestamp("2026-07-24"))

    def test_04_existing_trade_date_is_not_overwritten(self) -> None:
        frame = alias_frame()
        frame["trade_date"] = ["2026-01-01", "2026-01-02"]
        result = normalize_market_cache_frame(
            frame,
            fallback_symbol="000001.SZ",
        )
        self.assertEqual(result.iloc[0]["trade_date"], pd.Timestamp("2026-01-01"))

    def test_05_normalization_has_no_duplicate_canonical_columns(self) -> None:
        result = normalize_market_cache_frame(
            alias_frame(),
            fallback_symbol="000001.SZ",
        )
        self.assertFalse(result.columns.duplicated().any())

    def test_06_previous_bug_input_does_not_raise_duplicate_key_error(self) -> None:
        result = LocalMarketDataRepository._normalize(
            alias_frame(),
            "000001.SZ",
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(list(result.columns).count("trade_date"), 1)

    def test_07_pre_close_coalesces_without_overwriting_canonical(self) -> None:
        result = normalize_market_cache_frame(
            alias_frame(),
            fallback_symbol="000001.SZ",
        )
        self.assertEqual(result["pre_close"].tolist(), [9.8, 10.5])

    def test_08_trade_status_coalesces_to_stable_string(self) -> None:
        result = normalize_market_cache_frame(
            alias_frame(),
            fallback_symbol="000001.SZ",
        )
        self.assertEqual(result["trade_status"].tolist(), ["1", "1"])

    def test_09_is_st_uses_explicit_boolean_parser(self) -> None:
        frame = pd.DataFrame({
            "date": ["2026-07-24"] * 6,
            "isST": [False, 0, "0", True, 1, "1"],
        })
        result = normalize_market_cache_frame(
            frame,
            fallback_symbol="000001.SZ",
        )
        self.assertEqual(
            result["is_st"].tolist(),
            [False, False, False, True, True, True],
        )

    def test_10_current_canonical_sample_is_reader_valid(self) -> None:
        self.assertTrue(CURRENT_SAMPLE.exists())
        self.assertTrue(self.current_record["reader_contract_valid"])
        self.assertEqual(
            self.current_record["reader_contract_version"],
            MARKET_CACHE_READER_CONTRACT_VERSION,
        )

    def test_11_current_sample_has_nonempty_normalized_rows(self) -> None:
        self.assertIsNotNone(self.current_frame)
        self.assertGreater(self.current_record["row_count"], 0)

    def test_12_current_sample_date_bounds_are_correct(self) -> None:
        self.assertIsNotNone(self.current_record["start_date"])
        self.assertIsNotNone(self.current_record["end_date"])
        self.assertLessEqual(
            self.current_record["start_date"],
            self.current_record["end_date"],
        )

    def test_13_current_sample_provider_is_baostock(self) -> None:
        self.assertEqual(self.current_record["provider"], "baostock")

    def test_14_current_sample_frequency_is_daily(self) -> None:
        self.assertEqual(self.current_record["frequency"], "1d")

    def test_15_current_sample_adjustment_is_qfq(self) -> None:
        self.assertEqual(self.current_record["adjustment"], "qfq")

    def test_16_current_sample_manifest_is_available(self) -> None:
        self.assertEqual(self.current_record["manifest_status"], "available")

    def test_17_manifest_hash_mismatch_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "000001_SZ.csv"
            alias_frame().to_csv(path, index=False)
            write_manifest(path, file_hash="0" * 64)
            record, _ = inspect_market_cache_file(
                path,
                fallback_symbol="000001.SZ",
                expected_provider="baostock",
                expected_frequency="1d",
                expected_adjustment="qfq",
                require_manifest=True,
            )
            self.assertFalse(record["reader_contract_valid"])
            self.assertEqual(record["manifest_status"], "invalid")
            self.assertIn(
                "manifest_file_sha256_mismatch",
                record["validation_failures"],
            )

    def test_18_refresh_validator_calls_shared_reader(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "cache"
            path = cache / "baostock" / "1d" / "qfq" / "000001_SZ.csv"
            path.parent.mkdir(parents=True)
            frame = alias_frame().copy()
            frame["raw_symbol"] = "sz.000001"
            frame["fetched_at"] = "2026-07-24T16:00:00"
            frame["trade_time"] = frame["trade_time"].astype(str)
            frame.to_csv(path, index=False)
            write_manifest(path)
            service = LocalMarketCacheRefreshService(
                LocalMarketRefreshConfig(cache_dir=cache, mode="validate")
            )
            with patch(
                "src.data.local_market_cache_refresh."
                "inspect_market_cache_file",
                wraps=inspect_market_cache_file,
            ) as reader:
                result = service._validate_updated_canonical(
                    [],
                    {},
                    validate_all=True,
                )
            self.assertEqual(reader.call_count, 1)
            self.assertEqual(result["reader_contract_valid_symbol_count"], 1)

    def test_19_reader_failure_prevents_completed_refresh_status(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "cache"
            path = cache / "baostock" / "1d" / "qfq" / "000001_SZ.csv"
            path.parent.mkdir(parents=True)
            alias_frame().to_csv(path, index=False)
            write_manifest(path, file_hash="bad")
            service = LocalMarketCacheRefreshService(
                LocalMarketRefreshConfig(cache_dir=cache, mode="execute")
            )
            tasks = pd.DataFrame([{
                column: {
                    "symbol": "000001.SZ",
                    "reason": "manual_request",
                }.get(column)
                for column in TASK_COLUMNS
            }])
            summary = service._refresh_summary(
                status="completed",
                tasks=tasks,
                query_results=[{
                    "symbol": "000001.SZ",
                    "status": "completed",
                }],
                repair_summary={},
                provider_stats={},
            )
            self.assertEqual(summary["status"], "completed_partial")
            self.assertEqual(
                summary["reader_contract_invalid_symbol_count"],
                1,
            )

    def test_20_baseline_hashes_are_unchanged(self) -> None:
        baseline = PROJECT_ROOT / "data" / "ml" / "evaluation"
        expected = archived_baseline_hashes()
        actual = {
            name: market_cache_file_sha256(baseline / name)
            for name in expected
        }
        self.assertEqual(actual, expected)

    def test_20a_missing_v2_manifest_hash_can_be_repaired_without_csv_write(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache"
            path = cache / "baostock" / "1d" / "qfq" / "000001_SZ.csv"
            path.parent.mkdir(parents=True)
            alias_frame().to_csv(path, index=False)
            write_manifest(path)
            manifest_path = path.with_suffix(".csv.manifest.json")
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload.pop("file_sha256")
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            csv_hash = market_cache_file_sha256(path)

            result = MarketDataCache(cache).repair_missing_manifest_hashes()

            repaired = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(result["repaired_manifest_count"], 1)
            self.assertEqual(repaired["file_sha256"], csv_hash)
            self.assertEqual(market_cache_file_sha256(path), csv_hash)

    def test_21_same_input_is_deterministic(self) -> None:
        first = normalize_market_cache_frame(
            alias_frame(),
            fallback_symbol="000001.SZ",
        )
        second = normalize_market_cache_frame(
            alias_frame(),
            fallback_symbol="000001.SZ",
        )
        pd.testing.assert_frame_equal(first, second)

    def test_22_duplicate_input_column_names_fail_explicitly(self) -> None:
        frame = pd.DataFrame(
            [["2026-07-24", "2026-07-24"]],
            columns=["trade_time", "trade_time"],
        )
        with self.assertRaisesRegex(
            MarketCacheContractError,
            "duplicate column names: trade_time",
        ):
            normalize_market_cache_frame(
                frame,
                fallback_symbol="000001.SZ",
            )

    def test_23_symbol_and_adjustflag_are_normalized(self) -> None:
        result = normalize_market_cache_frame(
            pd.DataFrame({
                "date": ["2026-07-24"],
                "symbol": ["sz.000001"],
                "adjustflag": ["2"],
            }),
            fallback_symbol="000001.SZ",
        )
        self.assertEqual(result.iloc[0]["symbol"], "000001.SZ")
        self.assertEqual(result.iloc[0]["adjust_type"], "qfq")


if __name__ == "__main__":
    unittest.main()
