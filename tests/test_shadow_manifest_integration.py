from __future__ import annotations

import json
import copy
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.ml.shadow_manifest import (
    MANIFEST_HISTORY_COLUMNS,
    SHADOW_HISTORY_MANIFEST_COLUMNS,
    annotate_shadow_manifest_status,
    append_manifest_history,
    append_shadow_history,
    atomic_write_csv,
    build_shadow_manifest,
    manifest_history_values,
    union_shadow_history_schema,
    write_shadow_manifest,
)
from src.ml.unified_evaluation_analysis import UnifiedEvaluationAnalyzer


FEATURES = ["alpha", "beta"]
PREDICTION_DATE = "2026-07-06"
MODEL_PARAMETERS = {
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 2000,
    "random_state": 42,
    "solver": "lbfgs",
}


def legacy_shadow() -> pd.DataFrame:
    return pd.DataFrame({
        "as_of_date": ["2026-07-03", "2026-07-06"],
        "symbol": ["000001.SZ", "000002.SZ"],
        "ml_model_name": ["legacy", "legacy"],
        "ml_rank": [1, 2],
        "ml_score": [0.9, 0.8],
    })


def build_manifest(
    root: Path,
    *,
    generated_at: str | None = "2026-07-06T15:30:00+08:00",
    generation_mode: str = "live_shadow",
    purge_version: str = "purge-v1",
    features: list[str] | None = None,
    dataset_hash: str = "shadow-dataset-hash",
    model_parameters: dict[str, object] | None = None,
) -> dict[str, object]:
    dataset = root / "dataset.csv"
    if not dataset.exists():
        dataset.write_text("as_of_date,symbol\n", encoding="utf-8")
    return build_shadow_manifest(
        model_name="shadow_logistic_future_top30_5d",
        model_version="monthly-2026-07",
        target="future_top30_5d",
        model_type="logistic",
        model_parameters=model_parameters or MODEL_PARAMETERS,
        feature_columns=features or FEATURES,
        dataset_path=dataset,
        dataset_hash=dataset_hash,
        training_start_date="2025-01-02",
        training_end_date="2026-06-23",
        label_maturity_cutoff="2026-06-30",
        purge_method="trading-calendar label maturity",
        purge_version=purge_version,
        universe_mode="fixed_liquid500",
        universe_size=60,
        prediction_timing="after_close",
        top_k_definition="cumulative ranks [10, 20, 50]",
        random_seed=42,
        prediction_date=PREDICTION_DATE,
        feature_cutoff_date=PREDICTION_DATE,
        generated_at=generated_at,
        generation_mode=generation_mode,
        commit="shadow-commit",
    )


def shadow_rows(manifest: dict[str, object], count: int = 60) -> pd.DataFrame:
    values = manifest_history_values(str(manifest["manifest_id"]), manifest)
    return pd.DataFrame([
        {
            "as_of_date": PREDICTION_DATE,
            "symbol": f"{index:06d}.SZ",
            "ml_model_id": "shadow-model",
            "ml_model_name": str(manifest["model_name"]),
            "ml_target": str(manifest["target"]),
            "ml_rank": index,
            "ml_score": 1.0 - index / 100.0,
            **values,
        }
        for index in range(1, count + 1)
    ])


def oof_frame() -> pd.DataFrame:
    symbols = [f"{index:06d}.SZ" for index in range(1, 61)]
    return pd.DataFrame({
        "prediction_date": PREDICTION_DATE,
        "symbol": symbols,
        "rank": np.arange(1, 61),
        "model_score": np.linspace(1.0, 0.0, 60),
        "future_return_5d": np.linspace(0.05, -0.02, 60),
        "target": "future_top30_5d",
    })


def oof_metadata() -> dict[str, object]:
    return {
        "target": "future_top30_5d",
        "model_type": "logistic",
        "model_parameters": MODEL_PARAMETERS,
        "feature_columns": FEATURES,
        "feature_count": 2,
        "purge_method": "trading-calendar label maturity",
        "purge_version": "purge-v1",
        "prediction_timing": "after_close",
        "top_k": [10, 20, 50],
        "random_seed": 42,
        "universe_mode": "fixed_liquid500",
        "dataset_hash": "oof-dataset-hash",
        "code_version": "oof-commit",
        "walk_forward_windows": [{
            "status": "trained",
            "prediction_start_date": "2026-07-01",
            "prediction_end_date": "2026-07-31",
            "model_type": "logistic",
            "model_parameters": MODEL_PARAMETERS,
            "feature_columns": FEATURES,
            "feature_count": 2,
            "train_start_date": "2025-01-02",
            "train_end_date": "2026-06-23",
            "label_maturity_cutoff": "2026-06-30",
        }],
    }


class ShadowManifestIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.analyzer = UnifiedEvaluationAnalyzer()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _persist_manifest(
        self, manifest: dict[str, object]
    ) -> tuple[Path, pd.DataFrame]:
        _, manifest_path = write_shadow_manifest(self.root, manifest)
        history_path = self.root / "ml_shadow_manifest_history.csv"
        append_manifest_history(history_path, manifest, manifest_path)
        history = pd.read_csv(history_path, encoding="utf-8-sig", low_memory=False)
        return manifest_path, history

    def _reconcile(
        self,
        shadow: pd.DataFrame,
        history: pd.DataFrame | None,
    ) -> tuple[pd.DataFrame, dict[str, object]]:
        return self.analyzer.reconcile_live_shadow(
            oof_frame(), shadow, oof_metadata(), history, self.root / "manifests"
        )

    def test_01_legacy_shadow_history_can_be_read_safely(self) -> None:
        path = self.root / "ml_shadow_history.csv"
        legacy_shadow().to_csv(path, index=False, encoding="utf-8-sig")
        loaded = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        annotated = annotate_shadow_manifest_status(loaded)
        self.assertEqual(len(annotated), 2)
        self.assertTrue(annotated["manifest_status"].eq("legacy_unknown").all())

    def test_02_schema_union_preserves_old_rows_order_and_values(self) -> None:
        original = legacy_shadow()
        upgraded = union_shadow_history_schema(original)
        self.assertEqual(len(upgraded), len(original))
        self.assertEqual(upgraded["symbol"].tolist(), original["symbol"].tolist())
        self.assertEqual(upgraded["ml_score"].tolist(), original["ml_score"].tolist())
        self.assertEqual(list(upgraded.columns[: len(original.columns)]), list(original.columns))

    def test_03_legacy_rows_receive_legacy_unknown_indexes(self) -> None:
        upgraded = union_shadow_history_schema(legacy_shadow())
        for column in SHADOW_HISTORY_MANIFEST_COLUMNS:
            self.assertTrue(upgraded[column].astype(str).eq("legacy_unknown").all())

    def test_04_new_shadow_rows_keep_complete_manifest_indexes(self) -> None:
        manifest = build_manifest(self.root)
        output = shadow_rows(manifest, count=3)
        path = self.root / "ml_shadow_history.csv"
        append_shadow_history(path, output)
        saved = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
        for column in SHADOW_HISTORY_MANIFEST_COLUMNS:
            self.assertIn(column, saved.columns)
            self.assertFalse(saved[column].astype(str).isin(["", "legacy_unknown"]).any())

    def test_05_manifest_json_and_history_are_consistent(self) -> None:
        manifest = build_manifest(self.root)
        manifest_path, history = self._persist_manifest(manifest)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        row = history.iloc[0]
        for field in MANIFEST_HISTORY_COLUMNS:
            if field == "manifest_path":
                continue
            self.assertEqual(str(row[field]), str(payload[field]))

    def test_06_same_batch_rerun_is_idempotent(self) -> None:
        first = build_manifest(self.root)
        second = build_manifest(self.root)
        self.assertEqual(first["shadow_batch_id"], second["shadow_batch_id"])
        self.assertEqual(first["manifest_id"], second["manifest_id"])
        manifest_path, _ = self._persist_manifest(first)
        history_path = self.root / "ml_shadow_manifest_history.csv"
        signal_path = self.root / "ml_shadow_history.csv"
        output = shadow_rows(first, count=3)
        append_shadow_history(signal_path, output)
        write_shadow_manifest(self.root, second)
        result = append_manifest_history(history_path, second, manifest_path)
        repeated = append_shadow_history(signal_path, shadow_rows(second, count=3))
        self.assertEqual(result["appended_rows"], 0)
        self.assertEqual(repeated["appended_rows"], 0)
        self.assertEqual(len(pd.read_csv(history_path)), 1)
        self.assertEqual(len(pd.read_csv(signal_path)), 3)
        self.assertEqual(len(list((self.root / "manifests").glob("*.json"))), 1)

    def test_07_same_date_different_batches_can_coexist(self) -> None:
        first = build_manifest(self.root)
        second = build_manifest(
            self.root, generated_at="2026-07-06T16:00:00+08:00"
        )
        first_path, _ = self._persist_manifest(first)
        second_id, second_path = write_shadow_manifest(self.root, second)
        self.assertNotEqual(first["manifest_id"], second_id)
        self.assertNotEqual(first["shadow_batch_id"], second["shadow_batch_id"])
        append_manifest_history(
            self.root / "ml_shadow_manifest_history.csv", second, second_path
        )
        signal_path = self.root / "ml_shadow_history.csv"
        append_shadow_history(signal_path, shadow_rows(first, count=2))
        append_shadow_history(signal_path, shadow_rows(second, count=2))
        self.assertTrue(first_path.exists())
        saved = pd.read_csv(signal_path)
        self.assertEqual(saved["shadow_batch_id"].nunique(), 2)
        self.assertEqual(len(saved), 4)

    def test_07b_unpinned_generated_at_creates_independent_batches(self) -> None:
        timestamps = [
            datetime(2026, 7, 6, 7, 30, 0, 1, tzinfo=timezone.utc),
            datetime(2026, 7, 6, 7, 30, 0, 2, tzinfo=timezone.utc),
        ]
        with patch("src.ml.shadow_manifest.datetime") as mocked_datetime:
            mocked_datetime.now.side_effect = timestamps
            first = build_manifest(self.root, generated_at=None)
            second = build_manifest(self.root, generated_at=None)

        self.assertNotEqual(first["generated_at"], second["generated_at"])
        self.assertNotEqual(first["manifest_id"], second["manifest_id"])
        self.assertNotEqual(first["shadow_batch_id"], second["shadow_batch_id"])

    def test_08_manifest_id_content_conflict_is_rejected(self) -> None:
        manifest = build_manifest(self.root)
        _, path = write_shadow_manifest(self.root, manifest)
        before = path.read_bytes()
        conflicting = dict(manifest)
        conflicting["model_version"] = "different"
        with self.assertRaisesRegex(ValueError, "conflict"):
            write_shadow_manifest(self.root, conflicting)
        self.assertEqual(path.read_bytes(), before)

    def test_09_atomic_write_failure_preserves_original_history(self) -> None:
        path = self.root / "ml_shadow_history.csv"
        legacy_shadow().to_csv(path, index=False, encoding="utf-8-sig")
        before = path.read_bytes()
        manifest = build_manifest(self.root)
        with patch("src.ml.shadow_manifest.os.replace", side_effect=OSError("failure")):
            with self.assertRaises(OSError):
                append_shadow_history(path, shadow_rows(manifest, count=2))
        self.assertEqual(path.read_bytes(), before)

    def test_10_reconciliation_resolves_manifest_id(self) -> None:
        manifest = build_manifest(self.root)
        _, history = self._persist_manifest(manifest)
        shadow = shadow_rows(manifest)
        shadow["shadow_batch_id"] = ""
        by_date, _ = self._reconcile(shadow, history)
        self.assertEqual(by_date.loc[0, "manifest_resolution_status"], "resolved_manifest_id")
        self.assertEqual(by_date.loc[0, "manifest_id"], manifest["manifest_id"])

    def test_11_reconciliation_resolves_unique_batch_id(self) -> None:
        manifest = build_manifest(self.root)
        _, history = self._persist_manifest(manifest)
        shadow = shadow_rows(manifest)
        shadow["manifest_id"] = ""
        by_date, _ = self._reconcile(shadow, history)
        self.assertEqual(
            by_date.loc[0, "manifest_resolution_status"], "resolved_shadow_batch_id"
        )
        self.assertEqual(by_date.loc[0, "manifest_id"], manifest["manifest_id"])

    def test_12_multiple_date_candidates_are_ambiguous(self) -> None:
        first = build_manifest(self.root)
        second = build_manifest(
            self.root, generated_at="2026-07-06T16:00:00+08:00"
        )
        self._persist_manifest(first)
        _, second_path = write_shadow_manifest(self.root, second)
        append_manifest_history(
            self.root / "ml_shadow_manifest_history.csv", second, second_path
        )
        history = pd.read_csv(self.root / "ml_shadow_manifest_history.csv")
        legacy = shadow_rows(first)
        legacy["shadow_batch_id"] = ""
        legacy["manifest_id"] = ""
        by_date, summary = self._reconcile(legacy, history)
        self.assertEqual(by_date.loc[0, "manifest_resolution_status"], "ambiguous")
        self.assertEqual(summary["ambiguous_batch_count"], 1)

    def test_13_old_shadow_without_index_is_legacy_unknown(self) -> None:
        legacy = shadow_rows(build_manifest(self.root)).drop(
            columns=list(SHADOW_HISTORY_MANIFEST_COLUMNS)
        )
        by_date, summary = self._reconcile(legacy, None)
        self.assertEqual(by_date.loc[0, "manifest_resolution_status"], "legacy_unknown")
        self.assertEqual(summary["legacy_unknown_batch_count"], 1)
        self.assertFalse(by_date.loc[0, "strictly_comparable"])

    def test_14_matching_critical_config_is_strictly_comparable(self) -> None:
        manifest = build_manifest(self.root)
        _, history = self._persist_manifest(manifest)
        by_date, summary = self._reconcile(shadow_rows(manifest), history)
        self.assertTrue(by_date.loc[0, "strictly_comparable"])
        self.assertEqual(by_date.loc[0, "model_config_match"], "match")
        self.assertTrue(summary["live_vs_oof_comparable"])

    def test_15_purge_or_feature_hash_mismatch_is_not_comparable(self) -> None:
        for kwargs in ({"purge_version": "purge-v2"}, {"features": ["alpha", "gamma"]}):
            with self.subTest(kwargs=kwargs):
                case_name = "case-purge" if "purge_version" in kwargs else "case-features"
                case_root = self.root / case_name
                case_root.mkdir()
                manifest = build_manifest(case_root, **kwargs)
                _, path = write_shadow_manifest(case_root, manifest)
                history_path = case_root / "ml_shadow_manifest_history.csv"
                append_manifest_history(history_path, manifest, path)
                history = pd.read_csv(history_path)
                by_date, _ = self.analyzer.reconcile_live_shadow(
                    oof_frame(),
                    shadow_rows(manifest),
                    oof_metadata(),
                    history,
                    case_root / "manifests",
                )
                self.assertFalse(by_date.loc[0, "strictly_comparable"])
                self.assertEqual(by_date.loc[0, "model_config_match"], "mismatch")

    def test_16_live_and_historical_replay_counts_are_isolated(self) -> None:
        live = build_manifest(self.root)
        replay = build_manifest(
            self.root,
            generated_at="2026-07-10T12:00:00+08:00",
            generation_mode="historical_replay",
        )
        self._persist_manifest(live)
        _, replay_path = write_shadow_manifest(self.root, replay)
        append_manifest_history(
            self.root / "ml_shadow_manifest_history.csv", replay, replay_path
        )
        history = pd.read_csv(self.root / "ml_shadow_manifest_history.csv")
        shadow = pd.concat([shadow_rows(live), shadow_rows(replay)], ignore_index=True)
        by_date, summary = self._reconcile(shadow, history)
        self.assertEqual(len(by_date), 2)
        self.assertEqual(summary["live_shadow_batch_count"], 1)
        self.assertEqual(summary["historical_replay_batch_count"], 1)
        self.assertEqual(set(by_date["generation_mode"]), {"live_shadow", "historical_replay"})

    def test_17_dataset_hash_difference_does_not_break_core_match(self) -> None:
        manifest = build_manifest(self.root, dataset_hash="different-shadow-hash")
        _, history = self._persist_manifest(manifest)
        by_date, _ = self._reconcile(shadow_rows(manifest), history)
        self.assertNotEqual(
            by_date.loc[0, "oof_dataset_hash"], by_date.loc[0, "shadow_dataset_hash"]
        )
        self.assertTrue(by_date.loc[0, "strictly_comparable"])

    def test_18_integration_writes_only_inside_temporary_directory(self) -> None:
        protected = {
            name: self.root / name
            for name in ("formal-shadow.csv", "formal-oof.csv", "formal.db", "ui.py")
        }
        for path in protected.values():
            path.write_bytes(b"protected\n")
        before = {name: path.read_bytes() for name, path in protected.items()}
        output = self.root / "isolated-output"
        output.mkdir()
        manifest = build_manifest(output)
        _, manifest_path = write_shadow_manifest(output, manifest)
        append_manifest_history(output / "manifest-history.csv", manifest, manifest_path)
        append_shadow_history(output / "shadow-history.csv", shadow_rows(manifest, count=2))
        for name, path in protected.items():
            self.assertEqual(path.read_bytes(), before[name])

    def test_19_identical_inputs_are_deterministic(self) -> None:
        manifest = build_manifest(self.root)
        _, history = self._persist_manifest(manifest)
        first_by_date, first_summary = self._reconcile(shadow_rows(manifest), history)
        second_by_date, second_summary = self._reconcile(shadow_rows(manifest), history)
        assert_frame_equal(first_by_date, second_by_date)
        self.assertEqual(first_summary, second_summary)

    def test_20_legacy_history_does_not_block_manifested_replay(self) -> None:
        manifest = build_manifest(self.root, generation_mode="historical_replay")
        output = shadow_rows(manifest, count=2)
        legacy = output.iloc[[0]].drop(columns=list(SHADOW_HISTORY_MANIFEST_COLUMNS))
        path = self.root / "ml_shadow_history.csv"
        legacy.to_csv(path, index=False, encoding="utf-8-sig")
        original = pd.read_csv(
            path, encoding="utf-8-sig", dtype="string", keep_default_na=False
        )

        result = append_shadow_history(path, output)
        saved = pd.read_csv(
            path, encoding="utf-8-sig", dtype="string", keep_default_na=False
        )

        self.assertEqual(result["appended_rows"], 2)
        self.assertEqual(len(saved), 3)
        self.assertEqual(
            list(saved.columns[: len(original.columns)]), list(original.columns)
        )
        assert_frame_equal(
            saved.loc[[0], original.columns].reset_index(drop=True),
            original,
            check_dtype=False,
        )
        manifested = saved.loc[
            saved["shadow_batch_id"].astype(str).eq(str(manifest["shadow_batch_id"]))
        ]
        self.assertEqual(len(manifested), 2)
        self.assertEqual(
            manifested["manifest_id"].astype(str).unique().tolist(),
            [str(manifest["manifest_id"])],
        )

    def test_20b_manifested_replay_rerun_is_idempotent_with_legacy_row(self) -> None:
        manifest = build_manifest(self.root, generation_mode="historical_replay")
        output = shadow_rows(manifest, count=2)
        legacy = output.iloc[[0]].drop(columns=list(SHADOW_HISTORY_MANIFEST_COLUMNS))
        path = self.root / "ml_shadow_history.csv"
        legacy.to_csv(path, index=False, encoding="utf-8-sig")

        first = append_shadow_history(path, output)
        second = append_shadow_history(path, output)

        self.assertEqual(first["appended_rows"], 2)
        self.assertEqual(second["appended_rows"], 0)
        self.assertEqual(second["total_rows"], 3)

    def test_20c_same_batch_with_different_manifest_still_conflicts(self) -> None:
        first = build_manifest(self.root)
        second = build_manifest(
            self.root, generated_at="2026-07-06T16:00:00+08:00"
        )
        path = self.root / "ml_shadow_history.csv"
        append_shadow_history(path, shadow_rows(first, count=1))
        before = path.read_bytes()
        conflicting = shadow_rows(second, count=1)
        conflicting["shadow_batch_id"] = first["shadow_batch_id"]

        with self.assertRaisesRegex(ValueError, "conflicts with existing manifest_id"):
            append_shadow_history(path, conflicting)

        self.assertEqual(path.read_bytes(), before)

    def test_20d_manifest_and_shadow_histories_link_manifested_replay(self) -> None:
        manifest = build_manifest(self.root, generation_mode="historical_replay")
        output = shadow_rows(manifest, count=2)
        _, manifest_path = write_shadow_manifest(self.root, manifest)
        manifest_history_path = self.root / "ml_shadow_manifest_history.csv"
        shadow_history_path = self.root / "ml_shadow_history.csv"
        append_manifest_history(manifest_history_path, manifest, manifest_path)
        output.iloc[[0]].drop(
            columns=list(SHADOW_HISTORY_MANIFEST_COLUMNS)
        ).to_csv(shadow_history_path, index=False, encoding="utf-8-sig")
        append_shadow_history(shadow_history_path, output)

        manifest_history = pd.read_csv(
            manifest_history_path,
            encoding="utf-8-sig",
            dtype="string",
            keep_default_na=False,
        )
        shadow_history = pd.read_csv(
            shadow_history_path,
            encoding="utf-8-sig",
            dtype="string",
            keep_default_na=False,
        )
        new_rows = shadow_history.loc[
            shadow_history["shadow_batch_id"].astype(str).eq(
                str(manifest["shadow_batch_id"])
            )
        ]
        linked = manifest_history.loc[
            manifest_history["shadow_batch_id"].astype(str).eq(
                str(manifest["shadow_batch_id"])
            )
        ]
        self.assertEqual(len(new_rows), 2)
        self.assertEqual(len(linked), 1)
        self.assertTrue(
            new_rows["manifest_id"].astype(str).eq(str(linked.iloc[0]["manifest_id"])).all()
        )

    def test_21_window_features_override_top_level_union_for_strict_match(self) -> None:
        manifest = build_manifest(self.root)
        _, history = self._persist_manifest(manifest)
        metadata = copy.deepcopy(oof_metadata())
        metadata["feature_columns"] = ["alpha", "beta", "union_only_feature"]
        metadata["feature_count"] = 3
        by_date, _ = self.analyzer.reconcile_live_shadow(
            oof_frame(), shadow_rows(manifest), metadata, history, self.root / "manifests"
        )
        self.assertEqual(by_date.loc[0, "feature_columns_hash_match"], "match")
        self.assertTrue(by_date.loc[0, "strictly_comparable"])

    def test_22_feature_order_is_part_of_window_contract(self) -> None:
        manifest = build_manifest(self.root, features=["beta", "alpha"])
        _, history = self._persist_manifest(manifest)
        by_date, _ = self._reconcile(shadow_rows(manifest), history)
        self.assertEqual(by_date.loc[0, "feature_columns_hash_match"], "mismatch")
        self.assertEqual(by_date.loc[0, "model_config_match"], "mismatch")
        self.assertFalse(by_date.loc[0, "strictly_comparable"])

    def test_23_missing_oof_window_is_not_comparable(self) -> None:
        manifest = build_manifest(self.root)
        _, history = self._persist_manifest(manifest)
        metadata = copy.deepcopy(oof_metadata())
        metadata["walk_forward_windows"][0]["prediction_start_date"] = "2026-08-01"
        metadata["walk_forward_windows"][0]["prediction_end_date"] = "2026-08-31"
        by_date, _ = self.analyzer.reconcile_live_shadow(
            oof_frame(), shadow_rows(manifest), metadata, history, self.root / "manifests"
        )
        self.assertEqual(by_date.loc[0, "oof_window_resolution_status"], "not_comparable")
        self.assertEqual(by_date.loc[0, "feature_columns_hash_match"], "not_comparable")
        self.assertFalse(by_date.loc[0, "strictly_comparable"])

    def test_24_overlapping_oof_windows_are_ambiguous(self) -> None:
        manifest = build_manifest(self.root)
        _, history = self._persist_manifest(manifest)
        metadata = copy.deepcopy(oof_metadata())
        overlapping = copy.deepcopy(metadata["walk_forward_windows"][0])
        overlapping["prediction_start_date"] = "2026-07-05"
        metadata["walk_forward_windows"].append(overlapping)
        by_date, _ = self.analyzer.reconcile_live_shadow(
            oof_frame(), shadow_rows(manifest), metadata, history, self.root / "manifests"
        )
        self.assertEqual(by_date.loc[0, "oof_window_resolution_status"], "ambiguous")
        self.assertEqual(by_date.loc[0, "feature_columns_hash_match"], "ambiguous")
        self.assertFalse(by_date.loc[0, "strictly_comparable"])

    def test_25_legacy_top_level_features_cannot_create_false_match(self) -> None:
        manifest = build_manifest(self.root)
        _, history = self._persist_manifest(manifest)
        metadata = copy.deepcopy(oof_metadata())
        metadata["walk_forward_windows"] = []
        by_date, _ = self.analyzer.reconcile_live_shadow(
            oof_frame(), shadow_rows(manifest), metadata, history, self.root / "manifests"
        )
        self.assertEqual(by_date.loc[0, "feature_columns_hash_match"], "not_comparable")
        self.assertFalse(by_date.loc[0, "strictly_comparable"])

    def test_26_identical_full_model_parameters_match(self) -> None:
        manifest = build_manifest(self.root)
        _, history = self._persist_manifest(manifest)
        by_date, _ = self._reconcile(shadow_rows(manifest), history)
        self.assertEqual(by_date.loc[0, "model_parameters_match"], "match")
        self.assertTrue(by_date.loc[0, "strictly_comparable"])

    def test_27_each_model_parameter_change_breaks_strict_match(self) -> None:
        changes = {
            "C": 0.5,
            "class_weight": None,
            "solver": "liblinear",
            "max_iter": 1000,
            "random_state": 7,
        }
        for field, changed_value in changes.items():
            with self.subTest(field=field):
                case_root = self.root / f"parameter-{field}"
                case_root.mkdir()
                parameters = dict(MODEL_PARAMETERS)
                parameters[field] = changed_value
                manifest = build_manifest(case_root, model_parameters=parameters)
                _, manifest_path = write_shadow_manifest(case_root, manifest)
                history_path = case_root / "ml_shadow_manifest_history.csv"
                append_manifest_history(history_path, manifest, manifest_path)
                history = pd.read_csv(history_path)
                by_date, _ = self.analyzer.reconcile_live_shadow(
                    oof_frame(),
                    shadow_rows(manifest),
                    oof_metadata(),
                    history,
                    case_root / "manifests",
                )
                self.assertEqual(by_date.loc[0, "model_parameters_match"], "mismatch")
                self.assertEqual(by_date.loc[0, "model_config_match"], "mismatch")
                self.assertFalse(by_date.loc[0, "strictly_comparable"])

    def test_28_model_parameter_key_order_does_not_affect_match(self) -> None:
        reordered = dict(reversed(list(MODEL_PARAMETERS.items())))
        manifest = build_manifest(self.root, model_parameters=reordered)
        _, history = self._persist_manifest(manifest)
        by_date, _ = self._reconcile(shadow_rows(manifest), history)
        self.assertEqual(by_date.loc[0, "model_parameters_match"], "match")
        self.assertTrue(by_date.loc[0, "strictly_comparable"])

    def test_29_non_logistic_model_package_is_rejected_before_writes(self) -> None:
        from scripts.generate_ml_shadow_signals import _load_model_package

        random_forest_class = type(
            "RandomForestRegressor",
            (),
            {"__module__": "sklearn.ensemble._forest"},
        )
        pipeline = type(
            "FakePipeline",
            (),
            {"named_steps": {"model": random_forest_class()}},
        )()
        package = {
            "pipeline": pipeline,
            "features": FEATURES,
            "target": "future_top30_5d",
            "model_type": "logistic",
        }
        with self.assertRaisesRegex(ValueError, "estimator=.*RandomForestRegressor"):
            _load_model_package(
                self.root / "non-logistic.joblib",
                "future_top30_5d",
                "logistic",
                package_loader=lambda _: package,
            )
        self.assertFalse((self.root / "manifests").exists())
        self.assertFalse((self.root / "ml_shadow_manifest_history.csv").exists())

    def test_30_atomic_csv_preserves_schema_order_bom_and_values(self) -> None:
        frame = pd.DataFrame({"second": [2.5, 1.5], "first": ["b", "a"]})
        path = self.root / "atomic.csv"
        atomic_write_csv(path, frame)
        self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
        saved = pd.read_csv(path, encoding="utf-8-sig")
        self.assertEqual(saved.columns.tolist(), ["second", "first"])
        assert_frame_equal(saved, frame)
        self.assertEqual(list(self.root.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
