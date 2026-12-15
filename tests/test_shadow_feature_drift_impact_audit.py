from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.generate_ml_shadow_signals import replay_shadow_signals
from scripts.run_ml_shadow_feature_drift_impact_audit import build_parser
from src.ml.shadow_feature_drift_audit import (
    NO_MATERIAL_MAX_RANK_CHANGE,
    NO_MATERIAL_TOP20_JACCARD,
    ShadowFeatureDriftAuditConfig,
    ShadowFeatureDriftAuditError,
    ShadowFeatureDriftImpactAudit,
    classify_impact,
    compare_shadow_frames,
    prepare_point_in_time_replay_dataset,
    select_original_live_batch,
)


class ShadowFeatureDriftImpactAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.shadow = self.root / "shadow"
        self.shadow.mkdir()
        self.frozen = self.root / "frozen.csv"
        self.oof = self.root / "oof.csv"
        self.dataset_811 = self.root / "daily_20260811.csv"
        self.dataset_814 = self.root / "daily_20260814.csv"
        self.symbols = [f"{index:06d}.SZ" for index in range(1, 61)]
        self._write_datasets()
        self._write_shadow_inputs()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_datasets(self) -> None:
        frozen_rows: list[dict[str, object]] = []
        for date in ("2026-07-30", "2026-07-31"):
            for index, symbol in enumerate(self.symbols, start=1):
                frozen_rows.append({
                    "as_of_date": date,
                    "symbol": symbol,
                    "alpha": float(index),
                    "current_price": float(index + 10),
                    "future_top30_5d": pd.NA if date == "2026-07-31" else index % 2,
                })
        frozen = pd.DataFrame(frozen_rows)
        frozen.to_csv(self.frozen, index=False, encoding="utf-8-sig")
        self.oof.write_bytes(b"prediction_date,symbol\n")

        for date_text, path, historical_label, drift in (
            ("2026-08-11", self.dataset_811, 0, True),
            ("2026-08-14", self.dataset_814, 1, False),
        ):
            frame = frozen.copy()
            frame.loc[frame["as_of_date"].eq("2026-07-31"), "future_top30_5d"] = (
                historical_label
            )
            if drift:
                historical = frame["as_of_date"].le("2026-07-31")
                frame.loc[historical, "current_price"] = (
                    frame.loc[historical, "current_price"] + 1000.0
                )
            target = pd.DataFrame({
                "as_of_date": date_text,
                "symbol": self.symbols,
                "alpha": np.arange(1, 61, dtype=float),
                "current_price": np.arange(101, 161, dtype=float),
                "future_top30_5d": pd.NA,
            })
            pd.concat([frame, target], ignore_index=True).to_csv(
                path,
                index=False,
                encoding="utf-8-sig",
            )

    def _shadow_frame(
        self,
        date_text: str,
        *,
        manifest_id: str | None = None,
        batch_id: str | None = None,
    ) -> pd.DataFrame:
        manifest_id = manifest_id or f"manifest_{date_text.replace('-', '')}"
        batch_id = batch_id or f"batch_{date_text.replace('-', '')}"
        return pd.DataFrame({
            "as_of_date": date_text,
            "symbol": self.symbols,
            "ml_score": np.linspace(1.0, 0.01, 60),
            "ml_rank": np.arange(1, 61),
            "shadow_action": [
                "ml_top10_watch" if rank <= 10
                else "ml_top20_watch" if rank <= 20
                else "ml_top50_watch" if rank <= 50
                else "ml_ignore"
                for rank in range(1, 61)
            ],
            "shadow_risk_level": "low",
            "manifest_id": manifest_id,
            "shadow_batch_id": batch_id,
            "generation_mode": "live_shadow",
        })

    def _write_shadow_inputs(self) -> None:
        history = pd.concat([
            self._shadow_frame("2026-08-11"),
            self._shadow_frame("2026-08-14"),
        ], ignore_index=True)
        history.to_csv(
            self.shadow / "ml_shadow_history.csv",
            index=False,
            encoding="utf-8-sig",
        )
        history.loc[history["as_of_date"].eq("2026-08-14")].to_csv(
            self.shadow / "ml_shadow_latest.csv",
            index=False,
            encoding="utf-8-sig",
        )
        (self.shadow / "ml_shadow_latest.json").write_text(
            json.dumps({"as_of_date": "2026-08-14"}),
            encoding="utf-8",
        )
        pd.DataFrame({"signal_date": ["2026-08-11"]}).to_csv(
            self.shadow / "ml_shadow_outcomes.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame([
            {
                "prediction_date": date_text,
                "manifest_id": f"manifest_{date_text.replace('-', '')}",
                "shadow_batch_id": f"batch_{date_text.replace('-', '')}",
                "generation_mode": "live_shadow",
            }
            for date_text in ("2026-08-11", "2026-08-14")
        ]).to_csv(
            self.shadow / "ml_shadow_manifest_history.csv",
            index=False,
            encoding="utf-8-sig",
        )

    def _config(self, output_name: str = "audit") -> ShadowFeatureDriftAuditConfig:
        return ShadowFeatureDriftAuditConfig(
            frozen_dataset=self.frozen,
            baseline_oof=self.oof,
            dataset_by_date={
                "2026-08-11": self.dataset_811,
                "2026-08-14": self.dataset_814,
            },
            shadow_dir=self.shadow,
            output_dir=self.root / output_name,
            expected_symbol_count=60,
        )

    def _protected_hashes(self) -> dict[str, str]:
        paths = [
            self.frozen,
            self.oof,
            self.shadow / "ml_shadow_history.csv",
            self.shadow / "ml_shadow_latest.csv",
            self.shadow / "ml_shadow_latest.json",
            self.shadow / "ml_shadow_outcomes.csv",
            self.shadow / "ml_shadow_manifest_history.csv",
        ]
        return {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        }

    def _fake_replay(self, captures: dict[str, pd.DataFrame], output_dir: Path):
        def replay(frame, *, as_of_date, target, thresholds):
            self.assertTrue((output_dir / "audit_spec.json").exists())
            captures[as_of_date] = frame.copy(deep=True)
            return self._shadow_frame(as_of_date).drop(
                columns=["manifest_id", "shadow_batch_id", "generation_mode"]
            ), {
                "target": target,
                "top_k_thresholds": list(thresholds),
                "prediction_timing": "after_close",
            }

        return replay

    def test_01_point_in_time_replay_keeps_811_labels_and_overlays_frozen_features(self) -> None:
        captures: dict[str, pd.DataFrame] = {}
        config = self._config()
        before = self._protected_hashes()
        summary = ShadowFeatureDriftImpactAudit(
            config,
            replay_generator=self._fake_replay(captures, Path(config.output_dir)),
        ).run()

        historical_811 = captures["2026-08-11"].loc[
            captures["2026-08-11"]["as_of_date"].eq("2026-07-31")
        ]
        historical_814 = captures["2026-08-14"].loc[
            captures["2026-08-14"]["as_of_date"].eq("2026-07-31")
        ]
        self.assertTrue(historical_811["future_top30_5d"].eq(0).all())
        self.assertTrue(historical_814["future_top30_5d"].eq(1).all())
        self.assertEqual(historical_811["current_price"].iloc[0], 11.0)
        self.assertEqual(summary["impact_status"], "no_material_impact")
        self.assertTrue(summary["protected_artifacts_unchanged"])
        self.assertEqual(self._protected_hashes(), before)
        original = pd.read_csv(Path(config.output_dir) / "shadow_20260811_original.csv")
        corrected = pd.read_csv(
            Path(config.output_dir) / "shadow_20260811_corrected_replay.csv"
        )
        self.assertTrue(original["research_only"].all())
        self.assertTrue(corrected["research_only"].all())

    def test_02_prepare_replay_does_not_mutate_dated_or_frozen_frames(self) -> None:
        frozen = pd.read_csv(self.frozen, encoding="utf-8-sig")
        dated = pd.read_csv(self.dataset_811, encoding="utf-8-sig")
        frozen_before = frozen.copy(deep=True)
        dated_before = dated.copy(deep=True)
        corrected, audit = prepare_point_in_time_replay_dataset(
            dated,
            frozen,
            "2026-08-11",
        )
        pd.testing.assert_frame_equal(frozen, frozen_before)
        pd.testing.assert_frame_equal(dated, dated_before)
        self.assertTrue(audit["dated_label_values_preserved"])
        self.assertFalse(audit["later_matured_labels_used"])
        self.assertEqual(audit["historical_feature_repair_output_mismatch_rows"], 0)
        self.assertTrue(
            corrected.loc[
                corrected["as_of_date"].eq("2026-07-31"),
                "future_top30_5d",
            ].eq(0).all()
        )

    def test_03_original_batch_selection_is_identity_based_and_ambiguity_blocks(self) -> None:
        history = pd.read_csv(self.shadow / "ml_shadow_history.csv")
        manifests = pd.read_csv(self.shadow / "ml_shadow_manifest_history.csv")
        selected, identity = select_original_live_batch(
            history,
            manifests,
            "2026-08-11",
        )
        self.assertEqual(len(selected), 60)
        self.assertEqual(identity["manifest_id"], "manifest_20260811")

        second = self._shadow_frame(
            "2026-08-11",
            manifest_id="manifest_second",
            batch_id="batch_second",
        )
        second_manifest = pd.DataFrame([{
            "prediction_date": "2026-08-11",
            "manifest_id": "manifest_second",
            "shadow_batch_id": "batch_second",
            "generation_mode": "live_shadow",
        }])
        with self.assertRaisesRegex(ShadowFeatureDriftAuditError, "ambiguous"):
            select_original_live_batch(
                pd.concat([history, second], ignore_index=True),
                pd.concat([manifests, second_manifest], ignore_index=True),
                "2026-08-11",
            )

    def test_04_score_rank_topk_and_entered_exited_metrics(self) -> None:
        original = self._shadow_frame("2026-08-11")
        corrected = original.copy()
        rank_one = corrected["ml_rank"].eq(1)
        rank_eleven = corrected["ml_rank"].eq(11)
        corrected.loc[rank_one, "ml_rank"] = 11
        corrected.loc[rank_eleven, "ml_rank"] = 1
        corrected.loc[rank_one, "ml_score"] = 0.70
        corrected.loc[rank_eleven, "ml_score"] = 1.10
        comparison, metrics = compare_shadow_frames(original, corrected)
        self.assertEqual(metrics["row_count"], 60)
        self.assertEqual(metrics["unchanged_rank_count"], 58)
        self.assertEqual(metrics["max_rank_change"], 10)
        self.assertEqual(metrics["rank_change_ge_10_count"], 2)
        self.assertEqual(metrics["top10_entered_symbols"], [self.symbols[10]])
        self.assertEqual(metrics["top10_exited_symbols"], [self.symbols[0]])
        self.assertAlmostEqual(metrics["top10_jaccard"], 9 / 11)
        self.assertEqual(metrics["top20_jaccard"], 1.0)
        self.assertEqual(int(comparison["top10_membership_changed"].sum()), 2)
        self.assertEqual(classify_impact(metrics), "minor_ranking_impact")

    def test_05_impact_thresholds_are_fixed_and_material_boundary_is_enforced(self) -> None:
        no_material = {
            "top20_jaccard": NO_MATERIAL_TOP20_JACCARD,
            "max_rank_change": NO_MATERIAL_MAX_RANK_CHANGE - 1,
        }
        minor = {"top20_jaccard": 0.80, "max_rank_change": 20}
        material = {"top20_jaccard": 0.79, "max_rank_change": 1}
        self.assertEqual(classify_impact(no_material), "no_material_impact")
        self.assertEqual(classify_impact(minor), "minor_ranking_impact")
        self.assertEqual(classify_impact(material), "material_ranking_impact")

    def test_06_replay_api_uses_formal_training_and_scoring_helpers(self) -> None:
        class FakePipeline:
            def predict_proba(self, frame):
                score = pd.to_numeric(frame["alpha"], errors="raise").to_numpy()
                score = score / score.max()
                return np.column_stack([1.0 - score, score])

        frame = pd.concat([
            pd.DataFrame({
                "as_of_date": "2026-08-10",
                "symbol": self.symbols,
                "alpha": np.arange(1, 61, dtype=float),
                "future_top30_5d": [index % 2 for index in range(60)],
            }),
            pd.DataFrame({
                "as_of_date": "2026-08-11",
                "symbol": self.symbols,
                "alpha": np.arange(1, 61, dtype=float),
                "future_top30_5d": pd.NA,
            }),
        ], ignore_index=True)
        with patch(
            "scripts.generate_ml_shadow_signals._train_shadow_model",
            return_value=(
                FakePipeline(),
                ["alpha"],
                60,
                {
                    "training_start_date": "2026-08-10",
                    "training_end_date": "2026-08-10",
                    "label_maturity_cutoff": "2026-08-10",
                },
            ),
        ) as trainer:
            output, metadata = replay_shadow_signals(
                frame,
                as_of_date="2026-08-11",
            )
        trainer.assert_called_once()
        self.assertEqual(metadata["model_type"], "logistic")
        self.assertEqual(metadata["prediction_timing"], "after_close")
        self.assertEqual(output.iloc[0]["symbol"], self.symbols[-1])
        self.assertEqual(output.iloc[0]["ml_rank"], 1)

    def test_07_repeated_inputs_produce_deterministic_outputs(self) -> None:
        captures_one: dict[str, pd.DataFrame] = {}
        config_one = self._config("audit_one")
        first = ShadowFeatureDriftImpactAudit(
            config_one,
            replay_generator=self._fake_replay(
                captures_one,
                Path(config_one.output_dir),
            ),
        ).run()
        captures_two: dict[str, pd.DataFrame] = {}
        config_two = self._config("audit_two")
        second = ShadowFeatureDriftImpactAudit(
            config_two,
            replay_generator=self._fake_replay(
                captures_two,
                Path(config_two.output_dir),
            ),
        ).run()
        self.assertEqual(first, second)
        self.assertEqual(
            (Path(config_one.output_dir) / "shadow_20260811_comparison.csv").read_bytes(),
            (Path(config_two.output_dir) / "shadow_20260811_comparison.csv").read_bytes(),
        )

    def test_08_cli_contract_is_explicit_and_has_no_production_write_switch(self) -> None:
        parser = build_parser()
        args = parser.parse_args([
            "--frozen-dataset", str(self.frozen),
            "--baseline-oof", str(self.oof),
            "--dataset-20260811", str(self.dataset_811),
            "--dataset-20260814", str(self.dataset_814),
            "--shadow-dir", str(self.shadow),
            "--output-dir", str(self.root / "audit_cli"),
        ])
        self.assertEqual(Path(args.dataset_20260811), self.dataset_811)
        self.assertNotIn("promote_latest", vars(args))
        self.assertNotIn("generation_mode", vars(args))


if __name__ == "__main__":
    unittest.main()
