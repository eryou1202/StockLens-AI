from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.import_ml_shadow_data_quality import (
    build_parser,
    import_and_refresh_quality_summary,
)
from scripts.update_ml_shadow_outcomes import _summary
from src.ml.shadow_data_quality import (
    MATERIAL_EXCLUSION_REASON,
    ShadowDataQualityError,
    apply_evaluation_eligibility,
    import_quality_audit,
    quality_dashboard_state,
    quality_records_from_feature_drift_audit,
    read_quality_ledger,
)


class ShadowDataQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.shadow = self.root / "shadow"
        self.shadow.mkdir()
        self.dataset = self.root / "dataset.csv"
        self.audit_dir = self.root / "audit"
        self.audit_dir.mkdir()
        self.audit_summary = self.audit_dir / "shadow_feature_drift_impact_summary.json"
        self.ledger = self.shadow / "ml_shadow_data_quality_ledger.csv"
        self._write_inputs()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    @staticmethod
    def _batch_rows(
        date_text: str,
        manifest_id: str,
        batch_id: str,
        returns: tuple[float, float, float, float],
    ) -> pd.DataFrame:
        buckets = ("top10", "top20", "top50", "outside_top50")
        actions = (
            "ml_top10_watch",
            "ml_top20_watch",
            "ml_top50_watch",
            "ml_ignore",
        )
        return pd.DataFrame({
            "as_of_date": date_text,
            "symbol": [f"{manifest_id}_{index}" for index in range(4)],
            "ml_rank": [1, 11, 21, 51],
            "ml_score": [0.9, 0.8, 0.7, 0.1],
            "ml_bucket": buckets,
            "shadow_risk_level": ["low", "medium", "high", "extreme"],
            "shadow_action": actions,
            "manifest_id": manifest_id,
            "shadow_batch_id": batch_id,
            "generation_mode": "live_shadow",
            "future_return_1d": returns,
            "future_return_3d": returns,
            "future_return_5d": returns,
            "future_return_10d": returns,
            "future_excess_return_5d": returns,
            "future_rank_pct_5d": [0.1, 0.2, 0.3, 0.9],
            "hit_5d": [int(value > 0) for value in returns],
            "outcome_status": "complete",
        })

    def _write_inputs(self) -> None:
        outcomes = pd.concat([
            self._batch_rows(
                "2026-08-11", "manifest_material", "batch_material",
                (1.0, 1.0, 1.0, -1.0),
            ),
            self._batch_rows(
                "2026-08-11", "manifest_same_date_unknown", "batch_unknown",
                (0.2, 0.2, 0.2, -0.2),
            ),
            self._batch_rows(
                "2026-08-14", "manifest_clean", "batch_clean",
                (0.4, 0.4, 0.4, -0.4),
            ),
        ], ignore_index=True)
        outcomes.to_csv(
            self.shadow / "ml_shadow_outcomes.csv",
            index=False,
            encoding="utf-8-sig",
        )
        outcomes.drop(columns=[
            "future_return_1d",
            "future_return_3d",
            "future_return_5d",
            "future_return_10d",
            "future_excess_return_5d",
            "future_rank_pct_5d",
            "hit_5d",
            "outcome_status",
        ]).to_csv(
            self.shadow / "ml_shadow_history.csv",
            index=False,
            encoding="utf-8-sig",
        )
        outcomes.loc[outcomes["as_of_date"].eq("2026-08-14")].to_csv(
            self.shadow / "ml_shadow_latest.csv",
            index=False,
            encoding="utf-8-sig",
        )
        (self.shadow / "ml_shadow_latest.json").write_text(
            json.dumps({"as_of_date": "2026-08-14"}), encoding="utf-8"
        )
        outcomes.loc[:, [
            "as_of_date", "manifest_id", "shadow_batch_id", "generation_mode"
        ]].drop_duplicates().rename(columns={
            "as_of_date": "prediction_date"
        }).to_csv(
            self.shadow / "ml_shadow_manifest_history.csv",
            index=False,
            encoding="utf-8-sig",
        )
        dataset_rows = outcomes.loc[:, ["as_of_date", "symbol"]].copy()
        for column in (
            "future_return_1d",
            "future_return_3d",
            "future_return_5d",
            "future_return_10d",
            "future_top30_5d",
        ):
            dataset_rows[column] = 0.1
        dataset_rows.to_csv(self.dataset, index=False, encoding="utf-8-sig")
        (self.audit_dir / "shadow_20260811_corrected_replay.csv").write_text(
            "research_only\ntrue\n", encoding="utf-8"
        )
        self.audit_summary.write_text(
            json.dumps({
                "audit_version": "ml_shadow_historical_feature_drift_impact_v1",
                "audit_completed": True,
                "protected_artifacts_unchanged": True,
                "impact_status": "material_ranking_impact",
                "corrected_official_batch_generated": False,
                "date_results": [
                    {
                        "prediction_date": "2026-08-11",
                        "impact_status": "material_ranking_impact",
                        "original_batch_identity": {
                            "prediction_date": "2026-08-11",
                            "manifest_id": "manifest_material",
                            "shadow_batch_id": "batch_material",
                            "generation_mode": "live_shadow",
                        },
                    },
                    {
                        "prediction_date": "2026-08-14",
                        "impact_status": "no_material_impact",
                        "original_batch_identity": {
                            "prediction_date": "2026-08-14",
                            "manifest_id": "manifest_clean",
                            "shadow_batch_id": "batch_clean",
                            "generation_mode": "live_shadow",
                        },
                    },
                ],
            }, sort_keys=True),
            encoding="utf-8",
        )

    def _protected_bytes(self) -> dict[str, bytes]:
        return {
            name: (self.shadow / name).read_bytes()
            for name in (
                "ml_shadow_history.csv",
                "ml_shadow_latest.csv",
                "ml_shadow_latest.json",
                "ml_shadow_manifest_history.csv",
                "ml_shadow_outcomes.csv",
            )
        }

    def test_01_material_and_no_material_findings_map_to_eligibility(self) -> None:
        records = quality_records_from_feature_drift_audit(self.audit_summary)
        material = records.loc[records["as_of_date"].eq("2026-08-11")].iloc[0]
        clean = records.loc[records["as_of_date"].eq("2026-08-14")].iloc[0]
        self.assertFalse(material["evaluation_eligible"])
        self.assertEqual(
            material["evaluation_exclusion_reason"], MATERIAL_EXCLUSION_REASON
        )
        self.assertTrue(clean["evaluation_eligible"])
        self.assertEqual(clean["evaluation_exclusion_reason"], "")

    def test_02_import_preserves_history_latest_manifest_and_outcome_bytes(self) -> None:
        before = self._protected_bytes()
        result = import_and_refresh_quality_summary(
            audit_summary=self.audit_summary,
            shadow_dir=self.shadow,
            dataset=self.dataset,
        )
        self.assertEqual(self._protected_bytes(), before)
        self.assertTrue(result["protected_artifacts_unchanged"])
        self.assertEqual(result["evaluation_excluded_rows"], 4)
        self.assertEqual(result["evaluation_eligible_rows"], 8)
        self.assertEqual(result["excluded_batch_count"], 1)

    def test_03_excluded_batch_is_absent_from_aggregates_but_rows_are_retained(self) -> None:
        import_and_refresh_quality_summary(
            audit_summary=self.audit_summary,
            shadow_dir=self.shadow,
            dataset=self.dataset,
        )
        outcomes = pd.read_csv(self.shadow / "ml_shadow_outcomes.csv")
        self.assertEqual(len(outcomes), 12)
        summary = json.loads(
            (self.shadow / "ml_shadow_outcome_summary.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertAlmostEqual(summary["top10_avg_return_5d"], 0.3)
        self.assertEqual(summary["total_rows"], 12)
        self.assertEqual(summary["evaluation_excluded_rows"], 4)
        self.assertEqual(
            summary["exclusion_reason_counts"],
            {MATERIAL_EXCLUSION_REASON: 4},
        )
        by_date = summary["aggregations"]["by_as_of_date"]
        self.assertEqual({row["as_of_date"] for row in by_date}, {
            "2026-08-11", "2026-08-14"
        })

    def test_04_batch_identity_is_not_date_only_and_unknown_defaults_eligible(self) -> None:
        ledger, _ = import_quality_audit(self.audit_summary, self.ledger)
        outcomes = pd.read_csv(self.shadow / "ml_shadow_outcomes.csv")
        qualified, counts = apply_evaluation_eligibility(outcomes, ledger)
        material = qualified["manifest_id"].eq("manifest_material")
        same_date_unknown = qualified["manifest_id"].eq(
            "manifest_same_date_unknown"
        )
        self.assertFalse(qualified.loc[material, "evaluation_eligible"].any())
        self.assertTrue(
            qualified.loc[same_date_unknown, "evaluation_eligible"].all()
        )
        self.assertTrue(
            qualified.loc[same_date_unknown, "quality_impact_status"].eq(
                "un_audited"
            ).all()
        )
        self.assertEqual(counts["un_audited_default_eligible_rows"], 4)

    def test_05_duplicate_import_is_idempotent_and_persistent_outputs_are_deterministic(self) -> None:
        first = import_and_refresh_quality_summary(
            audit_summary=self.audit_summary,
            shadow_dir=self.shadow,
            dataset=self.dataset,
        )
        ledger_bytes = self.ledger.read_bytes()
        summary_bytes = (
            self.shadow / "ml_shadow_outcome_summary.json"
        ).read_bytes()
        second = import_and_refresh_quality_summary(
            audit_summary=self.audit_summary,
            shadow_dir=self.shadow,
            dataset=self.dataset,
        )
        self.assertEqual(first["ledger_row_count"], second["ledger_row_count"])
        self.assertEqual(second["appended_record_count"], 0)
        self.assertEqual(second["idempotent_record_count"], 2)
        self.assertEqual(self.ledger.read_bytes(), ledger_bytes)
        self.assertEqual(
            (self.shadow / "ml_shadow_outcome_summary.json").read_bytes(),
            summary_bytes,
        )

    def test_06_conflicting_conclusion_is_not_silently_overwritten(self) -> None:
        import_quality_audit(self.audit_summary, self.ledger)
        payload = json.loads(self.audit_summary.read_text(encoding="utf-8"))
        payload["date_results"][0]["impact_status"] = "no_material_impact"
        conflict = self.audit_dir / "conflict.json"
        conflict.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        before = self.ledger.read_bytes()
        with self.assertRaisesRegex(ShadowDataQualityError, "manual review"):
            import_quality_audit(conflict, self.ledger)
        self.assertEqual(self.ledger.read_bytes(), before)

    def test_07_corrected_replay_is_not_imported_as_history_or_outcome(self) -> None:
        before = self._protected_bytes()
        import_and_refresh_quality_summary(
            audit_summary=self.audit_summary,
            shadow_dir=self.shadow,
            dataset=self.dataset,
        )
        self.assertEqual(self._protected_bytes(), before)
        ledger = read_quality_ledger(self.ledger)
        self.assertFalse(
            ledger["quality_audit_path"].str.contains("corrected_replay").any()
        )
        summary = json.loads(
            (self.shadow / "ml_shadow_outcome_summary.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertFalse(summary["corrected_replay_included_in_formal_outcomes"])

    def test_08_dashboard_state_is_research_only_and_exposes_recent_exclusions(self) -> None:
        ledger, _ = import_quality_audit(self.audit_summary, self.ledger)
        state = quality_dashboard_state(ledger)
        self.assertTrue(state["research_only"])
        self.assertEqual(state["audited_batch_count"], 2)
        self.assertEqual(state["evaluation_eligible_batch_count"], 1)
        self.assertEqual(state["evaluation_excluded_batch_count"], 1)
        self.assertEqual(state["recent_exclusions"][0]["as_of_date"], "2026-08-11")
        app_source = (
            Path(__file__).parents[1] / "src" / "app" / "streamlit_app.py"
        ).read_text(encoding="utf-8")
        self.assertIn("Shadow Data Quality", app_source)
        self.assertIn("Research-only quality control", app_source)
        self.assertIn("original operational batches are preserved", app_source)

    def test_09_outcome_summary_without_ledger_keeps_un_audited_rows_eligible(self) -> None:
        outcomes = pd.read_csv(self.shadow / "ml_shadow_outcomes.csv")
        dataset = pd.read_csv(self.dataset)
        summary = _summary(outcomes, "history.csv", "dataset.csv", dataset)
        self.assertEqual(summary["evaluation_eligible_rows"], 12)
        self.assertEqual(summary["evaluation_excluded_rows"], 0)
        self.assertEqual(summary["excluded_batch_count"], 0)

    def test_10_import_cli_has_only_research_quality_inputs(self) -> None:
        args = build_parser().parse_args([
            "--audit-summary", str(self.audit_summary),
            "--shadow-dir", str(self.shadow),
            "--dataset", str(self.dataset),
        ])
        self.assertEqual(Path(args.audit_summary), self.audit_summary)
        self.assertNotIn("overwrite_history", vars(args))
        self.assertNotIn("promote_latest", vars(args))


if __name__ == "__main__":
    unittest.main()
