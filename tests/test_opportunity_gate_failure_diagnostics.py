from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.ml.opportunity_gate_failure_diagnostics import (
    EXPECTED_FAILED_RULES,
    OpportunityGateFailureDiagnosticError,
    OpportunityGateFailureDiagnostics,
    file_sha256,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVICE = OpportunityGateFailureDiagnostics()

MAPPING = [
    {
        "concept": "context_universe_return_10d",
        "flag": "universe_return_10d_stress_flag",
        "group": "market_stress",
    },
    {
        "concept": "context_breadth_up_ratio_5d",
        "flag": "breadth_up_ratio_5d_stress_flag",
        "group": "market_stress",
    },
    {
        "concept": "context_market_drawdown_20d",
        "flag": "market_drawdown_20d_stress_flag",
        "group": "market_stress",
    },
    {
        "concept": "context_market_volatility_20d",
        "flag": "market_volatility_20d_stress_flag",
        "group": "market_stress",
    },
    {
        "concept": "score_dispersion",
        "flag": "score_dispersion_weak_flag",
        "group": "opportunity_weakness",
    },
    {
        "concept": "top20_top50_score_gap",
        "flag": "top20_top50_score_gap_weak_flag",
        "group": "opportunity_weakness",
    },
    {
        "concept": "top20_rank_stability",
        "flag": "top20_rank_stability_weak_flag",
        "group": "opportunity_weakness",
    },
]


def frozen_summary(*, status: str = "rejected") -> dict:
    rules = [
        {"name": name, "operator": "ge", "threshold": value["threshold"], "value": value["value"], "passed": False}
        for name, value in EXPECTED_FAILED_RULES.items()
    ]
    return {
        "candidate_status": status,
        "evaluation_mode": "full",
        "selected_prediction_date_count": 199,
        "baseline_ranking_modified": False,
        "training_performed": False,
        "protected_inputs_unchanged": True,
        "frozen_executable_parity": "passed",
        "shadow_write_performed": False,
        "production_change_allowed": False,
        "acceptance": {
            "passed_rule_count": 13,
            "failed_rule_count": 2,
            "inconclusive_rule_count": 0,
            "rules": rules,
        },
    }


def states_frame() -> pd.DataFrame:
    dates = [
        "2026-03-30", "2026-03-31", "2026-04-01", "2026-04-02",
        "2026-04-03", "2026-06-29", "2026-06-30", "2026-07-01",
        "2026-07-02", "2026-07-03",
    ]
    states = ["FULL", "REDUCED", "REDUCED", "CASH", "FULL", "REDUCED", "FULL", "REDUCED", "CASH", "FULL"]
    rows = []
    for index, (date, state) in enumerate(zip(dates, states, strict=True)):
        row = {
            "prediction_date": date,
            "exposure_state": state,
            "exposure": {"FULL": 1.0, "REDUCED": 0.5, "CASH": 0.0}[state],
            "gate_eligible": True,
            "market_stress_count": 2 if state != "FULL" else 0,
            "opportunity_weakness_count": 1 if state == "REDUCED" else 2 if state == "CASH" else 0,
            "reason_codes": "market_stress" if state == "REDUCED" else "market_and_opportunity" if state == "CASH" else "no_gate_trigger",
        }
        for item in MAPPING:
            row[item["flag"]] = bool(index % 2 == 0 and state != "FULL")
        rows.append(row)
    return pd.DataFrame(rows)


def performance_frame(states: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for top_k in (20, 10):
        for index, state in states.reset_index(drop=True).iterrows():
            baseline = [-0.03, 0.04, 0.02, 0.03, -0.01, 0.02, 0.03, -0.04, -0.03, 0.02][index]
            gate = [-0.01, 0.01, 0.00, -0.002, -0.005, 0.00, 0.01, -0.005, -0.002, 0.01][index]
            row = state.to_dict()
            row.update({
                "prediction_date": state["prediction_date"],
                "horizon": 5,
                "top_k": top_k,
                "outcome_status": "completed",
                "baseline_gross_return": baseline + 0.002,
                "gate_gross_return": gate + 0.0025,
                "baseline_total_transaction_cost": 0.002,
                "gate_total_transaction_cost": 0.0025,
                "baseline_net_return": baseline,
                "gate_net_return": gate,
                "baseline_cash_weight": 0.0,
                "gate_cash_weight": 1.0 - state["exposure"],
                "baseline_total_turnover": 0.1,
                "gate_total_turnover": 0.2 if state["exposure_state"] != "FULL" else 0.1,
            })
            rows.append(row)
    return pd.DataFrame(rows)


def non_overlapping_frame(states: pd.DataFrame) -> pd.DataFrame:
    performance = performance_frame(states)
    full_history = performance.assign(period="full_history")
    diagnostic_july = performance.loc[
        performance["prediction_date"].ge("2026-07-01")
    ].assign(period="diagnostic_july")
    return pd.concat([full_history, diagnostic_july], ignore_index=True)


class OpportunityGateFailureDiagnosticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.states = states_frame()
        self.performance = performance_frame(self.states)

    def test_01_expected_rejected_summary_is_accepted(self) -> None:
        failed = SERVICE.validate_gate_summary(frozen_summary())
        self.assertEqual({row["name"] for row in failed}, set(EXPECTED_FAILED_RULES))

    def test_02_non_rejected_or_wrong_failed_rules_are_blocked(self) -> None:
        with self.assertRaises(OpportunityGateFailureDiagnosticError):
            SERVICE.validate_gate_summary(frozen_summary(status="inconclusive"))
        bad = frozen_summary()
        bad["acceptance"]["rules"][0]["value"] = 0.0
        with self.assertRaises(OpportunityGateFailureDiagnosticError):
            SERVICE.validate_gate_summary(bad)

    def test_03_date_level_gross_cost_net_identity_and_classification(self) -> None:
        result = SERVICE.build_date_level(self.performance, self.states)
        completed = result.loc[result["completed"]]
        self.assertLess(
            (
                completed["net_return_delta"]
                - (completed["gross_return_delta"] - completed["transaction_cost_delta"])
            ).abs().max(),
            1e-12,
        )
        self.assertGreater(result["beneficial_deleveraging"].sum(), 0)
        self.assertGreater(result["harmful_deleveraging"].sum(), 0)

    def test_04_avoided_loss_missed_upside_and_other_cases_are_separate(self) -> None:
        result = SERVICE.build_date_level(self.performance, self.states)
        beneficial = result.loc[result["beneficial_deleveraging"]]
        harmful = result.loc[result["harmful_deleveraging"]]
        self.assertTrue((beneficial["avoided_loss"] > 0).all())
        self.assertTrue((beneficial["missed_upside"] == 0).all())
        self.assertTrue((harmful["missed_upside"] > 0).all())
        self.assertTrue((harmful["avoided_loss"] == 0).all())
        neutral = self.performance.copy()
        neutral.loc[neutral.index[0], ["baseline_net_return", "gate_net_return"]] = [-0.01, -0.02]
        neutral.loc[neutral.index[0], ["baseline_gross_return", "gate_gross_return"]] = [-0.008, -0.0175]
        neutral_result = SERVICE.build_date_level(neutral, self.states)
        self.assertIn("both_nonpositive_other", set(neutral_result["deleveraging_classification"]))

    def test_05_pending_is_excluded_not_converted_to_zero(self) -> None:
        pending = self.performance.copy()
        pending.loc[pending.index[0], ["outcome_status", "baseline_net_return", "gate_net_return"]] = ["pending", None, None]
        result = SERVICE.build_date_level(pending, self.states)
        first = result.loc[result["top_k"].eq(20)].iloc[0]
        self.assertFalse(first["completed"])
        self.assertEqual(first["deleveraging_classification"], "pending_or_incomplete")
        empty_non_overlapping = result.iloc[0:0].assign(
            source_period=pd.Series(dtype="string")
        )
        period = SERVICE.build_period_summary(result, result.iloc[0:0], empty_non_overlapping)
        full = period.loc[(period["period"] == "full_history") & (period["top_k"] == 20)].iloc[0]
        self.assertEqual(full["pending_or_incomplete_count"], 1)

    def test_06_period_month_nonoverlap_and_weekly_scopes(self) -> None:
        daily = SERVICE.build_date_level(self.performance, self.states)
        weekly = SERVICE.build_date_level(self.performance.assign(selection_date=self.performance["prediction_date"], week_type="full_week"), self.states, source_date_column="selection_date")
        non_overlap = SERVICE.build_date_level(
            non_overlapping_frame(self.states).rename(columns={"period": "source_period"}),
            self.states,
            partition_columns=("source_period",),
        )
        periods = SERVICE.build_period_summary(daily, weekly, non_overlap)
        self.assertTrue({"pre_july", "2026_Q2", "diagnostic_july", "non_overlapping_5d", "weekly_full_week"}.issubset(set(periods["period"])))
        full_history_count = len(non_overlap.loc[
            non_overlap["source_period"].eq("full_history") & non_overlap["top_k"].eq(20)
        ])
        july_count = len(non_overlap.loc[
            non_overlap["source_period"].eq("diagnostic_july") & non_overlap["top_k"].eq(20)
        ])
        self.assertEqual(
            int(periods.loc[(periods["period"] == "non_overlapping_5d") & (periods["top_k"] == 20), "date_count"].iloc[0]),
            full_history_count,
        )
        self.assertEqual(
            int(periods.loc[(periods["period"] == "diagnostic_july_non_overlapping_5d") & (periods["top_k"] == 20), "date_count"].iloc[0]),
            july_count,
        )
        monthly = SERVICE.build_monthly_summary(daily)
        self.assertTrue({"2026-03", "2026-04", "2026-06", "2026-07"}.issubset(set(monthly["period"])))

    def test_07_full_reduced_cash_and_transitions_are_accounted_separately(self) -> None:
        daily = SERVICE.build_date_level(self.performance, self.states)
        states = SERVICE.build_state_summary(daily)
        transitions = SERVICE.build_transition_summary(daily)
        self.assertEqual(set(states["exposure_state"]), {"FULL", "REDUCED", "CASH"})
        self.assertIn("FULL -> REDUCED", set(transitions["transition"]))
        self.assertIn("no change", set(transitions["transition"]))
        self.assertIn("total_transaction_cost_delta", transitions.columns)
        self.assertIn("total_gross_return_delta", transitions.columns)

    def test_08_concentration_harmful_runs_and_rolling_are_deterministic(self) -> None:
        daily = SERVICE.build_date_level(self.performance, self.states)
        first = SERVICE.build_concentration_outputs(daily)
        second = SERVICE.build_concentration_outputs(daily)
        pd.testing.assert_frame_equal(first[0], second[0])
        self.assertIn("worst_negative_dates", set(first[0]["record_type"]))
        self.assertIn("rolling_net_delta", set(first[0]["record_type"]))
        self.assertIn("consecutive_prediction_date_count", first[1].columns)
        self.assertIn("pre_july", first[2])

    def test_09_flags_count_matrix_reason_codes_and_july_comparison(self) -> None:
        daily = SERVICE.build_date_level(self.performance, self.states)
        flags = SERVICE.build_flag_summary(daily, MAPPING)
        matrix = SERVICE.build_flag_count_matrix(daily)
        reasons = SERVICE.build_reason_code_summary(daily)
        comparison = SERVICE.build_july_comparison(daily, MAPPING)
        self.assertEqual(flags["flag"].nunique(), 7)
        self.assertIn("joint", set(matrix["record_type"]))
        self.assertIn("market_stress", set(reasons["reason_code_combination"]))
        self.assertIn("market_stress_only_reduced", set(comparison["comparison_group"]))

    def test_10_primary_conclusion_rules_are_frozen_and_allowed(self) -> None:
        daily = SERVICE.build_date_level(self.performance, self.states)
        non_overlap = SERVICE.build_date_level(
            non_overlapping_frame(self.states).rename(columns={"period": "source_period"}),
            self.states,
            partition_columns=("source_period",),
        )
        periods = SERVICE.build_period_summary(daily, daily, non_overlap)
        _, _, concentration = SERVICE.build_concentration_outputs(daily)
        conclusion = SERVICE.classify_primary_conclusion(
            period_summary=periods,
            concentration_metrics=concentration,
            state_summary=SERVICE.build_state_summary(daily),
            flag_summary=SERVICE.build_flag_summary(daily, MAPPING),
            july_comparison=SERVICE.build_july_comparison(daily, MAPPING),
        )
        self.assertIn(conclusion["primary_conclusion"], {
            "broad_over_deleveraging_supported", "concentrated_false_reductions_supported",
            "transition_cost_primary_supported", "opportunity_weakness_filter_not_effective",
            "july_specific_protection_not_generalizable", "mixed_failure_mechanism",
            "insufficient_evidence",
        })
        self.assertTrue(conclusion["future_hypothesis_is_not_v2_approval"])

    def test_11_missing_required_performance_columns_are_explicit(self) -> None:
        with self.assertRaises(OpportunityGateFailureDiagnosticError):
            SERVICE.build_date_level(self.performance.drop(columns=["gate_net_return"]), self.states)

    def test_12_state_mismatch_is_explicit(self) -> None:
        inconsistent = self.performance.copy()
        inconsistent.loc[inconsistent.index[0], "exposure_state"] = "CASH"
        with self.assertRaises(OpportunityGateFailureDiagnosticError):
            SERVICE.build_date_level(inconsistent, self.states)

    def test_13_existing_output_is_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "existing"
            output.mkdir()
            with self.assertRaises(FileExistsError):
                SERVICE.ensure_output_available(output)

    def test_14_spec_prohibits_training_rerun_threshold_change_and_v2(self) -> None:
        spec = SERVICE.diagnostic_spec()
        self.assertFalse(spec["prohibited_actions"]["training_performed"])
        self.assertFalse(spec["prohibited_actions"]["gate_rerun_performed"])
        self.assertFalse(spec["prohibited_actions"]["threshold_change_performed"])
        self.assertFalse(spec["prohibited_actions"]["v2_approved"])

    def test_15_module_does_not_train_or_rerun_gate(self) -> None:
        source = (PROJECT_ROOT / "src/ml/opportunity_gate_failure_diagnostics.py").read_text(encoding="utf-8")
        self.assertNotIn(".fit(", source)
        self.assertNotIn("OpportunityGateCounterfactual", source)
        self.assertNotIn("HistGradientBoostingClassifier", source)

    def test_16_protected_inputs_are_unchanged_by_synthetic_analysis(self) -> None:
        protected = {
            "dataset": PROJECT_ROOT / "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv",
            "baseline_oof": PROJECT_ROOT / "data/ml/evaluation/unified_oof_predictions.csv",
            "baseline_metadata": PROJECT_ROOT / "data/ml/evaluation/unified_model_evaluation_metadata.json",
            "baseline_summary": PROJECT_ROOT / "data/ml/evaluation/unified_model_evaluation_summary.json",
            "gate_summary": PROJECT_ROOT / "data/ml/exposure_research/opportunity_gate_v1/opportunity_gate_summary.json",
            "gate_non_overlapping": PROJECT_ROOT / "data/ml/exposure_research/opportunity_gate_v1/non_overlapping_5d_review.csv",
            "frozen_outcomes": PROJECT_ROOT / "data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_symbol_outcomes.csv",
            "frozen_manifest": PROJECT_ROOT / "data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_contract_manifest.json",
            "july_archive": PROJECT_ROOT / "data/research_state/july_2026_research_archive_manifest.json",
        }
        protected.update({
            f"gate_file_{path.name}": path
            for path in (PROJECT_ROOT / "data/ml/exposure_research/opportunity_gate_v1").rglob("*")
            if path.is_file()
        })
        before = {name: file_sha256(path) for name, path in protected.items()}
        SERVICE.build_date_level(self.performance, self.states)
        after = {name: file_sha256(path) for name, path in protected.items()}
        self.assertEqual(before, after)

    def test_17_records_are_json_serializable_and_deterministic(self) -> None:
        daily = SERVICE.build_date_level(self.performance, self.states)
        first = json.dumps(SERVICE.records(daily), sort_keys=True)
        second = json.dumps(SERVICE.records(daily), sort_keys=True)
        self.assertEqual(first, second)

    def test_18_non_overlapping_source_scopes_are_legal_partitions(self) -> None:
        source = non_overlapping_frame(self.states)
        result = SERVICE.build_date_level(
            source.rename(columns={"period": "source_period"}),
            self.states,
            partition_columns=("source_period",),
        )
        same_date_top_k = result.loc[
            result["prediction_date"].eq(pd.Timestamp("2026-07-01"))
            & result["top_k"].eq(20)
        ]
        self.assertEqual(set(same_date_top_k["source_period"]), {"full_history", "diagnostic_july"})
        self.assertEqual(len(same_date_top_k), 2)
        self.assertFalse(result.duplicated(["source_period", "prediction_date", "top_k"]).any())

    def test_19_non_overlapping_duplicate_within_source_scope_is_rejected(self) -> None:
        source = non_overlapping_frame(self.states)
        duplicate = source.loc[
            source["period"].eq("full_history") & source["top_k"].eq(20)
        ].iloc[[0]]
        source = pd.concat([source, duplicate], ignore_index=True)
        with self.assertRaisesRegex(
            OpportunityGateFailureDiagnosticError,
            "source_period/prediction_date/top_k",
        ):
            SERVICE.build_date_level(
                source.rename(columns={"period": "source_period"}),
                self.states,
                partition_columns=("source_period",),
            )

    def test_20_source_period_is_preserved_separately_from_date_diagnostic_period(self) -> None:
        result = SERVICE.build_date_level(
            non_overlapping_frame(self.states).rename(columns={"period": "source_period"}),
            self.states,
            partition_columns=("source_period",),
        )
        row = result.loc[
            result["prediction_date"].eq(pd.Timestamp("2026-07-01"))
            & result["top_k"].eq(20)
            & result["source_period"].eq("full_history")
        ].iloc[0]
        self.assertEqual(row["source_period"], "full_history")
        self.assertEqual(row["period"], "diagnostic_july")

    def test_21_non_overlapping_transitions_and_rolling_are_partitioned(self) -> None:
        states = self.states.copy()
        states.loc[states["prediction_date"].eq("2026-07-01"), ["exposure_state", "exposure"]] = ["CASH", 0.0]
        source = non_overlapping_frame(states).rename(columns={"period": "source_period"})
        result = SERVICE.build_date_level(
            source,
            states,
            partition_columns=("source_period",),
        )
        july_first = result.loc[
            result["source_period"].eq("diagnostic_july")
            & result["prediction_date"].eq(pd.Timestamp("2026-07-01"))
            & result["top_k"].eq(20)
        ].iloc[0]
        self.assertTrue(pd.isna(july_first["previous_exposure_state"]))
        self.assertEqual(july_first["state_transition"], "initial")
        self.assertEqual(
            july_first["rolling_5_prediction_date_net_return_delta"],
            july_first["net_return_delta"],
        )

    def test_22_non_overlapping_top10_and_top20_remain_independent(self) -> None:
        result = SERVICE.build_date_level(
            non_overlapping_frame(self.states).rename(columns={"period": "source_period"}),
            self.states,
            partition_columns=("source_period",),
        )
        grouped = result.groupby(["source_period", "top_k"])["prediction_date"].nunique()
        self.assertEqual(set(grouped.index.get_level_values("top_k")), {10, 20})
        self.assertTrue((grouped > 0).all())

    def test_23_duplicate_validation_is_not_masked_by_drop_duplicates(self) -> None:
        source = (PROJECT_ROOT / "src/ml/opportunity_gate_failure_diagnostics.py").read_text(encoding="utf-8")
        self.assertNotIn("drop_duplicates", source)

    def test_24_daily_and_weekly_keys_remain_unpartitioned(self) -> None:
        daily = SERVICE.build_date_level(self.performance, self.states)
        weekly = SERVICE.build_date_level(
            self.performance.assign(
                selection_date=self.performance["prediction_date"],
                week_type="full_week",
            ),
            self.states,
            source_date_column="selection_date",
        )
        self.assertFalse(daily.duplicated(["prediction_date", "top_k"]).any())
        self.assertFalse(weekly.duplicated(["prediction_date", "top_k"]).any())


if __name__ == "__main__":
    unittest.main()
