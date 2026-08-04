from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.baseline_failure_opportunity_diagnostics import CONTEXT_SOURCE_COLUMNS
from src.ml.opportunity_gate_counterfactual import (
    ACCEPTANCE_THRESHOLDS,
    CONCEPT_MAPPING,
    OpportunityGateConfig,
    OpportunityGateCounterfactual,
)
from src.ml.portfolio_cost import PortfolioCostConfig
from src.research.july_research_archive import verify_july_2026_research_archive


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTECTED_HASHES = {
    "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv":
        "33e0876431beb10cfc94d22f1f73c2ff79352aada28029f21dde9662083f550f",
    "data/ml/evaluation/unified_oof_predictions.csv":
        "ce6b1c3eb917a7d491c9260efed2d57d72d30f2130cf690dd5ffb7cc67f07575",
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_symbol_outcomes.csv":
        "c22ac862003741e00007a24e8dc1c68b56ef4c8fff9e3f566db93630b01ae99f",
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_contract_manifest.json":
        "9c9e18a1092b27daf6d61577af1032c1ecaa19ac63fa852259cf8893c28f0c06",
}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def context_frame(count: int = 65) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=count)
    values = np.arange(count, dtype=float)
    return pd.DataFrame({
        "prediction_date": dates.strftime("%Y-%m-%d"),
        "context_universe_return_10d": values / 1000.0,
        "context_breadth_up_ratio_5d": 0.3 + values / 1000.0,
        "context_market_drawdown_20d": -0.3 + values / 1000.0,
        "context_market_volatility_20d": 0.1 + values / 1000.0,
        "score_dispersion": 0.01 + values / 10000.0,
        "top20_top50_score_gap": 0.02 + values / 10000.0,
        "top20_rank_stability": 0.4 + values / 1000.0,
    })


def state_frame(dates: list[str], states: list[str]) -> pd.DataFrame:
    exposure = {"FULL": 1.0, "REDUCED": 0.5, "CASH": 0.0}
    return pd.DataFrame({
        "prediction_date": dates,
        "gate_eligible": [True] * len(dates),
        "exposure_state": states,
        "exposure": [exposure[value] for value in states],
        "reason_codes": ["synthetic"] * len(dates),
        "market_stress_count": [2 if value != "FULL" else 0 for value in states],
        "opportunity_weakness_count": [2 if value == "CASH" else 0 for value in states],
        "prior_date_count": [60 + index for index in range(len(dates))],
    })


def outcome_frame(
    dates: list[str],
    *,
    pending_dates: set[str] | None = None,
    unexecutable_symbols: set[str] | None = None,
) -> pd.DataFrame:
    pending_dates = pending_dates or set()
    unexecutable_symbols = unexecutable_symbols or set()
    rows = []
    for date in dates:
        for rank in range(1, 61):
            symbol = f"S{rank:03d}"
            pending = date in pending_dates
            executable = symbol not in unexecutable_symbols and not pending
            rows.append({
                "prediction_date": date,
                "symbol": symbol,
                "prediction_timing": "after_close",
                "horizon": 5,
                "rank": rank,
                "score": 1.0 - rank / 100.0,
                "outcome_status": "pending" if pending else "completed",
                "validated_rule_executable": executable,
                "gross_return": None if pending else 0.01 * (61 - rank) / 60.0,
                "entry_date": (pd.Timestamp(date) + pd.offsets.BDay(1)).date().isoformat(),
                "exit_date": (pd.Timestamp(date) + pd.offsets.BDay(5)).date().isoformat(),
            })
    return pd.DataFrame(rows)


def passing_periods() -> pd.DataFrame:
    rows = []
    for top_k in (20, 10):
        for period in (
            "full_history",
            "pre_july_history",
            "2026_Q2",
            "diagnostic_july",
            "diagnostic_july_non_overlapping_5d",
        ):
            row = {
                "period": period,
                "top_k": top_k,
                "gate_minus_baseline_avg_net_return": 0.0,
                "max_drawdown_improvement": 0.10,
                "positive_upside_capture_ratio": 1.0,
                "gate_eligible_coverage_after_warmup": 1.0,
                "cash_date_rate": 0.0,
                "state_switch_rate": 0.0,
            }
            if period == "diagnostic_july":
                row["gate_minus_baseline_avg_net_return"] = 0.03
            if period == "diagnostic_july_non_overlapping_5d":
                row["gate_minus_baseline_avg_net_return"] = 0.01
            rows.append(row)
    return pd.DataFrame(rows)


class OpportunityGateCounterfactualTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = OpportunityGateCounterfactual(
            OpportunityGateConfig(mode="full")
        )
        self.cost = PortfolioCostConfig(
            buy_commission_rate=0.001,
            sell_commission_rate=0.001,
            slippage_rate=0.002,
        )

    def test_01_thresholds_use_only_strictly_prior_dates(self) -> None:
        context = context_frame(62)
        expected = context.iloc[:60]["context_universe_return_10d"].quantile(0.10)
        context.loc[60, "context_universe_return_10d"] = -100.0
        context.loc[61, "context_universe_return_10d"] = -1000.0
        result = self.service.build_gate_states(context)
        row = result.iloc[60]
        self.assertAlmostEqual(
            row["context_universe_return_10d_prior_q10_threshold"], expected
        )
        self.assertEqual(row["threshold_source_max_date"], context.iloc[59]["prediction_date"])

    def test_02_warmup_is_ineligible_full(self) -> None:
        result = self.service.build_gate_states(context_frame(10))
        self.assertTrue(result["exposure_state"].eq("FULL").all())
        self.assertTrue(result["exposure"].eq(1.0).all())
        self.assertFalse(result["gate_eligible"].any())
        self.assertTrue(result["reason_codes"].str.contains("insufficient_prior_history").all())

    def test_03_seven_flags_and_cash_rule(self) -> None:
        context = context_frame(61)
        context.loc[60, [
            "context_universe_return_10d",
            "context_breadth_up_ratio_5d",
            "score_dispersion",
            "top20_top50_score_gap",
        ]] = -100.0
        row = self.service.build_gate_states(context).iloc[-1]
        self.assertTrue(row["gate_eligible"])
        self.assertGreaterEqual(row["market_stress_count"], 2)
        self.assertGreaterEqual(row["opportunity_weakness_count"], 2)
        self.assertEqual(row["exposure_state"], "CASH")
        self.assertEqual(row["exposure"], 0.0)
        for item in CONCEPT_MAPPING:
            self.assertIn(item["flag"], row.index)

    def test_04_reduced_and_full_rules(self) -> None:
        reduced = context_frame(61)
        reduced.loc[60, [
            "context_universe_return_10d", "context_breadth_up_ratio_5d"
        ]] = -100.0
        reduced_row = self.service.build_gate_states(reduced).iloc[-1]
        self.assertEqual(reduced_row["exposure_state"], "REDUCED")
        full = context_frame(61)
        full_row = self.service.build_gate_states(full).iloc[-1]
        self.assertEqual(full_row["exposure_state"], "FULL")

    def test_05_missing_context_does_not_trigger_gate(self) -> None:
        context = context_frame(61)
        context.loc[60, "score_dispersion"] = np.nan
        row = self.service.build_gate_states(context).iloc[-1]
        self.assertFalse(row["gate_eligible"])
        self.assertEqual(row["exposure_state"], "FULL")
        self.assertIn("missing_context:score_dispersion", row["reason_codes"])

    def test_06_mapping_uses_no_realized_or_future_field(self) -> None:
        mapping = self.service.field_mapping()
        serialized = json.dumps(mapping)
        self.assertNotIn("future_return", serialized)
        self.assertNotIn("realized_universe", serialized)
        report = self.service.validate_mapping_columns(
            {
                "return_10d", "breadth_up_ratio_5d",
                "market_hs300_max_drawdown_20d",
                "market_hs300_volatility_20d",
            },
            {"model_score", "rank", "symbol"},
        )
        self.assertTrue(report["mapping_valid"])

    def test_07_missing_concept_is_explicit(self) -> None:
        report = self.service.validate_mapping_columns(
            {"return_10d"}, {"model_score", "rank", "symbol"}
        )
        self.assertFalse(report["mapping_valid"])
        concepts = {item["concept"] for item in report["missing_concepts"]}
        self.assertIn("context_breadth_up_ratio_5d", concepts)
        self.assertTrue(report["missing_concepts"][0]["available_fields"])

    def test_08_equal_weights_exposure_and_cash(self) -> None:
        dates = ["2026-06-01", "2026-06-02", "2026-06-03"]
        result = self.service.evaluate_portfolio_sequence(
            outcome_frame(dates),
            state_frame(dates, ["FULL", "REDUCED", "CASH"]),
            top_k=20,
            cost_config=self.cost,
        )
        self.assertAlmostEqual(result.iloc[0]["gate_invested_weight"], 1.0)
        self.assertAlmostEqual(result.iloc[1]["gate_invested_weight"], 0.5)
        self.assertAlmostEqual(result.iloc[1]["gate_cash_weight"], 0.5)
        self.assertAlmostEqual(result.iloc[2]["gate_invested_weight"], 0.0)
        self.assertAlmostEqual(result.iloc[2]["gate_cash_weight"], 1.0)
        self.assertEqual(result["selection_rank_hash"].nunique(), 1)

    def test_09_no_replacement_cash_preserves_topk_denominator(self) -> None:
        dates = ["2026-06-01"]
        result = self.service.evaluate_portfolio_sequence(
            outcome_frame(dates, unexecutable_symbols={"S001", "S002"}),
            state_frame(dates, ["FULL"]),
            top_k=20,
            cost_config=self.cost,
        ).iloc[0]
        self.assertEqual(result["tradable_selected_count"], 18)
        self.assertAlmostEqual(result["baseline_invested_weight"], 0.9)
        self.assertAlmostEqual(result["baseline_cash_weight"], 0.1)

    def test_10_state_changes_enter_weighted_turnover(self) -> None:
        dates = ["2026-06-01", "2026-06-02", "2026-06-03"]
        result = self.service.evaluate_portfolio_sequence(
            outcome_frame(dates),
            state_frame(dates, ["FULL", "REDUCED", "CASH"]),
            top_k=20,
            cost_config=self.cost,
        )
        self.assertAlmostEqual(result.iloc[1]["gate_sell_turnover"], 0.5)
        self.assertAlmostEqual(result.iloc[2]["gate_sell_turnover"], 0.5)
        self.assertAlmostEqual(result.iloc[1]["baseline_total_turnover"], 0.0)

    def test_11_gross_net_cost_identity_and_cash_transition_cost(self) -> None:
        dates = ["2026-06-01", "2026-06-02"]
        result = self.service.evaluate_portfolio_sequence(
            outcome_frame(dates),
            state_frame(dates, ["FULL", "CASH"]),
            top_k=20,
            cost_config=self.cost,
        )
        for row in result.itertuples(index=False):
            self.assertAlmostEqual(
                row.gate_net_return,
                row.gate_gross_return - row.gate_total_transaction_cost,
            )
        self.assertEqual(result.iloc[1]["gate_gross_return"], 0.0)
        self.assertLess(result.iloc[1]["gate_net_return"], 0.0)

    def test_12_pending_is_not_zero_return(self) -> None:
        dates = ["2026-06-01", "2026-06-02"]
        result = self.service.evaluate_portfolio_sequence(
            outcome_frame(dates, pending_dates={dates[1]}),
            state_frame(dates, ["FULL", "CASH"]),
            top_k=20,
            cost_config=self.cost,
        ).iloc[1]
        self.assertEqual(result["outcome_status"], "pending")
        self.assertTrue(pd.isna(result["gate_gross_return"]))
        self.assertTrue(pd.isna(result["gate_net_return"]))

    def test_13_non_overlapping_dates_restart_at_period_position_zero(self) -> None:
        dates = pd.bdate_range("2026-07-01", periods=11).strftime("%Y-%m-%d").tolist()
        states = state_frame(dates, ["FULL"] * len(dates))
        scopes = self.service.period_scopes(dates)
        review = self.service.build_non_overlapping_review(
            outcome_frame(dates), states, self.cost, scopes
        )
        full = review.loc[
            review["period"].eq("full_history") & review["top_k"].eq(20)
        ]
        july = review.loc[
            review["period"].eq("diagnostic_july") & review["top_k"].eq(20)
        ]
        self.assertEqual(full["prediction_date"].tolist(), [dates[0], dates[5], dates[10]])
        self.assertEqual(july["prediction_date"].tolist(), [dates[0], dates[5], dates[10]])
        self.assertTrue(full["baseline_non_overlapping_drawdown"].notna().all())

    def test_14_acceptance_all_rules_and_full_eligibility(self) -> None:
        acceptance = self.service.evaluate_acceptance(
            passing_periods(),
            frozen_parity_passed=True,
            protected_inputs_unchanged=True,
        )
        self.assertEqual(acceptance["candidate_status"], "eligible_for_future_shadow")
        self.assertEqual(acceptance["failed_rule_count"], 0)
        self.assertTrue(all(item["passed"] for item in acceptance["rules"]))

    def test_15_each_acceptance_rule_can_block(self) -> None:
        cases = {
            ("full_history", 20, "gate_minus_baseline_avg_net_return"): -0.004,
            ("pre_july_history", 20, "gate_minus_baseline_avg_net_return"): -0.004,
            ("2026_Q2", 20, "gate_minus_baseline_avg_net_return"): -0.006,
            ("diagnostic_july", 20, "gate_minus_baseline_avg_net_return"): 0.019,
            ("diagnostic_july_non_overlapping_5d", 20, "gate_minus_baseline_avg_net_return"): 0.0,
            ("full_history", 20, "max_drawdown_improvement"): 0.019,
            ("diagnostic_july", 20, "max_drawdown_improvement"): 0.049,
            ("pre_july_history", 20, "positive_upside_capture_ratio"): 0.84,
            ("full_history", 20, "gate_eligible_coverage_after_warmup"): 0.94,
            ("pre_july_history", 20, "cash_date_rate"): 0.26,
            ("full_history", 20, "state_switch_rate"): 0.36,
            ("diagnostic_july", 10, "gate_minus_baseline_avg_net_return"): 0.0,
            ("pre_july_history", 10, "gate_minus_baseline_avg_net_return"): -0.006,
        }
        for key, bad_value in cases.items():
            with self.subTest(key=key):
                periods = passing_periods()
                mask = periods["period"].eq(key[0]) & periods["top_k"].eq(key[1])
                periods.loc[mask, key[2]] = bad_value
                result = self.service.evaluate_acceptance(
                    periods,
                    frozen_parity_passed=True,
                    protected_inputs_unchanged=True,
                )
                self.assertEqual(result["candidate_status"], "rejected")
        self.assertEqual(ACCEPTANCE_THRESHOLDS["diagnostic_july_avg_net_return_delta_min"], 0.020)

    def test_16_smoke_is_always_inconclusive_and_selects_mature_dates(self) -> None:
        smoke = OpportunityGateCounterfactual(
            OpportunityGateConfig(mode="smoke", smoke_date_count=3, overwrite=True)
        )
        dates = pd.bdate_range("2026-07-20", periods=6).strftime("%Y-%m-%d").tolist()
        outcomes = outcome_frame(dates, pending_dates=set(dates[-2:]))
        self.assertEqual(smoke.select_smoke_dates(outcomes), dates[1:4])
        result = smoke.evaluate_acceptance(
            passing_periods(),
            frozen_parity_passed=True,
            protected_inputs_unchanged=True,
        )
        self.assertEqual(result["candidate_status"], "inconclusive")
        self.assertFalse(result["eligibility_evaluated"])

    def test_17_same_inputs_are_deterministic(self) -> None:
        context = context_frame(65)
        first = self.service.build_gate_states(context)
        second = self.service.build_gate_states(context)
        pd.testing.assert_frame_equal(first, second)
        dates = ["2026-06-01", "2026-06-02"]
        first_portfolio = self.service.evaluate_portfolio_sequence(
            outcome_frame(dates), state_frame(dates, ["FULL", "REDUCED"]),
            top_k=20, cost_config=self.cost,
        )
        second_portfolio = self.service.evaluate_portfolio_sequence(
            outcome_frame(dates), state_frame(dates, ["FULL", "REDUCED"]),
            top_k=20, cost_config=self.cost,
        )
        pd.testing.assert_frame_equal(first_portfolio, second_portfolio)

    def test_18_no_training_call_and_frozen_boundaries(self) -> None:
        source = (PROJECT_ROOT / "src/ml/opportunity_gate_counterfactual.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn(".fit(", source)
        self.assertNotIn("LogisticRegression", source)
        self.assertNotIn("HistGradientBoostingClassifier", source)
        self.assertFalse(self.service.spec()["training_performed"])
        self.assertTrue(
            self.service.spec()["independent_post_20260731_validation_required"]
        )

    def test_19_protected_inputs_are_unchanged(self) -> None:
        for relative, expected in PROTECTED_HASHES.items():
            self.assertEqual(file_hash(PROJECT_ROOT / relative), expected)
        self.assertTrue(verify_july_2026_research_archive()["archive_ready"])

    def test_20_config_hash_is_stable(self) -> None:
        payload = {
            "config": self.service.config.__dict__,
            "spec": self.service.spec(),
            "acceptance": self.service.acceptance_spec(),
        }
        self.assertEqual(
            self.service._canonical_hash(payload),
            self.service._canonical_hash(payload),
        )

    def test_21_weekly_uses_aligned_five_day_rows_and_valid_equity(self) -> None:
        dates = pd.bdate_range("2026-05-04", periods=15).strftime("%Y-%m-%d").tolist()
        states = state_frame(dates, ["FULL"] * 10 + ["REDUCED"] * 5)
        result = self.service.build_weekly(
            outcome_frame(dates), states, self.cost
        )
        top20 = result.loc[result["top_k"].eq(20)]
        self.assertTrue(top20["week_type"].eq("full_week").all())
        self.assertTrue(top20["entry_date"].notna().all())
        self.assertTrue(top20["exit_date"].notna().all())
        self.assertTrue(top20["gate_equity"].notna().all())

    def test_22_prediction_time_context_reuses_diagnostic_contract(self) -> None:
        dates = ["2026-06-01", "2026-06-02"]
        baseline_rows = []
        dataset_rows = []
        for date in dates:
            for rank in range(1, 61):
                symbol = f"S{rank:03d}"
                baseline_rows.append({
                    "prediction_date": date,
                    "feature_anchor_date": date,
                    "symbol": symbol,
                    "prediction_timing": "after_close",
                    "model_score": 1.0 - rank / 100.0,
                    "rank": rank,
                    "future_return_5d": rank / 1000.0,
                })
                row = {"as_of_date": date, "symbol": symbol}
                row.update({column: rank / 1000.0 for column in CONTEXT_SOURCE_COLUMNS})
                dataset_rows.append(row)
        context = self.service.context_service.build_prediction_time_daily_context(
            dataset=pd.DataFrame(dataset_rows),
            baseline=pd.DataFrame(baseline_rows),
        )
        self.assertEqual(len(context), 2)
        self.assertIn("context_universe_return_10d", context.columns)
        self.assertIn("top20_rank_stability", context.columns)
        self.assertNotIn("realized_universe_return_5d", context.columns)
        self.assertNotIn("future_return_5d", context.columns)


if __name__ == "__main__":
    unittest.main()
