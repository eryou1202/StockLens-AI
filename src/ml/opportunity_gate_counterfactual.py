from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.ml.baseline_failure_opportunity_diagnostics import (
    BaselineFailureOpportunityDiagnostics,
)
from src.ml.executable_outcome_reconciliation import build_evaluator_from_metadata
from src.ml.portfolio_cost import (
    PortfolioCostConfig,
    weighted_portfolio_rebalance_cost,
)
from src.ml.shadow_manifest import atomic_write_csv, atomic_write_json, file_sha256


GATE_VERSION = "opportunity_sufficiency_gate_counterfactual_v1"
DEFAULT_SMOKE_OUTPUT = Path(
    "data/ml/exposure_research/opportunity_gate_v1_smoke"
)
DEFAULT_FULL_OUTPUT = Path("data/ml/exposure_research/opportunity_gate_v1")
PRIMARY_HORIZON = 5
TOP_K_VALUES = (20, 10)
PRE_JULY_END = "2026-06-30"
DIAGNOSTIC_JULY_START = "2026-07-01"
DIAGNOSTIC_JULY_END = "2026-07-24"
ALLOWED_STATUSES = (
    "rejected",
    "inconclusive",
    "eligible_for_future_shadow",
)

CONCEPT_MAPPING: tuple[dict[str, Any], ...] = (
    {
        "concept": "context_universe_return_10d",
        "input_column": "return_10d",
        "derived_field": "context_universe_return_10d",
        "source": "Dataset prediction-date cross-section median",
        "group": "market_stress",
        "quantile": 0.10,
        "comparison": "le",
        "flag": "universe_return_10d_stress_flag",
    },
    {
        "concept": "context_breadth_up_ratio_5d",
        "input_column": "breadth_up_ratio_5d",
        "derived_field": "context_breadth_up_ratio_5d",
        "source": "Dataset prediction-date context",
        "group": "market_stress",
        "quantile": 0.20,
        "comparison": "le",
        "flag": "breadth_up_ratio_5d_stress_flag",
    },
    {
        "concept": "context_market_drawdown_20d",
        "input_column": "market_hs300_max_drawdown_20d",
        "derived_field": "context_market_drawdown_20d",
        "source": "Dataset HS300 point-in-time context",
        "group": "market_stress",
        "quantile": 0.10,
        "comparison": "le",
        "flag": "market_drawdown_20d_stress_flag",
    },
    {
        "concept": "context_market_volatility_20d",
        "input_column": "market_hs300_volatility_20d",
        "derived_field": "context_market_volatility_20d",
        "source": "Dataset HS300 point-in-time context",
        "group": "market_stress",
        "quantile": 0.90,
        "comparison": "ge",
        "flag": "market_volatility_20d_stress_flag",
    },
    {
        "concept": "score_dispersion",
        "input_column": "model_score",
        "derived_field": "score_dispersion",
        "source": "Baseline OOF same-date population standard deviation",
        "group": "opportunity_weakness",
        "quantile": 0.20,
        "comparison": "le",
        "flag": "score_dispersion_weak_flag",
    },
    {
        "concept": "top20_top50_score_gap",
        "input_column": "model_score+rank",
        "derived_field": "top20_top50_score_gap",
        "source": "Baseline OOF Top20 mean score minus ranks 21-50 mean score",
        "group": "opportunity_weakness",
        "quantile": 0.20,
        "comparison": "le",
        "flag": "top20_top50_score_gap_weak_flag",
    },
    {
        "concept": "top20_rank_stability",
        "input_column": "symbol+rank",
        "derived_field": "top20_rank_stability",
        "source": "Baseline OOF consecutive-date Top20 Jaccard",
        "group": "opportunity_weakness",
        "quantile": 0.20,
        "comparison": "le",
        "flag": "top20_rank_stability_weak_flag",
    },
)

ACCEPTANCE_THRESHOLDS = {
    "full_history_avg_net_return_delta_min": -0.003,
    "pre_july_avg_net_return_delta_min": -0.003,
    "q2_avg_net_return_delta_min": -0.005,
    "diagnostic_july_avg_net_return_delta_min": 0.020,
    "diagnostic_july_non_overlapping_delta_min_exclusive": 0.0,
    "full_history_max_drawdown_improvement_min": 0.020,
    "diagnostic_july_max_drawdown_improvement_min": 0.050,
    "pre_july_positive_upside_capture_ratio_min": 0.85,
    "gate_eligible_coverage_after_warmup_min": 0.95,
    "pre_july_cash_state_rate_max": 0.25,
    "full_history_state_switch_rate_max": 0.35,
    "top10_diagnostic_july_avg_net_return_delta_min_exclusive": 0.0,
    "top10_pre_july_avg_net_return_delta_min": -0.005,
}


@dataclass(frozen=True)
class OpportunityGateConfig:
    mode: str = "smoke"
    smoke_date_count: int = 3
    min_prior_dates: int = 60
    primary_horizon: int = PRIMARY_HORIZON
    overwrite: bool = False

    def validate(self) -> None:
        if self.mode not in {"smoke", "full"}:
            raise ValueError("mode must be smoke or full")
        if self.smoke_date_count <= 0:
            raise ValueError("smoke_date_count must be positive")
        if self.min_prior_dates != 60:
            raise ValueError("Opportunity Gate v1 freezes min_prior_dates at 60")
        if self.primary_horizon != PRIMARY_HORIZON:
            raise ValueError("Opportunity Gate v1 is frozen to the 5D horizon")
        if self.mode == "full" and self.overwrite:
            raise ValueError("--overwrite is allowed only in smoke mode")


class OpportunityGateCounterfactual:
    OUTPUT_NAMES = {
        "spec": "opportunity_gate_spec.json",
        "acceptance_spec": "acceptance_spec.json",
        "config_hash": "config_hash.json",
        "input_contract": "input_contract.json",
        "states": "gate_daily_states.csv",
        "by_date": "baseline_vs_gate_by_date.csv",
        "by_week": "baseline_vs_gate_by_week.csv",
        "by_period": "baseline_vs_gate_by_period.csv",
        "non_overlapping": "non_overlapping_5d_review.csv",
        "top10": "top10_sensitivity.csv",
        "threshold_audit": "training_or_threshold_audit.csv",
        "summary": "opportunity_gate_summary.json",
        "metadata": "opportunity_gate_metadata.json",
    }

    def __init__(self, config: OpportunityGateConfig | None = None) -> None:
        self.config = config or OpportunityGateConfig()
        self.config.validate()
        self.context_service = BaselineFailureOpportunityDiagnostics()

    @staticmethod
    def field_mapping() -> list[dict[str, Any]]:
        return [dict(item) for item in CONCEPT_MAPPING]

    @classmethod
    def validate_mapping_columns(
        cls,
        dataset_columns: Iterable[str],
        oof_columns: Iterable[str],
    ) -> dict[str, Any]:
        dataset = set(dataset_columns)
        oof = set(oof_columns)
        missing: list[dict[str, Any]] = []
        for item in CONCEPT_MAPPING:
            raw = str(item["input_column"])
            required = raw.split("+")
            available = oof if item["concept"] in {
                "score_dispersion",
                "top20_top50_score_gap",
                "top20_rank_stability",
            } else dataset
            absent = [column for column in required if column not in available]
            if absent:
                missing.append({
                    "concept": item["concept"],
                    "missing_input_columns": absent,
                    "available_fields": sorted(available),
                })
        return {
            "mapping_valid": not missing,
            "mapping": cls.field_mapping(),
            "missing_concepts": missing,
            "prohibited_realized_or_future_fields_used": False,
        }

    def spec(self) -> dict[str, Any]:
        return {
            "version": GATE_VERSION,
            "research_type": "read_only_exposure_counterfactual",
            "baseline_ranking_unchanged": True,
            "primary_top_k": 20,
            "sensitivity_top_k": 10,
            "internal_stock_weighting": "equal_weight",
            "portfolio_policy": "no_replacement_cash",
            "cash_return": 0.0,
            "exposure_states": {"FULL": 1.0, "REDUCED": 0.5, "CASH": 0.0},
            "min_prior_dates": self.config.min_prior_dates,
            "threshold_contract": (
                "expanding quantiles from strictly prior prediction dates only"
            ),
            "field_mapping": self.field_mapping(),
            "state_rule": {
                "CASH": "market_stress_count >= 2 and opportunity_weakness_count >= 2",
                "REDUCED": "market_stress_count >= 2 or opportunity_weakness_count >= 2",
                "FULL": "otherwise, including ineligible dates",
            },
            "prohibited_gate_inputs": [
                "realized_universe_return_5d",
                "future_return_*",
                "future Top20 return",
                "future excess",
                "post-hoc failure classifications",
            ],
            "training_performed": False,
            "parameter_search_performed": False,
            "july_is_design_and_diagnostic_period": True,
            "independent_post_20260731_validation_required": True,
        }

    @staticmethod
    def acceptance_spec() -> dict[str, Any]:
        return {
            "allowed_statuses": list(ALLOWED_STATUSES),
            "all_rules_must_pass": True,
            "thresholds": dict(ACCEPTANCE_THRESHOLDS),
            "eligible_meaning": "eligible_for_future_research_shadow_only",
            "independent_post_20260731_validation_required": True,
            "production_change_allowed": False,
        }

    @staticmethod
    def _canonical_hash(payload: Mapping[str, Any]) -> str:
        encoded = json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def build_gate_states(self, daily_context: pd.DataFrame) -> pd.DataFrame:
        required = {"prediction_date", *(item["derived_field"] for item in CONCEPT_MAPPING)}
        missing = sorted(required.difference(daily_context.columns))
        if missing:
            raise ValueError(
                "prediction-time Gate context is missing required fields: "
                + ", ".join(missing)
            )
        work = daily_context.copy()
        work["prediction_date"] = pd.to_datetime(
            work["prediction_date"], errors="raise"
        ).dt.normalize()
        if work["prediction_date"].duplicated().any():
            raise ValueError("Gate context contains duplicate prediction dates")
        work = work.sort_values("prediction_date", kind="stable").reset_index(drop=True)
        rows: list[dict[str, Any]] = []
        for index, current in work.iterrows():
            prior = work.iloc[:index]
            row: dict[str, Any] = {
                "prediction_date": current["prediction_date"].date().isoformat(),
                "prior_date_count": int(len(prior)),
                "threshold_source_max_date": (
                    None
                    if prior.empty
                    else prior["prediction_date"].max().date().isoformat()
                ),
            }
            missing_current: list[str] = []
            missing_threshold: list[str] = []
            for item in CONCEPT_MAPPING:
                field = str(item["derived_field"])
                value = pd.to_numeric(pd.Series([current[field]]), errors="coerce").iloc[0]
                prior_values = pd.to_numeric(prior[field], errors="coerce").dropna()
                threshold = (
                    None
                    if len(prior_values) < self.config.min_prior_dates
                    else float(prior_values.quantile(float(item["quantile"])))
                )
                threshold_name = (
                    f"{field}_prior_q{int(round(float(item['quantile']) * 100)):02d}_threshold"
                )
                row[field] = None if pd.isna(value) else float(value)
                row[threshold_name] = threshold
                row[f"{field}_prior_valid_date_count"] = int(len(prior_values))
                if pd.isna(value):
                    missing_current.append(field)
                    row[str(item["flag"])] = False
                elif threshold is None:
                    missing_threshold.append(field)
                    row[str(item["flag"])] = False
                elif item["comparison"] == "le":
                    row[str(item["flag"])] = bool(float(value) <= threshold)
                else:
                    row[str(item["flag"])] = bool(float(value) >= threshold)
            enough_history = index >= self.config.min_prior_dates
            gate_eligible = bool(
                enough_history and not missing_current and not missing_threshold
            )
            market_flags = [
                str(item["flag"])
                for item in CONCEPT_MAPPING
                if item["group"] == "market_stress"
            ]
            opportunity_flags = [
                str(item["flag"])
                for item in CONCEPT_MAPPING
                if item["group"] == "opportunity_weakness"
            ]
            market_count = int(sum(bool(row[name]) for name in market_flags))
            opportunity_count = int(
                sum(bool(row[name]) for name in opportunity_flags)
            )
            reasons: list[str] = []
            if not enough_history:
                state, exposure = "FULL", 1.0
                reasons.append("insufficient_prior_history")
            elif missing_current or missing_threshold:
                state, exposure = "FULL", 1.0
                reasons.extend(
                    f"missing_context:{field}" for field in missing_current
                )
                reasons.extend(
                    f"insufficient_metric_history:{field}"
                    for field in missing_threshold
                )
            elif market_count >= 2 and opportunity_count >= 2:
                state, exposure = "CASH", 0.0
                reasons.extend(["market_stress", "opportunity_weakness"])
            elif market_count >= 2 or opportunity_count >= 2:
                state, exposure = "REDUCED", 0.5
                if market_count >= 2:
                    reasons.append("market_stress")
                if opportunity_count >= 2:
                    reasons.append("opportunity_weakness")
            else:
                state, exposure = "FULL", 1.0
                reasons.append("no_gate_trigger")
            row.update({
                "market_stress_count": market_count,
                "opportunity_weakness_count": opportunity_count,
                "gate_eligible": gate_eligible,
                "exposure_state": state,
                "exposure": exposure,
                "reason_codes": "|".join(reasons),
            })
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def _bool_series(values: pd.Series) -> pd.Series:
        return BaselineFailureOpportunityDiagnostics.bool_series(values)

    @staticmethod
    def _empty_costs() -> dict[str, None]:
        return {
            "buy_turnover": None,
            "sell_turnover": None,
            "total_turnover": None,
            "buy_cost": None,
            "sell_cost": None,
            "slippage_cost": None,
            "total_transaction_cost": None,
        }

    def evaluate_portfolio_sequence(
        self,
        outcomes: pd.DataFrame,
        states: pd.DataFrame,
        *,
        top_k: int,
        cost_config: PortfolioCostConfig,
        selected_dates: Sequence[str] | None = None,
        sequence_name: str = "daily",
    ) -> pd.DataFrame:
        required = {
            "prediction_date",
            "symbol",
            "horizon",
            "rank",
            "score",
            "outcome_status",
            "validated_rule_executable",
            "gross_return",
        }
        missing = sorted(required.difference(outcomes.columns))
        if missing:
            raise ValueError("Frozen Outcomes missing Gate fields: " + ", ".join(missing))
        if top_k not in TOP_K_VALUES:
            raise ValueError("Opportunity Gate v1 supports only Top20 and Top10")
        source = outcomes.copy()
        source["prediction_date"] = pd.to_datetime(
            source["prediction_date"], errors="raise"
        ).dt.normalize().dt.strftime("%Y-%m-%d")
        source["horizon"] = pd.to_numeric(source["horizon"], errors="raise")
        source = source.loc[source["horizon"].eq(self.config.primary_horizon)]
        state_rows = states.copy()
        state_rows["prediction_date"] = pd.to_datetime(
            state_rows["prediction_date"], errors="raise"
        ).dt.normalize().dt.strftime("%Y-%m-%d")
        if selected_dates is None:
            dates = state_rows["prediction_date"].tolist()
        else:
            dates = sorted({pd.Timestamp(value).date().isoformat() for value in selected_dates})
            state_rows = state_rows.loc[state_rows["prediction_date"].isin(dates)]
        state_map = state_rows.set_index("prediction_date").to_dict(orient="index")
        previous_weights: dict[str, dict[str, float] | None] = {
            "baseline": None,
            "gate": None,
        }
        previous_state: str | None = None
        rows: list[dict[str, Any]] = []
        for date in dates:
            if date not in state_map:
                raise ValueError(f"Gate state missing prediction date: {date}")
            group = source.loc[source["prediction_date"].eq(date)].copy()
            if group.empty:
                raise ValueError(f"Frozen Outcomes missing prediction date: {date}")
            group["rank"] = pd.to_numeric(group["rank"], errors="raise")
            group = group.sort_values(["rank", "symbol"], kind="stable")
            mature = bool(group["outcome_status"].astype(str).ne("pending").any())
            selected = group.loc[group["rank"].le(top_k)].copy()
            valid = (
                selected["outcome_status"].astype(str).eq("completed")
                & self._bool_series(selected["validated_rule_executable"])
                & pd.to_numeric(selected["gross_return"], errors="coerce").notna()
            )
            executable = selected.loc[valid].copy()
            outside = group.loc[group["rank"].gt(50)].copy()
            outside_valid = (
                outside["outcome_status"].astype(str).eq("completed")
                & self._bool_series(outside["validated_rule_executable"])
                & pd.to_numeric(outside["gross_return"], errors="coerce").notna()
            )
            outside_return = (
                None
                if not mature or outside.empty
                else float(
                    pd.to_numeric(
                        outside.loc[outside_valid, "gross_return"], errors="coerce"
                    ).fillna(0.0).sum()
                    / len(outside)
                )
            )
            state = state_map[date]
            row: dict[str, Any] = {
                "prediction_date": date,
                "horizon": self.config.primary_horizon,
                "top_k": top_k,
                "sequence_name": sequence_name,
                "outcome_status": "completed" if mature else "pending",
                "gate_eligible": bool(state["gate_eligible"]),
                "exposure_state": str(state["exposure_state"]),
                "exposure": float(state["exposure"]),
                "reason_codes": str(state["reason_codes"]),
                "market_stress_count": int(state["market_stress_count"]),
                "opportunity_weakness_count": int(
                    state["opportunity_weakness_count"]
                ),
                "state_switch": bool(
                    previous_state is not None
                    and previous_state != str(state["exposure_state"])
                ),
                "tradable_selected_count": int(len(executable)),
                "planned_position_count": top_k,
                "outside_top50_return": outside_return,
                "selection_rank_hash": self._canonical_hash({
                    "symbols": selected["symbol"].astype(str).tolist(),
                    "ranks": selected["rank"].astype(int).tolist(),
                }),
            }
            previous_state = str(state["exposure_state"])
            gross_values = pd.to_numeric(executable["gross_return"], errors="coerce")
            for policy, exposure in (
                ("baseline", 1.0),
                ("gate", float(state["exposure"])),
            ):
                target_weights = {
                    str(symbol): float(exposure / top_k)
                    for symbol in executable["symbol"].astype(str)
                    if exposure > 0
                }
                if mature:
                    costs = weighted_portfolio_rebalance_cost(
                        previous_weights[policy], target_weights, cost_config
                    )
                    previous_weights[policy] = target_weights
                    gross = float(
                        sum(
                            target_weights.get(str(symbol), 0.0) * float(value)
                            for symbol, value in zip(
                                executable["symbol"].astype(str), gross_values
                            )
                        )
                    )
                    net = gross - float(costs["total_transaction_cost"])
                else:
                    costs = self._empty_costs()
                    gross = None
                    net = None
                invested_weight = float(sum(target_weights.values()))
                row.update({
                    f"{policy}_gross_return": gross,
                    f"{policy}_net_return": net,
                    f"{policy}_gross_excess_vs_outside": self._difference(
                        gross, outside_return
                    ),
                    f"{policy}_net_excess_vs_outside": self._difference(
                        net, outside_return
                    ),
                    f"{policy}_executed_position_count": (
                        int(len(target_weights)) if mature else 0
                    ),
                    f"{policy}_invested_weight": invested_weight,
                    f"{policy}_cash_weight": float(1.0 - invested_weight),
                })
                for name, value in costs.items():
                    row[f"{policy}_{name}"] = value
            if mature:
                baseline_net = float(row["baseline_net_return"])
                gate_net = float(row["gate_net_return"])
                row["gate_minus_baseline_net_return"] = gate_net - baseline_net
                row["baseline_minus_gate_net_return"] = baseline_net - gate_net
                row["avoided_loss"] = (
                    max(gate_net - baseline_net, 0.0) if baseline_net < 0 else 0.0
                )
                row["missed_upside"] = (
                    max(baseline_net - gate_net, 0.0) if baseline_net > 0 else 0.0
                )
            else:
                row.update({
                    "gate_minus_baseline_net_return": None,
                    "baseline_minus_gate_net_return": None,
                    "avoided_loss": None,
                    "missed_upside": None,
                })
            rows.append(row)
        return pd.DataFrame(rows)

    def select_smoke_dates(self, outcomes: pd.DataFrame) -> list[str]:
        source = outcomes.copy()
        source["prediction_date"] = pd.to_datetime(
            source["prediction_date"], errors="raise"
        ).dt.normalize().dt.strftime("%Y-%m-%d")
        horizon = pd.to_numeric(source["horizon"], errors="coerce")
        completed = (
            horizon.eq(self.config.primary_horizon)
            & source["outcome_status"].astype(str).eq("completed")
            & self._bool_series(source["validated_rule_executable"])
            & pd.to_numeric(source["gross_return"], errors="coerce").notna()
        )
        dates = sorted(source.loc[completed, "prediction_date"].unique().tolist())
        if len(dates) < self.config.smoke_date_count:
            raise ValueError(
                "not enough mature validated 5D Outcome dates for smoke"
            )
        return dates[-self.config.smoke_date_count :]

    @staticmethod
    def period_scopes(dates: Sequence[str]) -> dict[str, list[str]]:
        ordered = pd.DatetimeIndex(pd.to_datetime(list(dates))).drop_duplicates().sort_values()
        return {
            "full_history": ordered.strftime("%Y-%m-%d").tolist(),
            "pre_july_history": ordered[ordered <= PRE_JULY_END].strftime("%Y-%m-%d").tolist(),
            "2026_Q1": ordered[(ordered >= "2026-01-01") & (ordered <= "2026-03-31")].strftime("%Y-%m-%d").tolist(),
            "2026_Q2": ordered[(ordered >= "2026-04-01") & (ordered <= "2026-06-30")].strftime("%Y-%m-%d").tolist(),
            "diagnostic_july": ordered[(ordered >= DIAGNOSTIC_JULY_START) & (ordered <= DIAGNOSTIC_JULY_END)].strftime("%Y-%m-%d").tolist(),
            "last20": ordered[-20:].strftime("%Y-%m-%d").tolist(),
            "last40": ordered[-40:].strftime("%Y-%m-%d").tolist(),
            "last60": ordered[-60:].strftime("%Y-%m-%d").tolist(),
        }

    @staticmethod
    def mature_dates(outcomes: pd.DataFrame, allowed_dates: Sequence[str]) -> list[str]:
        work = outcomes.copy()
        work["prediction_date"] = pd.to_datetime(
            work["prediction_date"], errors="raise"
        ).dt.normalize().dt.strftime("%Y-%m-%d")
        horizon = pd.to_numeric(work["horizon"], errors="coerce")
        allowed = set(allowed_dates)
        work = work.loc[horizon.eq(PRIMARY_HORIZON) & work["prediction_date"].isin(allowed)]
        dates = []
        for date, group in work.groupby("prediction_date", sort=True):
            if group["outcome_status"].astype(str).ne("pending").any():
                dates.append(str(date))
        return dates

    def build_non_overlapping_review(
        self,
        outcomes: pd.DataFrame,
        states: pd.DataFrame,
        cost_config: PortfolioCostConfig,
        scopes: Mapping[str, Sequence[str]],
    ) -> pd.DataFrame:
        rows: list[pd.DataFrame] = []
        for period, period_dates in scopes.items():
            selected = self.mature_dates(outcomes, period_dates)[::5]
            for top_k in TOP_K_VALUES:
                if not selected:
                    continue
                result = self.evaluate_portfolio_sequence(
                    outcomes,
                    states,
                    top_k=top_k,
                    cost_config=cost_config,
                    selected_dates=selected,
                    sequence_name=f"{period}_non_overlapping_5d",
                )
                result.insert(0, "period", period)
                for policy in ("baseline", "gate"):
                    equity = 1.0
                    peak = 1.0
                    equities: list[float | None] = []
                    drawdowns: list[float | None] = []
                    for value in pd.to_numeric(
                        result[f"{policy}_net_return"], errors="coerce"
                    ):
                        if pd.isna(value):
                            equities.append(None)
                            drawdowns.append(None)
                            continue
                        equity *= 1.0 + float(value)
                        peak = max(peak, equity)
                        equities.append(equity)
                        drawdowns.append(equity / peak - 1.0)
                    result[f"{policy}_non_overlapping_equity"] = equities
                    result[f"{policy}_non_overlapping_drawdown"] = drawdowns
                result["selected_position"] = np.arange(len(result)) * 5
                rows.append(result)
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    def build_weekly(
        self,
        outcomes: pd.DataFrame,
        states: pd.DataFrame,
        cost_config: PortfolioCostConfig,
    ) -> pd.DataFrame:
        dates = pd.to_datetime(states["prediction_date"], errors="raise").dt.normalize()
        dated = pd.DataFrame({"prediction_date": dates})
        dated["week"] = dated["prediction_date"].dt.to_period("W-SUN")
        selected = (
            dated.groupby("week", sort=True)["prediction_date"]
            .max().dt.strftime("%Y-%m-%d").tolist()
        )
        rows: list[pd.DataFrame] = []
        for top_k in TOP_K_VALUES:
            result = self.evaluate_portfolio_sequence(
                outcomes,
                states,
                top_k=top_k,
                cost_config=cost_config,
                selected_dates=selected,
                sequence_name="weekly_full_week",
            )
            result.insert(0, "selection_date", result["prediction_date"])
            result["week_end_date"] = result["prediction_date"]
            entry_by_date: dict[str, str | None] = {}
            exit_by_date: dict[str, str | None] = {}
            source = outcomes.loc[
                pd.to_numeric(outcomes["horizon"], errors="coerce").eq(
                    self.config.primary_horizon
                )
            ].copy()
            source["prediction_date"] = pd.to_datetime(
                source["prediction_date"], errors="raise"
            ).dt.normalize().dt.strftime("%Y-%m-%d")
            for date, group in source.loc[
                source["prediction_date"].isin(selected)
            ].groupby("prediction_date", sort=True):
                entry_dates = sorted(
                    group.get("entry_date", pd.Series(dtype=str))
                    .dropna().astype(str).unique().tolist()
                )
                exit_dates = sorted(
                    group.get("exit_date", pd.Series(dtype=str))
                    .dropna().astype(str).unique().tolist()
                )
                if len(entry_dates) > 1 or len(exit_dates) > 1:
                    raise ValueError("weekly executable entry/exit dates are not aligned")
                entry_by_date[str(date)] = entry_dates[0] if entry_dates else None
                exit_by_date[str(date)] = exit_dates[0] if exit_dates else None
            result["entry_date"] = result["prediction_date"].map(entry_by_date)
            result["exit_date"] = result["prediction_date"].map(exit_by_date)
            result["week_type"] = np.where(
                result["outcome_status"].eq("completed")
                & result["entry_date"].notna()
                & result["exit_date"].notna(),
                "full_week",
                "incomplete",
            )
            for policy in ("baseline", "gate"):
                equity = 1.0
                peak = 1.0
                equities: list[float | None] = []
                drawdowns: list[float | None] = []
                for value in pd.to_numeric(result[f"{policy}_net_return"], errors="coerce"):
                    if pd.isna(value):
                        equities.append(None)
                        drawdowns.append(None)
                    else:
                        equity *= 1.0 + float(value)
                        peak = max(peak, equity)
                        equities.append(equity)
                        drawdowns.append(equity / peak - 1.0)
                result[f"{policy}_equity"] = equities
                result[f"{policy}_drawdown"] = drawdowns
            rows.append(result)
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    def aggregate_periods(
        self,
        daily: pd.DataFrame,
        states: pd.DataFrame,
        non_overlapping: pd.DataFrame,
        weekly: pd.DataFrame,
        scopes: Mapping[str, Sequence[str]],
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for period, dates in scopes.items():
            for top_k in TOP_K_VALUES:
                part = daily.loc[
                    daily["top_k"].eq(top_k)
                    & daily["prediction_date"].astype(str).isin(set(dates))
                ]
                cohort = non_overlapping.loc[
                    non_overlapping.get("period", pd.Series(dtype=str)).eq(period)
                    & non_overlapping.get("top_k", pd.Series(dtype=float)).eq(top_k)
                ]
                state_part = states.loc[
                    states["prediction_date"].astype(str).isin(set(dates))
                ]
                rows.append(
                    self._period_record(period, top_k, part, state_part, cohort)
                )
        for period in ("non_overlapping_5d", "diagnostic_july_non_overlapping_5d"):
            source_period = (
                "full_history" if period == "non_overlapping_5d" else "diagnostic_july"
            )
            for top_k in TOP_K_VALUES:
                cohort = non_overlapping.loc[
                    non_overlapping.get("period", pd.Series(dtype=str)).eq(source_period)
                    & non_overlapping.get("top_k", pd.Series(dtype=float)).eq(top_k)
                ]
                state_part = states.loc[
                    states["prediction_date"].astype(str).isin(
                        set(cohort.get("prediction_date", pd.Series(dtype=str)).astype(str))
                    )
                ]
                rows.append(
                    self._period_record(period, top_k, cohort, state_part, cohort)
                )
        for top_k in TOP_K_VALUES:
            part = weekly.loc[
                weekly.get("top_k", pd.Series(dtype=float)).eq(top_k)
                & weekly.get("week_type", pd.Series(dtype=str)).eq("full_week")
            ]
            state_part = states.loc[
                states["prediction_date"].astype(str).isin(
                    set(part.get("prediction_date", pd.Series(dtype=str)).astype(str))
                )
            ]
            rows.append(
                self._period_record(
                    "weekly_full_week", top_k, part, state_part, part,
                    equity_suffix="equity", drawdown_suffix="drawdown",
                )
            )
        return pd.DataFrame(rows)

    def _period_record(
        self,
        period: str,
        top_k: int,
        part: pd.DataFrame,
        states: pd.DataFrame,
        equity_source: pd.DataFrame,
        *,
        equity_suffix: str = "non_overlapping_equity",
        drawdown_suffix: str = "non_overlapping_drawdown",
    ) -> dict[str, Any]:
        completed = part.loc[part.get("outcome_status", pd.Series(dtype=str)).eq("completed")]
        record: dict[str, Any] = {
            "period": period,
            "top_k": top_k,
            "date_count": int(completed["prediction_date"].nunique()) if not completed.empty else 0,
            "selected_dates": "|".join(sorted(completed.get("prediction_date", pd.Series(dtype=str)).astype(str).unique())),
            "overlapping_forward_return_drawdown_invalid": period not in {
                "non_overlapping_5d", "diagnostic_july_non_overlapping_5d", "weekly_full_week"
            },
        }
        for policy in ("baseline", "gate"):
            net = pd.to_numeric(completed.get(f"{policy}_net_return"), errors="coerce")
            gross = pd.to_numeric(completed.get(f"{policy}_gross_return"), errors="coerce")
            record.update({
                f"{policy}_avg_gross_return": self._mean(gross),
                f"{policy}_avg_net_return": self._mean(net),
                f"{policy}_avg_gross_excess_vs_outside": self._mean(
                    completed.get(f"{policy}_gross_excess_vs_outside")
                ),
                f"{policy}_avg_net_excess_vs_outside": self._mean(
                    completed.get(f"{policy}_net_excess_vs_outside")
                ),
                f"{policy}_positive_return_date_rate": self._positive_rate(net),
                f"{policy}_avg_turnover": self._mean(
                    completed.get(f"{policy}_total_turnover")
                ),
                f"{policy}_avg_transaction_cost": self._mean(
                    completed.get(f"{policy}_total_transaction_cost")
                ),
                f"{policy}_avg_cash_weight": self._mean(
                    completed.get(f"{policy}_cash_weight")
                ),
                f"{policy}_cumulative_net_return": self._last_equity_return(
                    equity_source.get(f"{policy}_{equity_suffix}")
                ),
                f"{policy}_max_drawdown": self._minimum(
                    equity_source.get(f"{policy}_{drawdown_suffix}")
                ),
            })
        baseline_avg = record["baseline_avg_net_return"]
        gate_avg = record["gate_avg_net_return"]
        record["gate_minus_baseline_avg_net_return"] = self._difference(
            gate_avg, baseline_avg
        )
        record["baseline_minus_gate_avg_net_return"] = self._difference(
            baseline_avg, gate_avg
        )
        record["gate_minus_baseline_avg_gross_return"] = self._difference(
            record["gate_avg_gross_return"], record["baseline_avg_gross_return"]
        )
        record["gate_minus_baseline_avg_transaction_cost"] = self._difference(
            record["gate_avg_transaction_cost"],
            record["baseline_avg_transaction_cost"],
        )
        record["gate_minus_baseline_avg_turnover"] = self._difference(
            record["gate_avg_turnover"], record["baseline_avg_turnover"]
        )
        record["max_drawdown_improvement"] = self._difference(
            record["gate_max_drawdown"], record["baseline_max_drawdown"]
        )
        record["avoided_loss"] = self._sum_numeric(completed.get("avoided_loss"))
        record["missed_upside"] = self._sum_numeric(completed.get("missed_upside"))
        positive_baseline = completed.loc[
            pd.to_numeric(completed.get("baseline_net_return"), errors="coerce").gt(0)
        ]
        denominator = self._sum_numeric(positive_baseline.get("baseline_net_return"))
        numerator = self._sum_numeric(positive_baseline.get("gate_net_return"))
        record["positive_upside_capture_ratio"] = (
            None if denominator in {None, 0.0} or numerator is None else numerator / denominator
        )
        state_count = int(len(states))
        record["state_date_count"] = state_count
        for state in ("FULL", "REDUCED", "CASH"):
            count = int(states.get("exposure_state", pd.Series(dtype=str)).eq(state).sum())
            record[f"{state.lower()}_date_count"] = count
            record[f"{state.lower()}_date_rate"] = (
                None if state_count == 0 else count / state_count
            )
        ordered_states = states.sort_values("prediction_date", kind="stable")
        switch_count = int(
            ordered_states.get("exposure_state", pd.Series(dtype=str)).ne(
                ordered_states.get("exposure_state", pd.Series(dtype=str)).shift()
            ).sum() - (1 if state_count else 0)
        )
        record["state_switch_count"] = max(switch_count, 0)
        record["state_switch_rate"] = (
            None if state_count <= 1 else max(switch_count, 0) / (state_count - 1)
        )
        warm = states.loc[
            pd.to_numeric(states.get("prior_date_count"), errors="coerce").ge(
                self.config.min_prior_dates
            )
        ]
        record["gate_eligible_coverage_after_warmup"] = (
            None
            if warm.empty
            else float(self._bool_series(warm["gate_eligible"]).mean())
        )
        return record

    def evaluate_acceptance(
        self,
        periods: pd.DataFrame,
        *,
        frozen_parity_passed: bool,
        protected_inputs_unchanged: bool,
    ) -> dict[str, Any]:
        def value(period: str, top_k: int, column: str) -> float | None:
            selected = periods.loc[
                periods["period"].eq(period) & periods["top_k"].eq(top_k)
            ]
            if len(selected) != 1:
                return None
            return self._number(selected.iloc[0].get(column))

        def rule(name: str, raw: Any, threshold: Any, operator: str) -> dict[str, Any]:
            number = self._number(raw) if not isinstance(raw, bool) else raw
            if number is None:
                passed = None
            elif operator == "ge":
                passed = bool(float(number) >= float(threshold))
            elif operator == "gt":
                passed = bool(float(number) > float(threshold))
            elif operator == "le":
                passed = bool(float(number) <= float(threshold))
            else:
                passed = bool(number == threshold)
            return {
                "name": name,
                "value": number,
                "threshold": threshold,
                "operator": operator,
                "passed": passed,
            }

        rules = [
            rule("frozen_executable_parity", frozen_parity_passed, True, "eq"),
            rule("protected_inputs_unchanged", protected_inputs_unchanged, True, "eq"),
            rule("full_history_net_return_safety", value("full_history", 20, "gate_minus_baseline_avg_net_return"), ACCEPTANCE_THRESHOLDS["full_history_avg_net_return_delta_min"], "ge"),
            rule("pre_july_net_return_safety", value("pre_july_history", 20, "gate_minus_baseline_avg_net_return"), ACCEPTANCE_THRESHOLDS["pre_july_avg_net_return_delta_min"], "ge"),
            rule("q2_net_return_safety", value("2026_Q2", 20, "gate_minus_baseline_avg_net_return"), ACCEPTANCE_THRESHOLDS["q2_avg_net_return_delta_min"], "ge"),
            rule("diagnostic_july_net_return_improvement", value("diagnostic_july", 20, "gate_minus_baseline_avg_net_return"), ACCEPTANCE_THRESHOLDS["diagnostic_july_avg_net_return_delta_min"], "ge"),
            rule("diagnostic_july_non_overlapping_improvement", value("diagnostic_july_non_overlapping_5d", 20, "gate_minus_baseline_avg_net_return"), ACCEPTANCE_THRESHOLDS["diagnostic_july_non_overlapping_delta_min_exclusive"], "gt"),
            rule("full_history_drawdown_improvement", value("full_history", 20, "max_drawdown_improvement"), ACCEPTANCE_THRESHOLDS["full_history_max_drawdown_improvement_min"], "ge"),
            rule("diagnostic_july_drawdown_improvement", value("diagnostic_july", 20, "max_drawdown_improvement"), ACCEPTANCE_THRESHOLDS["diagnostic_july_max_drawdown_improvement_min"], "ge"),
            rule("pre_july_positive_upside_capture", value("pre_july_history", 20, "positive_upside_capture_ratio"), ACCEPTANCE_THRESHOLDS["pre_july_positive_upside_capture_ratio_min"], "ge"),
            rule("gate_eligible_coverage_after_warmup", value("full_history", 20, "gate_eligible_coverage_after_warmup"), ACCEPTANCE_THRESHOLDS["gate_eligible_coverage_after_warmup_min"], "ge"),
            rule("pre_july_cash_state_rate", value("pre_july_history", 20, "cash_date_rate"), ACCEPTANCE_THRESHOLDS["pre_july_cash_state_rate_max"], "le"),
            rule("full_history_state_switch_rate", value("full_history", 20, "state_switch_rate"), ACCEPTANCE_THRESHOLDS["full_history_state_switch_rate_max"], "le"),
            rule("top10_diagnostic_july_improvement", value("diagnostic_july", 10, "gate_minus_baseline_avg_net_return"), ACCEPTANCE_THRESHOLDS["top10_diagnostic_july_avg_net_return_delta_min_exclusive"], "gt"),
            rule("top10_pre_july_safety", value("pre_july_history", 10, "gate_minus_baseline_avg_net_return"), ACCEPTANCE_THRESHOLDS["top10_pre_july_avg_net_return_delta_min"], "ge"),
        ]
        if self.config.mode == "smoke":
            status = "inconclusive"
            eligibility_evaluated = False
        elif any(item["passed"] is None for item in rules):
            status = "inconclusive"
            eligibility_evaluated = True
        elif all(bool(item["passed"]) for item in rules):
            status = "eligible_for_future_shadow"
            eligibility_evaluated = True
        else:
            status = "rejected"
            eligibility_evaluated = True
        return {
            "candidate_status": status,
            "eligibility_evaluated": eligibility_evaluated,
            "rules": rules,
            "passed_rule_count": int(sum(item["passed"] is True for item in rules)),
            "failed_rule_count": int(sum(item["passed"] is False for item in rules)),
            "inconclusive_rule_count": int(sum(item["passed"] is None for item in rules)),
            "eligible_meaning": "eligible_for_future_research_shadow_only",
            "independent_post_20260731_validation_required": True,
            "july_is_independent_validation": False,
            "production_change_allowed": False,
        }

    def run(
        self,
        *,
        dataset_path: str | Path,
        baseline_oof_path: str | Path,
        baseline_metadata_path: str | Path,
        baseline_summary_path: str | Path,
        executable_dir: str | Path,
        output_dir: str | Path,
    ) -> dict[str, Any]:
        output = Path(output_dir)
        paths = {name: output / filename for name, filename in self.OUTPUT_NAMES.items()}
        if self.config.mode == "full" and output.exists():
            raise FileExistsError(f"Opportunity Gate Full output already exists: {output}")
        if (
            self.config.mode == "smoke"
            and output.exists()
            and any(output.iterdir())
            and not self.config.overwrite
        ):
            raise FileExistsError(f"Opportunity Gate Smoke output already exists: {output}")
        executable_paths = self.context_service.executable_paths(Path(executable_dir))
        inputs = {
            "dataset": Path(dataset_path),
            "baseline_oof": Path(baseline_oof_path),
            "baseline_metadata": Path(baseline_metadata_path),
            "baseline_summary": Path(baseline_summary_path),
            **executable_paths,
        }
        hashes_before = {
            name: file_sha256(path) for name, path in inputs.items() if path.is_file()
        }
        contract = self.context_service.validate_input_contract(inputs)
        dataset = self.context_service.read_csv(inputs["dataset"])
        baseline = self.context_service.read_csv(inputs["baseline_oof"])
        outcomes = self.context_service.read_csv(inputs["outcomes"])
        baseline_metadata = self.context_service.read_json(inputs["baseline_metadata"])
        executable_metadata = self.context_service.read_json(inputs["metadata"])
        baseline_checks = {
            "feature_count_is_72": baseline_metadata.get("feature_count") == 72,
            "target_is_future_top30_5d": (
                baseline_metadata.get("target") == "future_top30_5d"
            ),
            "model_type_is_logistic": baseline_metadata.get("model_type") == "logistic",
            "prediction_timing_is_after_close": (
                baseline_metadata.get("prediction_timing") == "after_close"
            ),
            "universe_is_fixed_liquid500": (
                baseline_metadata.get("universe_mode") == "fixed_liquid500"
            ),
        }
        failed_baseline = [
            name for name, passed in baseline_checks.items() if not passed
        ]
        if failed_baseline:
            raise ValueError(
                "Opportunity Gate Baseline contract failed: "
                + ", ".join(failed_baseline)
            )
        mapping_contract = self.validate_mapping_columns(dataset.columns, baseline.columns)
        if not mapping_contract["mapping_valid"]:
            raise ValueError(f"Opportunity Gate context mapping failed: {mapping_contract}")
        spec = self.spec()
        acceptance_spec = self.acceptance_spec()
        config_payload = {
            "config": asdict(self.config),
            "spec": spec,
            "acceptance_spec": acceptance_spec,
        }
        config_hash = self._canonical_hash(config_payload)
        hashes_after_freeze = {
            name: file_sha256(path) for name, path in inputs.items() if path.is_file()
        }
        if hashes_after_freeze != hashes_before:
            raise RuntimeError("Opportunity Gate input changed before spec freeze")
        input_contract = {
            "input_paths": {name: str(path) for name, path in inputs.items()},
            "input_hashes": hashes_before,
            "frozen_contract": contract,
            "baseline_checks": baseline_checks,
            "context_mapping_contract": mapping_contract,
            "protected_inputs_unchanged_at_freeze": True,
        }
        output.mkdir(parents=True, exist_ok=True)
        atomic_write_json(paths["spec"], spec)
        atomic_write_json(paths["acceptance_spec"], acceptance_spec)
        atomic_write_json(paths["config_hash"], {
            "config_hash": config_hash,
            "config_payload": config_payload,
        })
        atomic_write_json(paths["input_contract"], input_contract)
        context = self.context_service.build_prediction_time_daily_context(
            dataset=dataset,
            baseline=baseline,
        )
        all_states = self.build_gate_states(context)
        selected_dates = (
            self.select_smoke_dates(outcomes)
            if self.config.mode == "smoke"
            else all_states["prediction_date"].astype(str).tolist()
        )
        states = all_states.loc[
            all_states["prediction_date"].astype(str).isin(selected_dates)
        ].copy()
        replay = build_evaluator_from_metadata(
            executable_metadata, allow_legacy_best_effort=False
        )
        cost_config = replay.evaluator.config.cost.portfolio_config()
        daily = pd.concat(
            [
                self.evaluate_portfolio_sequence(
                    outcomes,
                    states,
                    top_k=top_k,
                    cost_config=cost_config,
                )
                for top_k in TOP_K_VALUES
            ],
            ignore_index=True,
        )
        scopes = self.period_scopes(states["prediction_date"].astype(str).tolist())
        non_overlapping = self.build_non_overlapping_review(
            outcomes, states, cost_config, scopes
        )
        weekly = self.build_weekly(outcomes, states, cost_config)
        periods = self.aggregate_periods(
            daily, states, non_overlapping, weekly, scopes
        )
        hashes_after = {
            name: file_sha256(path) for name, path in inputs.items() if path.is_file()
        }
        protected_unchanged = hashes_before == hashes_after
        if not protected_unchanged:
            raise RuntimeError("Opportunity Gate changed a protected input")
        parity = bool(
            contract["checks"].get("frozen_outcomes_contract_valid")
            and contract["checks"].get("outcome_key_alignment")
        )
        acceptance = self.evaluate_acceptance(
            periods,
            frozen_parity_passed=parity,
            protected_inputs_unchanged=protected_unchanged,
        )
        threshold_audit = states.copy()
        threshold_audit["training_performed"] = False
        threshold_audit["threshold_fit_scope"] = "strictly_prior_prediction_dates"
        summary = {
            "version": GATE_VERSION,
            "evaluation_mode": self.config.mode,
            "candidate_status": acceptance["candidate_status"],
            "acceptance": acceptance,
            "selected_prediction_dates": selected_dates,
            "selected_prediction_date_count": len(selected_dates),
            "primary_top_k": 20,
            "top10_is_sensitivity_only": True,
            "training_performed": False,
            "baseline_ranking_modified": False,
            "protected_inputs_unchanged": protected_unchanged,
            "frozen_executable_parity": "passed" if parity else "failed",
            "july_is_design_and_diagnostic_period": True,
            "independent_post_20260731_validation_required": True,
            "shadow_write_performed": False,
            "production_change_allowed": False,
        }
        atomic_write_csv(paths["states"], states)
        atomic_write_csv(paths["by_date"], daily)
        atomic_write_csv(paths["by_week"], weekly)
        atomic_write_csv(paths["by_period"], periods)
        atomic_write_csv(paths["non_overlapping"], non_overlapping)
        atomic_write_csv(paths["top10"], periods.loc[periods["top_k"].eq(10)])
        atomic_write_csv(paths["threshold_audit"], threshold_audit)
        atomic_write_json(paths["summary"], summary)
        metadata = {
            "version": GATE_VERSION,
            "evaluation_mode": self.config.mode,
            "config_hash": config_hash,
            "field_mapping": self.field_mapping(),
            "cost_config": cost_config.as_dict(),
            "input_hashes_before": hashes_before,
            "input_hashes_after": hashes_after,
            "protected_inputs_unchanged": protected_unchanged,
            "output_hashes": {
                name: file_sha256(path)
                for name, path in paths.items()
                if name != "metadata" and path.is_file()
            },
            "training_performed": False,
            "network_access_used": False,
            "model_registry_write_performed": False,
            "shadow_write_performed": False,
            "production_write_performed": False,
        }
        atomic_write_json(paths["metadata"], metadata)
        return {
            "summary": summary,
            "metadata": metadata,
            "states": states,
            "by_date": daily,
            "by_week": weekly,
            "by_period": periods,
            "non_overlapping": non_overlapping,
        }

    @staticmethod
    def _difference(left: Any, right: Any) -> float | None:
        left_number = OpportunityGateCounterfactual._number(left)
        right_number = OpportunityGateCounterfactual._number(right)
        return (
            None
            if left_number is None or right_number is None
            else left_number - right_number
        )

    @staticmethod
    def _number(value: Any) -> float | None:
        if value is None or pd.isna(value):
            return None
        return float(value)

    @classmethod
    def _mean(cls, values: pd.Series | None) -> float | None:
        if values is None:
            return None
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.mean())

    @classmethod
    def _minimum(cls, values: pd.Series | None) -> float | None:
        if values is None:
            return None
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.min())

    @classmethod
    def _sum_numeric(cls, values: pd.Series | None) -> float | None:
        if values is None:
            return None
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.sum())

    @classmethod
    def _positive_rate(cls, values: pd.Series | None) -> float | None:
        if values is None:
            return None
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.gt(0).mean())

    @classmethod
    def _last_equity_return(cls, values: pd.Series | None) -> float | None:
        if values is None:
            return None
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.iloc[-1] - 1.0)
