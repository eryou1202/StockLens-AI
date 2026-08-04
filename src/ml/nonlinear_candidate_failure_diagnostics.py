from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.ml.executable_outcome_reconciliation import (
    validate_frozen_contract_manifest,
)
from src.ml.shadow_manifest import (
    atomic_write_csv,
    atomic_write_json,
    file_sha256,
)


DIAGNOSTIC_VERSION = "nonlinear_candidate_failure_diagnostics_v1"
BASELINE_VARIANT = "baseline_expanding_equal_weight"
CANDIDATE_VARIANT = "hist_gradient_boosting_fixed"
KEY_COLUMNS = ("prediction_date", "symbol", "prediction_timing")
SELECTION_GROUPS = ("overlap", "baseline_only", "hgb_only", "neither")
DECISION_STATUSES = (
    "nonlinear_signal_not_useful",
    "useful_signal_but_turnover_unstable",
    "useful_only_as_future_research_feature",
    "insufficient_evidence",
)
PERIODS = (
    "full_history",
    "pre_july_history",
    "2026_Q2",
    "diagnostic_july",
    "non_overlapping_5d",
    "diagnostic_july_non_overlapping_5d",
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORMAL_OUTPUT = Path(
    "data/ml/diagnostics/nonlinear_candidate_failure_v1"
)


@dataclass(frozen=True)
class NonlinearFailureDiagnosticConfig:
    horizon: int = 5
    top_k: int = 20
    pre_july_end: str = "2026-06-30"
    diagnostic_july_start: str = "2026-07-01"
    diagnostic_july_end: str = "2026-07-24"
    approximate_tie_absolute_tolerance: float = 1e-8
    approximate_tie_relative_tolerance: float = 1e-6

    def validate(self) -> None:
        if self.horizon != 5:
            raise ValueError("v1 diagnostics are frozen to the 5D horizon")
        if self.top_k != 20:
            raise ValueError("v1 diagnostics are frozen to Top20")
        if pd.Timestamp(self.diagnostic_july_start) > pd.Timestamp(
            self.diagnostic_july_end
        ):
            raise ValueError("diagnostic July dates are reversed")


class NonlinearCandidateFailureDiagnostics:
    OUTPUT_NAMES = {
        "spec": "diagnostic_spec.json",
        "gross_net": "gross_net_attribution.csv",
        "selection": "selection_group_attribution.csv",
        "july": "july_daily_improvement.csv",
        "monthly": "monthly_stability.csv",
        "boundary": "boundary_stability.csv",
        "score": "score_stability.csv",
        "summary": "diagnostic_summary.json",
        "metadata": "diagnostic_metadata.json",
    }

    def __init__(
        self,
        config: NonlinearFailureDiagnosticConfig | None = None,
    ) -> None:
        self.config = config or NonlinearFailureDiagnosticConfig()
        self.config.validate()

    def run(
        self,
        *,
        baseline_oof_path: str | Path,
        candidate_dir: str | Path,
        executable_dir: str | Path,
        output_dir: str | Path,
    ) -> dict[str, Any]:
        output = Path(output_dir)
        expected_output = (PROJECT_ROOT / FORMAL_OUTPUT).resolve()
        if output.resolve() != expected_output:
            raise ValueError(
                "diagnostics must write exactly to "
                "data/ml/diagnostics/nonlinear_candidate_failure_v1"
            )
        paths = {key: output / name for key, name in self.OUTPUT_NAMES.items()}
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(
                "nonlinear failure diagnostic v1 already exists; do not overwrite"
            )

        candidate_paths = self.candidate_paths(Path(candidate_dir))
        executable_paths = self.executable_paths(Path(executable_dir))
        protected_paths = [
            Path(baseline_oof_path),
            *candidate_paths.values(),
            *executable_paths.values(),
        ]
        hashes_before = self.existing_hashes(protected_paths)
        contract = self.validate_input_contract(
            baseline_oof_path=Path(baseline_oof_path),
            candidate_paths=candidate_paths,
            executable_paths=executable_paths,
        )

        baseline = self.read_csv(baseline_oof_path)
        candidate = self.read_csv(candidate_paths["candidate_oof"])
        by_date = self.read_csv(candidate_paths["by_date"])
        by_month = self.read_csv(candidate_paths["by_month"])
        by_week = self.read_csv(candidate_paths["by_week"])
        by_period = self.read_csv(candidate_paths["by_period"])
        outcomes = self.read_csv(executable_paths["outcomes"])

        symbol_frame, partition_audit = self.build_selection_frame(
            baseline,
            candidate,
            outcomes,
        )
        gross_net = self.gross_net_attribution(by_period)
        selection = self.selection_group_attribution(
            symbol_frame,
            by_period,
        )
        july = self.july_daily_improvement(by_date)
        boundary = self.boundary_stability(
            baseline,
            candidate,
            by_date,
        )
        score = self.score_stability(baseline, candidate, boundary)
        monthly = self.monthly_stability(
            by_month,
            boundary,
            score,
        )
        decision = self.decision_matrix(
            gross_net,
            selection,
            july,
        )
        spec = self.diagnostic_spec()

        self.verify_hashes(hashes_before, protected_paths)
        atomic_write_json(paths["spec"], spec)
        atomic_write_csv(paths["gross_net"], gross_net)
        atomic_write_csv(paths["selection"], selection)
        atomic_write_csv(paths["july"], july)
        atomic_write_csv(paths["monthly"], monthly)
        atomic_write_csv(paths["boundary"], boundary)
        atomic_write_csv(paths["score"], score)

        summary = {
            "diagnostic_version": DIAGNOSTIC_VERSION,
            "diagnostic_status": "completed_read_only",
            "decision_status": decision["decision_status"],
            "decision_evidence": decision,
            "candidate_status": contract["candidate_status"],
            "acceptance": contract["acceptance"],
            "gross_to_net_summary": self.records(gross_net),
            "selection_disagreement_summary": self.records(selection),
            "july_daily_summary": {
                "mature_date_count": int(len(july)),
                "positive_and_better_count": int(
                    july["improvement_class"].eq(
                        "hgb_positive_excess_and_better"
                    ).sum()
                ),
                "negative_but_less_loss_count": int(
                    july["improvement_class"].eq(
                        "hgb_negative_excess_but_less_loss"
                    ).sum()
                ),
                "hgb_worse_or_equal_count": int(
                    july["improvement_class"].eq(
                        "hgb_worse_or_equal"
                    ).sum()
                ),
            },
            "key_contract": contract["key_contract"],
            "partition_audit": partition_audit,
            "metrics_unchanged": True,
            "retraining_performed": False,
            "parameter_search_performed": False,
            "new_model_designed": False,
            "promotion_allowed": False,
        }
        atomic_write_json(paths["summary"], summary)
        hashes_after = self.existing_hashes(protected_paths)
        if hashes_after != hashes_before:
            raise RuntimeError("a protected diagnostic input changed")
        metadata = {
            "diagnostic_version": DIAGNOSTIC_VERSION,
            "input_contract": contract,
            "diagnostic_spec": spec,
            "input_hashes_before": hashes_before,
            "input_hashes_after": hashes_after,
            "protected_inputs_unchanged": hashes_before == hashes_after,
            "output_files": {key: str(path) for key, path in paths.items()},
            "output_hashes": {
                key: file_sha256(path)
                for key, path in paths.items()
                if path.exists() and key != "metadata"
            },
            "source_row_counts": {
                "baseline_oof": int(len(baseline)),
                "candidate_oof": int(len(candidate)),
                "by_date": int(len(by_date)),
                "by_month": int(len(by_month)),
                "by_week": int(len(by_week)),
                "by_period": int(len(by_period)),
                "frozen_executable_outcomes": int(len(outcomes)),
            },
            "network_access_used": False,
            "training_code_called": False,
            "formal_candidate_files_modified": False,
            "baseline_modified": False,
            "model_registry_write_allowed": False,
            "shadow_write_allowed": False,
            "recommendation_write_allowed": False,
        }
        atomic_write_json(paths["metadata"], metadata)
        return {
            "summary": summary,
            "metadata": metadata,
            "gross_net_attribution": gross_net,
            "selection_group_attribution": selection,
            "july_daily_improvement": july,
            "monthly_stability": monthly,
            "boundary_stability": boundary,
            "score_stability": score,
        }

    def validate_input_contract(
        self,
        *,
        baseline_oof_path: Path,
        candidate_paths: dict[str, Path],
        executable_paths: dict[str, Path],
    ) -> dict[str, Any]:
        all_paths = [
            baseline_oof_path,
            *candidate_paths.values(),
            *executable_paths.values(),
        ]
        missing = [str(path) for path in all_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"diagnostic inputs are missing: {missing}")

        summary = json.loads(
            candidate_paths["summary"].read_text(encoding="utf-8")
        )
        metadata = json.loads(
            candidate_paths["metadata"].read_text(encoding="utf-8")
        )
        errata = json.loads(
            candidate_paths["errata"].read_text(encoding="utf-8")
        )
        if summary.get("candidate_status") != "rejected":
            raise ValueError("failure diagnostics require a rejected candidate")
        if summary.get("evaluation_mode") != "full":
            raise ValueError("failure diagnostics require the frozen Full result")
        self.validate_errata(
            errata,
            candidate_paths["summary"],
            candidate_paths["candidate_oof"],
        )
        audit = self.read_csv(candidate_paths["window_audit"])
        model_classes = sorted(
            audit.get("model_class", pd.Series(dtype="string"))
            .dropna().astype(str).unique().tolist()
        )
        if model_classes != ["HistGradientBoostingClassifier"]:
            raise ValueError(
                f"candidate model evidence is invalid: {model_classes}"
            )

        baseline = self.read_csv(baseline_oof_path)
        candidate = self.read_csv(candidate_paths["candidate_oof"])
        key_contract = self.validate_oof_alignment(baseline, candidate)
        executable_metadata = json.loads(
            executable_paths["metadata"].read_text(encoding="utf-8")
        )
        frozen = validate_frozen_contract_manifest(
            executable_paths["manifest"],
            outcomes_path=executable_paths["outcomes"],
            metadata_path=executable_paths["metadata"],
            audit_path=executable_paths["audit"],
            baseline_oof_path=baseline_oof_path,
            current_market_data_hash=executable_metadata.get(
                "market_data_hash"
            ),
        )
        if not frozen["frozen_outcomes_contract_valid"]:
            raise ValueError(
                "Frozen Executable contract is invalid: "
                + ", ".join(frozen["validation_errors"])
            )
        parity = summary.get("outcome_contract_parity") or {}
        if parity.get("outcome_contract_parity") != "passed":
            raise ValueError("candidate outcome parity is not passed")
        return {
            "candidate_status": summary["candidate_status"],
            "acceptance": summary.get("acceptance"),
            "original_walk_forward_method": summary.get(
                "walk_forward_method"
            ),
            "baseline_walk_forward_method": (
                metadata.get("baseline_walk_forward_method")
                or summary.get("walk_forward_method")
            ),
            "candidate_walk_forward_method": (
                "monthly expanding window; one "
                "HistGradientBoostingClassifier per prediction month"
            ),
            "candidate_model_classes": model_classes,
            "candidate_training_window_count": int(
                audit["training_window_id"].nunique()
            ),
            "key_contract": key_contract,
            "frozen_executable_contract_valid": True,
            "outcome_contract_parity": "passed",
            "errata_valid": True,
        }

    @staticmethod
    def validate_errata(
        errata: dict[str, Any],
        summary_path: Path,
        candidate_oof_path: Path,
    ) -> None:
        checks = {
            "summary_sha256": (
                errata.get("formal_summary_original_sha256")
                == file_sha256(summary_path)
            ),
            "candidate_oof_sha256": (
                errata.get("candidate_oof_original_sha256")
                == file_sha256(candidate_oof_path)
            ),
            "metrics_unchanged": errata.get("metrics_unchanged") is True,
            "retraining_performed": (
                errata.get("retraining_performed") is False
            ),
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise ValueError("nonlinear result errata mismatch: " + ", ".join(failed))

    @classmethod
    def validate_oof_alignment(
        cls,
        baseline: pd.DataFrame,
        candidate: pd.DataFrame,
    ) -> dict[str, Any]:
        cls.require_columns(baseline, KEY_COLUMNS, "Baseline OOF")
        cls.require_columns(candidate, KEY_COLUMNS, "candidate OOF")
        baseline_keys = cls.key_lines(baseline)
        candidate_keys = cls.key_lines(candidate)
        report = {
            "baseline_row_count": int(len(baseline)),
            "candidate_row_count": int(len(candidate)),
            "baseline_duplicate_key_count": int(
                baseline.duplicated(list(KEY_COLUMNS)).sum()
            ),
            "candidate_duplicate_key_count": int(
                candidate.duplicated(list(KEY_COLUMNS)).sum()
            ),
            "key_order_match": baseline_keys == candidate_keys,
            "key_set_match": set(baseline_keys) == set(candidate_keys),
        }
        report["strictly_aligned"] = bool(
            report["baseline_row_count"] == report["candidate_row_count"]
            and report["baseline_duplicate_key_count"] == 0
            and report["candidate_duplicate_key_count"] == 0
            and report["key_order_match"]
            and report["key_set_match"]
        )
        if not report["strictly_aligned"]:
            raise ValueError(f"Baseline/candidate OOF keys differ: {report}")
        return report

    def gross_net_attribution(self, by_period: pd.DataFrame) -> pd.DataFrame:
        required = {
            "period",
            "variant",
            "horizon",
            "date_count",
            "executable_top20_gross_excess_vs_outside",
            "executable_top20_net_excess_vs_outside",
            "executable_top20_turnover",
            "executable_top20_transaction_cost",
        }
        self.require_columns(by_period, required, "period comparison")
        work = by_period.loc[
            pd.to_numeric(by_period["horizon"], errors="coerce").eq(
                self.config.horizon
            )
            & by_period["period"].isin(PERIODS)
            & by_period["variant"].isin(
                (BASELINE_VARIANT, CANDIDATE_VARIANT)
            )
        ].copy()
        rows = []
        for period in PERIODS:
            selected = work.loc[work["period"].eq(period)]
            variants = {
                str(row["variant"]): row
                for _, row in selected.iterrows()
            }
            if set(variants) != {BASELINE_VARIANT, CANDIDATE_VARIANT}:
                raise ValueError(f"period comparison is incomplete: {period}")
            baseline = variants[BASELINE_VARIANT]
            candidate = variants[CANDIDATE_VARIANT]
            gross_delta = self.number(candidate[
                "executable_top20_gross_excess_vs_outside"
            ]) - self.number(baseline[
                "executable_top20_gross_excess_vs_outside"
            ])
            cost_delta = self.number(candidate[
                "executable_top20_transaction_cost"
            ]) - self.number(baseline[
                "executable_top20_transaction_cost"
            ])
            net_delta = self.number(candidate[
                "executable_top20_net_excess_vs_outside"
            ]) - self.number(baseline[
                "executable_top20_net_excess_vs_outside"
            ])
            turnover_delta = self.number(candidate[
                "executable_top20_turnover"
            ]) - self.number(baseline[
                "executable_top20_turnover"
            ])
            residual = net_delta - (gross_delta - cost_delta)
            if abs(residual) > 1e-10:
                raise ValueError(
                    f"gross/net attribution identity failed for {period}: "
                    f"{residual}"
                )
            if net_delta >= 0:
                driver = "net_improved"
            elif gross_delta < 0 and cost_delta > 0:
                driver = "gross_ranking_and_cost"
            elif gross_delta < 0:
                driver = "gross_ranking"
            elif cost_delta > gross_delta:
                driver = "transaction_cost"
            else:
                driver = "mixed"
            rows.append({
                "period": period,
                "date_count": int(self.number(baseline["date_count"])),
                "baseline_gross_excess": self.number(baseline[
                    "executable_top20_gross_excess_vs_outside"
                ]),
                "candidate_gross_excess": self.number(candidate[
                    "executable_top20_gross_excess_vs_outside"
                ]),
                "gross_excess_delta": gross_delta,
                "baseline_transaction_cost": self.number(baseline[
                    "executable_top20_transaction_cost"
                ]),
                "candidate_transaction_cost": self.number(candidate[
                    "executable_top20_transaction_cost"
                ]),
                "transaction_cost_delta": cost_delta,
                "cost_contribution_to_net_delta": -cost_delta,
                "baseline_turnover": self.number(baseline[
                    "executable_top20_turnover"
                ]),
                "candidate_turnover": self.number(candidate[
                    "executable_top20_turnover"
                ]),
                "turnover_delta": turnover_delta,
                "baseline_net_excess": self.number(baseline[
                    "executable_top20_net_excess_vs_outside"
                ]),
                "candidate_net_excess": self.number(candidate[
                    "executable_top20_net_excess_vs_outside"
                ]),
                "net_excess_delta": net_delta,
                "decomposition_residual": residual,
                "gross_ranking_failed": gross_delta < 0,
                "high_turnover_primary_failure": (
                    net_delta < 0 and gross_delta >= 0 and cost_delta > gross_delta
                ),
                "primary_failure_driver": driver,
            })
        return pd.DataFrame(rows)

    def build_selection_frame(
        self,
        baseline: pd.DataFrame,
        candidate: pd.DataFrame,
        outcomes: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        self.validate_oof_alignment(baseline, candidate)
        required_oof = {*KEY_COLUMNS, "rank", "model_score"}
        self.require_columns(baseline, required_oof, "Baseline OOF")
        self.require_columns(candidate, required_oof, "candidate OOF")
        required_outcomes = {
            *KEY_COLUMNS,
            "horizon",
            "outcome_status",
            "validated_rule_executable",
            "gross_return",
            "net_return",
        }
        self.require_columns(outcomes, required_outcomes, "Executable Outcomes")
        outcome = outcomes.loc[
            pd.to_numeric(outcomes["horizon"], errors="coerce").eq(
                self.config.horizon
            ),
            [*KEY_COLUMNS, *sorted(required_outcomes.difference(KEY_COLUMNS))],
        ].copy()
        if outcome.duplicated(list(KEY_COLUMNS)).any():
            raise ValueError("5D Executable Outcome keys are duplicated")
        left = baseline[[*KEY_COLUMNS, "rank", "model_score"]].rename(columns={
            "rank": "baseline_rank",
            "model_score": "baseline_score",
        })
        right = candidate[[*KEY_COLUMNS, "rank", "model_score"]].rename(columns={
            "rank": "candidate_rank",
            "model_score": "candidate_score",
        })
        merged = left.merge(
            right,
            on=list(KEY_COLUMNS),
            how="inner",
            validate="one_to_one",
        ).merge(
            outcome,
            on=list(KEY_COLUMNS),
            how="left",
            validate="one_to_one",
        )
        baseline_top = pd.to_numeric(
            merged["baseline_rank"], errors="raise"
        ).le(self.config.top_k)
        candidate_top = pd.to_numeric(
            merged["candidate_rank"], errors="raise"
        ).le(self.config.top_k)
        merged["selection_group"] = np.select(
            [
                baseline_top & candidate_top,
                baseline_top & ~candidate_top,
                ~baseline_top & candidate_top,
            ],
            ["overlap", "baseline_only", "hgb_only"],
            default="neither",
        )
        assigned = int(merged["selection_group"].notna().sum())
        group_total = int(
            sum(merged["selection_group"].eq(group).sum() for group in SELECTION_GROUPS)
        )
        audit = {
            "row_count": int(len(merged)),
            "assigned_row_count": assigned,
            "group_row_count_sum": group_total,
            "groups_mutually_exclusive": group_total == len(merged),
            "groups_complete": assigned == len(merged),
            "definitions": {
                "overlap": "Baseline rank <= 20 and HGB rank <= 20",
                "baseline_only": "Baseline rank <= 20 and HGB rank > 20",
                "hgb_only": "Baseline rank > 20 and HGB rank <= 20",
                "neither": "Baseline rank > 20 and HGB rank > 20",
            },
        }
        if not audit["groups_mutually_exclusive"] or not audit["groups_complete"]:
            raise ValueError(f"selection partition failed: {audit}")
        return merged, audit

    def selection_group_attribution(
        self,
        frame: pd.DataFrame,
        by_period: pd.DataFrame,
    ) -> pd.DataFrame:
        daily_rows = []
        valid = (
            frame["outcome_status"].astype("string").eq("completed")
            & self.bool_series(frame["validated_rule_executable"])
            & pd.to_numeric(frame["gross_return"], errors="coerce").notna()
            & pd.to_numeric(frame["net_return"], errors="coerce").notna()
        )
        work = frame.copy()
        work["_valid"] = valid
        work["_gross"] = pd.to_numeric(work["gross_return"], errors="coerce")
        work["_net"] = pd.to_numeric(work["net_return"], errors="coerce")
        status = work["outcome_status"].astype("string")
        work["_outcome_present"] = status.notna()
        work["_pending"] = status.eq("pending")
        maturity = work.groupby("prediction_date", sort=False).agg(
            all_outcomes_present=("_outcome_present", "all"),
            pending_row_count=("_pending", "sum"),
        )
        mature_dates = set(
            maturity.index[
                maturity["all_outcomes_present"]
                & maturity["pending_row_count"].eq(0)
            ].astype(str)
        )
        work = work.loc[
            work["prediction_date"].astype(str).isin(mature_dates)
        ].copy()
        for date, date_group in work.groupby("prediction_date", sort=True):
            date_metrics: dict[str, dict[str, Any]] = {}
            for group in SELECTION_GROUPS:
                selected = date_group.loc[
                    date_group["selection_group"].eq(group)
                ]
                planned = int(len(selected))
                completed = int(selected["_valid"].sum())
                gross = (
                    float(selected.loc[selected["_valid"], "_gross"].sum() / planned)
                    if planned
                    else None
                )
                net = (
                    float(selected.loc[selected["_valid"], "_net"].sum() / planned)
                    if planned
                    else None
                )
                hit = (
                    float(selected.loc[selected["_valid"], "_gross"].gt(0).mean())
                    if completed
                    else None
                )
                date_metrics[group] = {
                    "planned_stock_count": planned,
                    "completed_validated_stock_count": completed,
                    "gross_return": gross,
                    "net_return": net,
                    "hit_rate": hit,
                    "tradability_rate": (
                        float(completed / planned) if planned else None
                    ),
                    "cash_weight": (
                        float(1.0 - completed / planned) if planned else None
                    ),
                }
            neither = date_metrics["neither"]
            for group, metrics in date_metrics.items():
                daily_rows.append({
                    "prediction_date": str(date),
                    "selection_group": group,
                    **metrics,
                    "gross_excess_vs_neither": self.subtract_optional(
                        metrics["gross_return"], neither["gross_return"]
                    ),
                    "net_excess_vs_neither": self.subtract_optional(
                        metrics["net_return"], neither["net_return"]
                    ),
                })
        daily = pd.DataFrame(daily_rows, columns=[
            "prediction_date",
            "selection_group",
            "planned_stock_count",
            "completed_validated_stock_count",
            "gross_return",
            "net_return",
            "hit_rate",
            "tradability_rate",
            "cash_weight",
            "gross_excess_vs_neither",
            "net_excess_vs_neither",
        ])
        scopes = self.period_date_sets(
            sorted(work["prediction_date"].astype(str).unique()),
            by_period,
        )
        rows = []
        for period in PERIODS:
            selected_dates = scopes[period]
            period_daily = daily.loc[
                daily["prediction_date"].isin(selected_dates)
            ]
            for group in SELECTION_GROUPS:
                selected = period_daily.loc[
                    period_daily["selection_group"].eq(group)
                ]
                planned = pd.to_numeric(
                    selected["planned_stock_count"], errors="coerce"
                )
                rows.append({
                    "period": period,
                    "selection_group": group,
                    "period_prediction_date_count": int(len(selected_dates)),
                    "date_count": int(selected["prediction_date"].nunique()),
                    "group_observed_date_count": int(planned.gt(0).sum()),
                    "stock_row_count": int(planned.sum()),
                    "average_stock_count": self.mean(planned.where(planned.gt(0))),
                    "completed_validated_stock_count": int(pd.to_numeric(
                        selected["completed_validated_stock_count"],
                        errors="coerce",
                    ).sum()),
                    "executable_gross_return": self.mean(
                        selected["gross_return"]
                    ),
                    "executable_net_return": self.mean(selected["net_return"]),
                    "gross_excess_vs_neither": self.mean(
                        selected["gross_excess_vs_neither"]
                    ),
                    "net_excess_vs_neither": self.mean(
                        selected["net_excess_vs_neither"]
                    ),
                    "hit_rate": self.mean(selected["hit_rate"]),
                    "tradability_rate": self.mean(
                        selected["tradability_rate"]
                    ),
                    "cash_weight": self.mean(selected["cash_weight"]),
                    "return_policy": "no_replacement_cash_fixed_group_denominator",
                    "net_return_semantics": "frozen_signal_level_net_return",
                })
        return pd.DataFrame(rows)

    def july_daily_improvement(self, by_date: pd.DataFrame) -> pd.DataFrame:
        required = {
            "variant",
            "prediction_date",
            "horizon",
            "executable_top20_net_excess_vs_outside",
            "executable_top20_turnover",
            "top20_overlap_vs_baseline",
            "top20_jaccard_vs_baseline",
        }
        self.require_columns(by_date, required, "daily comparison")
        work = by_date.loc[
            pd.to_numeric(by_date["horizon"], errors="coerce").eq(5)
            & by_date["prediction_date"].between(
                self.config.diagnostic_july_start,
                self.config.diagnostic_july_end,
            )
            & by_date["variant"].isin(
                (BASELINE_VARIANT, CANDIDATE_VARIANT)
            )
        ].copy()
        value_columns = [
            "executable_top20_net_excess_vs_outside",
            "executable_top20_turnover",
            "top20_overlap_vs_baseline",
            "top20_jaccard_vs_baseline",
        ]
        pivot = work.pivot(
            index="prediction_date",
            columns="variant",
            values=value_columns,
        )
        baseline_net = pd.to_numeric(
            pivot[("executable_top20_net_excess_vs_outside", BASELINE_VARIANT)],
            errors="coerce",
        )
        candidate_net = pd.to_numeric(
            pivot[("executable_top20_net_excess_vs_outside", CANDIDATE_VARIANT)],
            errors="coerce",
        )
        result = pd.DataFrame({
            "prediction_date": pivot.index.astype(str),
            "baseline_top20_net_excess": baseline_net.to_numpy(),
            "hgb_top20_net_excess": candidate_net.to_numpy(),
            "hgb_minus_baseline_top20_net_excess": (
                candidate_net - baseline_net
            ).to_numpy(),
            "top20_overlap_count": pd.to_numeric(
                pivot[("top20_overlap_vs_baseline", CANDIDATE_VARIANT)],
                errors="coerce",
            ).to_numpy(),
            "top20_jaccard": pd.to_numeric(
                pivot[("top20_jaccard_vs_baseline", CANDIDATE_VARIANT)],
                errors="coerce",
            ).to_numpy(),
            "baseline_turnover": pd.to_numeric(
                pivot[("executable_top20_turnover", BASELINE_VARIANT)],
                errors="coerce",
            ).to_numpy(),
            "hgb_turnover": pd.to_numeric(
                pivot[("executable_top20_turnover", CANDIDATE_VARIANT)],
                errors="coerce",
            ).to_numpy(),
        }).dropna(subset=[
            "baseline_top20_net_excess",
            "hgb_top20_net_excess",
        ])
        delta = result["hgb_minus_baseline_top20_net_excess"]
        positive_total = float(delta.clip(lower=0).sum())
        absolute_total = float(delta.abs().sum())
        result["positive_improvement_contribution_share"] = np.where(
            delta.gt(0) & (positive_total > 0),
            delta / positive_total,
            0.0,
        )
        result["absolute_improvement_contribution_share"] = (
            delta.abs() / absolute_total if absolute_total > 0 else 0.0
        )
        result["improvement_class"] = np.select(
            [
                result["hgb_top20_net_excess"].gt(0) & delta.gt(0),
                result["hgb_top20_net_excess"].le(0) & delta.gt(0),
            ],
            [
                "hgb_positive_excess_and_better",
                "hgb_negative_excess_but_less_loss",
            ],
            default="hgb_worse_or_equal",
        )
        return result.sort_values("prediction_date", kind="stable").reset_index(
            drop=True
        )

    def boundary_stability(
        self,
        baseline: pd.DataFrame,
        candidate: pd.DataFrame,
        by_date: pd.DataFrame,
    ) -> pd.DataFrame:
        daily = by_date.loc[
            pd.to_numeric(by_date["horizon"], errors="coerce").eq(5)
            & by_date["variant"].isin(
                (BASELINE_VARIANT, CANDIDATE_VARIANT)
            )
        ].pivot(
            index="prediction_date",
            columns="variant",
            values=[
                "executable_top20_net_excess_vs_outside",
                "executable_top20_turnover",
                "rank_spearman_vs_baseline",
                "top20_overlap_vs_baseline",
                "top20_jaccard_vs_baseline",
            ],
        )
        baseline_adj = self.adjacent_model_stability(baseline)
        candidate_adj = self.adjacent_model_stability(candidate)
        dates = sorted(daily.index.astype(str))
        date_frame = pd.DataFrame({"prediction_date": dates})
        date_frame["month"] = date_frame["prediction_date"].str[:7]
        date_frame["month_day_index"] = (
            date_frame.groupby("month", sort=False).cumcount() + 1
        )
        date_frame["month_day_count"] = date_frame.groupby(
            "month", sort=False
        )["prediction_date"].transform("count")
        date_frame["is_month_start"] = date_frame["month_day_index"].eq(1)
        date_frame["within_first_1"] = date_frame["month_day_index"].le(1)
        date_frame["within_first_3"] = date_frame["month_day_index"].le(3)
        date_frame["within_first_5"] = date_frame["month_day_index"].le(5)
        date_frame["within_last_3"] = date_frame["month_day_index"].gt(
            date_frame["month_day_count"] - 3
        )
        date_frame["boundary_bucket"] = np.select(
            [
                date_frame["month_day_index"].eq(1),
                date_frame["month_day_index"].between(2, 3),
                date_frame["month_day_index"].between(4, 5),
                date_frame["within_last_3"],
            ],
            [
                "month_start_day1",
                "early_days_2_3",
                "early_days_4_5",
                "month_end_last3",
            ],
            default="mid_month",
        )

        def values(metric: str, variant: str) -> np.ndarray:
            return pd.to_numeric(
                daily[(metric, variant)].reindex(dates),
                errors="coerce",
            ).to_numpy()

        date_frame["baseline_top20_net_excess"] = values(
            "executable_top20_net_excess_vs_outside", BASELINE_VARIANT
        )
        date_frame["hgb_top20_net_excess"] = values(
            "executable_top20_net_excess_vs_outside", CANDIDATE_VARIANT
        )
        date_frame["hgb_minus_baseline_net_excess"] = (
            date_frame["hgb_top20_net_excess"]
            - date_frame["baseline_top20_net_excess"]
        )
        date_frame["baseline_turnover"] = values(
            "executable_top20_turnover", BASELINE_VARIANT
        )
        date_frame["hgb_turnover"] = values(
            "executable_top20_turnover", CANDIDATE_VARIANT
        )
        date_frame["cross_model_rank_spearman"] = values(
            "rank_spearman_vs_baseline", CANDIDATE_VARIANT
        )
        date_frame["cross_model_top20_overlap"] = values(
            "top20_overlap_vs_baseline", CANDIDATE_VARIANT
        )
        date_frame["cross_model_top20_jaccard"] = values(
            "top20_jaccard_vs_baseline", CANDIDATE_VARIANT
        )
        date_frame = date_frame.merge(
            baseline_adj.add_prefix("baseline_").rename(columns={
                "baseline_prediction_date": "prediction_date"
            }),
            on="prediction_date",
            how="left",
            validate="one_to_one",
        ).merge(
            candidate_adj.add_prefix("hgb_").rename(columns={
                "hgb_prediction_date": "prediction_date"
            }),
            on="prediction_date",
            how="left",
            validate="one_to_one",
        )
        return date_frame

    def score_stability(
        self,
        baseline: pd.DataFrame,
        candidate: pd.DataFrame,
        boundary: pd.DataFrame,
    ) -> pd.DataFrame:
        rows = []
        cross = boundary.set_index("prediction_date")
        for model, source in (
            ("baseline_logistic", baseline),
            ("hist_gradient_boosting", candidate),
        ):
            for date, group in source.groupby("prediction_date", sort=True):
                scores = pd.to_numeric(group["model_score"], errors="coerce").dropna()
                ranks = pd.to_numeric(group.loc[scores.index, "rank"], errors="coerce")
                if scores.empty:
                    continue
                quantiles = scores.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
                rank20 = scores.loc[ranks.eq(20)]
                rank50 = scores.loc[ranks.eq(50)]
                top20_boundary = float(rank20.iloc[0]) if not rank20.empty else None
                top50_boundary = float(rank50.iloc[0]) if not rank50.empty else None
                tolerance = (
                    max(
                        self.config.approximate_tie_absolute_tolerance,
                        abs(top20_boundary)
                        * self.config.approximate_tie_relative_tolerance,
                    )
                    if top20_boundary is not None
                    else None
                )
                text_date = str(date)
                cross_row = cross.loc[text_date] if text_date in cross.index else None
                value_range = float(scores.max() - scores.min())
                rows.append({
                    "prediction_date": text_date,
                    "month": text_date[:7],
                    "model": model,
                    "symbol_count": int(len(scores)),
                    "score_mean": float(scores.mean()),
                    "score_std": float(scores.std(ddof=0)),
                    "score_min": float(scores.min()),
                    "score_p10": float(quantiles.loc[0.1]),
                    "score_p25": float(quantiles.loc[0.25]),
                    "score_median": float(quantiles.loc[0.5]),
                    "score_p75": float(quantiles.loc[0.75]),
                    "score_p90": float(quantiles.loc[0.9]),
                    "score_max": float(scores.max()),
                    "score_iqr": float(quantiles.loc[0.75] - quantiles.loc[0.25]),
                    "score_p90_p10_spread": float(
                        quantiles.loc[0.9] - quantiles.loc[0.1]
                    ),
                    "score_percentile_concentration": (
                        float(
                            (quantiles.loc[0.9] - quantiles.loc[0.1])
                            / value_range
                        )
                        if value_range > 0
                        else 0.0
                    ),
                    "top20_score_boundary": top20_boundary,
                    "top50_score_boundary": top50_boundary,
                    "top20_top50_score_gap": self.subtract_optional(
                        top20_boundary, top50_boundary
                    ),
                    "top20_boundary_tolerance": tolerance,
                    "top20_boundary_near_tie_count": (
                        int(scores.sub(top20_boundary).abs().le(tolerance).sum())
                        if tolerance is not None
                        else None
                    ),
                    "rounded_8dp_unique_ratio": float(
                        scores.round(8).nunique() / len(scores)
                    ),
                    "largest_rounded_8dp_tie_count": int(
                        scores.round(8).value_counts().max()
                    ),
                    "cross_model_rank_spearman": (
                        self.optional_number(cross_row.get(
                            "cross_model_rank_spearman"
                        ))
                        if cross_row is not None
                        else None
                    ),
                })
        result = pd.DataFrame(rows)
        monthly = result.groupby(["model", "month"], sort=True).agg(
            monthly_score_mean=("score_mean", "mean"),
            monthly_score_dispersion=("score_std", "mean"),
            monthly_top20_top50_gap=("top20_top50_score_gap", "mean"),
            monthly_near_tie_count=("top20_boundary_near_tie_count", "mean"),
        ).reset_index()
        monthly["monthly_score_mean_delta_vs_previous_month"] = monthly.groupby(
            "model", sort=False
        )["monthly_score_mean"].diff()
        monthly[
            "monthly_score_dispersion_delta_vs_previous_month"
        ] = monthly.groupby("model", sort=False)[
            "monthly_score_dispersion"
        ].diff()
        return result.merge(
            monthly,
            on=["model", "month"],
            how="left",
            validate="many_to_one",
        ).sort_values(
            ["prediction_date", "model"], kind="stable"
        ).reset_index(drop=True)

    def monthly_stability(
        self,
        by_month: pd.DataFrame,
        boundary: pd.DataFrame,
        score: pd.DataFrame,
    ) -> pd.DataFrame:
        work = by_month.loc[
            pd.to_numeric(by_month["horizon"], errors="coerce").eq(5)
            & by_month["variant"].isin(
                (BASELINE_VARIANT, CANDIDATE_VARIANT)
            )
        ].copy()
        metrics = [
            "date_count",
            "executable_top20_gross_excess_vs_outside",
            "executable_top20_net_excess_vs_outside",
            "executable_top20_turnover",
            "executable_top20_transaction_cost",
            "rank_spearman_vs_baseline",
            "top20_overlap_vs_baseline",
            "top20_jaccard_vs_baseline",
        ]
        pivot = work.pivot(index="month", columns="variant", values=metrics)
        rows = []
        for month in sorted(pivot.index.astype(str)):
            item: dict[str, Any] = {"month": month}
            for metric in metrics:
                baseline_value = self.optional_number(
                    pivot.loc[month, (metric, BASELINE_VARIANT)]
                )
                candidate_value = self.optional_number(
                    pivot.loc[month, (metric, CANDIDATE_VARIANT)]
                )
                item[f"baseline_{metric}"] = baseline_value
                item[f"hgb_{metric}"] = candidate_value
                if metric != "date_count":
                    item[f"delta_{metric}"] = self.subtract_optional(
                        candidate_value, baseline_value
                    )
            month_boundary = boundary.loc[boundary["month"].eq(month)]
            delta = month_boundary["hgb_minus_baseline_net_excess"]
            for count in (1, 3, 5):
                item[f"first_{count}_day_net_excess_delta"] = self.mean(
                    delta.loc[month_boundary[f"within_first_{count}"]]
                )
            item["mid_month_net_excess_delta"] = self.mean(
                delta.loc[month_boundary["boundary_bucket"].eq("mid_month")]
            )
            item["month_end_net_excess_delta"] = self.mean(
                delta.loc[month_boundary["within_last_3"]]
            )
            month_start = month_boundary.loc[month_boundary["is_month_start"]]
            item["baseline_month_boundary_turnover"] = self.mean(
                month_start["baseline_turnover"]
            )
            item["hgb_month_boundary_turnover"] = self.mean(
                month_start["hgb_turnover"]
            )
            item["baseline_adjacent_rank_spearman"] = self.mean(
                month_boundary["baseline_adjacent_rank_spearman"]
            )
            item["hgb_adjacent_rank_spearman"] = self.mean(
                month_boundary["hgb_adjacent_rank_spearman"]
            )
            item["baseline_own_top20_jaccard"] = self.mean(
                month_boundary["baseline_adjacent_top20_jaccard"]
            )
            item["hgb_own_top20_jaccard"] = self.mean(
                month_boundary["hgb_adjacent_top20_jaccard"]
            )
            for model, prefix in (
                ("baseline_logistic", "baseline"),
                ("hist_gradient_boosting", "hgb"),
            ):
                selected_score = score.loc[
                    score["month"].eq(month) & score["model"].eq(model)
                ]
                item[f"{prefix}_score_dispersion"] = self.mean(
                    selected_score["score_std"]
                )
                item[f"{prefix}_top20_top50_score_gap"] = self.mean(
                    selected_score["top20_top50_score_gap"]
                )
                item[f"{prefix}_near_tie_count"] = self.mean(
                    selected_score["top20_boundary_near_tie_count"]
                )
            rows.append(item)
        return pd.DataFrame(rows)

    def decision_matrix(
        self,
        gross_net: pd.DataFrame,
        selection: pd.DataFrame,
        july: pd.DataFrame,
    ) -> dict[str, Any]:
        required_periods = {"full_history", "pre_july_history", "2026_Q2"}
        core = gross_net.loc[gross_net["period"].isin(required_periods)]
        sufficient = set(core["period"]) == required_periods and len(july) >= 3
        gross_failure_count = int(core["gross_excess_delta"].lt(0).sum())
        cost_primary_count = int(
            core["high_turnover_primary_failure"].fillna(False).sum()
        )
        independent = selection.loc[
            selection["period"].isin(required_periods)
            & selection["selection_group"].isin(
                ("baseline_only", "hgb_only")
            )
        ].pivot(
            index="period",
            columns="selection_group",
            values="executable_net_return",
        )
        useful_hgb_only_period_count = 0
        if {"baseline_only", "hgb_only"}.issubset(independent.columns):
            useful_hgb_only_period_count = int(
                independent["hgb_only"].gt(independent["baseline_only"]).sum()
            )
        if not sufficient:
            status = "insufficient_evidence"
        elif gross_failure_count == 0 and cost_primary_count >= 1:
            status = "useful_signal_but_turnover_unstable"
        elif gross_failure_count >= 1 and useful_hgb_only_period_count >= 2:
            status = "useful_only_as_future_research_feature"
        else:
            status = "nonlinear_signal_not_useful"
        if status not in DECISION_STATUSES:
            raise ValueError(f"unsupported diagnostic decision: {status}")
        return {
            "decision_status": status,
            "sufficient_evidence": sufficient,
            "core_gross_failure_period_count": gross_failure_count,
            "core_cost_primary_failure_period_count": cost_primary_count,
            "hgb_only_better_than_baseline_only_period_count": (
                useful_hgb_only_period_count
            ),
            "decision_rules": {
                "useful_signal_but_turnover_unstable": (
                    "no gross failure in full/pre-July/Q2 and at least one "
                    "net failure primarily caused by incremental cost"
                ),
                "useful_only_as_future_research_feature": (
                    "standalone gross safety fails, but hgb_only net return "
                    "beats baseline_only in at least two core periods"
                ),
                "nonlinear_signal_not_useful": (
                    "sufficient evidence without either useful pattern"
                ),
            },
            "new_model_approval": False,
        }

    def diagnostic_spec(self) -> dict[str, Any]:
        return {
            "diagnostic_version": DIAGNOSTIC_VERSION,
            "read_only": True,
            "horizon": self.config.horizon,
            "top_k": self.config.top_k,
            "periods": list(PERIODS),
            "selection_groups": list(SELECTION_GROUPS),
            "selection_group_excess_benchmark": "same-date neither group",
            "selection_group_return_policy": (
                "pending or incomplete dates are excluded; within mature "
                "dates, completed validated_rule rows contribute frozen "
                "return and other planned rows contribute cash zero without "
                "shrinking the group denominator"
            ),
            "portfolio_attribution_source": (
                "frozen baseline_vs_candidate period/date outputs"
            ),
            "score_tie_rule": {
                "absolute_tolerance": (
                    self.config.approximate_tie_absolute_tolerance
                ),
                "relative_tolerance": (
                    self.config.approximate_tie_relative_tolerance
                ),
                "uses_future_returns": False,
            },
            "decision_statuses": list(DECISION_STATUSES),
            "training_allowed": False,
            "parameter_search_allowed": False,
            "feature_or_label_change_allowed": False,
            "promotion_allowed": False,
        }

    def period_date_sets(
        self,
        all_dates: Iterable[str],
        by_period: pd.DataFrame,
    ) -> dict[str, set[str]]:
        ordered = pd.DatetimeIndex(pd.to_datetime(list(all_dates))).sort_values()
        result = {
            "full_history": self.date_strings(ordered),
            "pre_july_history": self.date_strings(
                ordered[ordered <= self.config.pre_july_end]
            ),
            "2026_Q2": self.date_strings(
                ordered[(ordered >= "2026-04-01") & (ordered <= "2026-06-30")]
            ),
            "diagnostic_july": self.date_strings(
                ordered[
                    (ordered >= self.config.diagnostic_july_start)
                    & (ordered <= self.config.diagnostic_july_end)
                ]
            ),
        }
        for period in (
            "non_overlapping_5d",
            "diagnostic_july_non_overlapping_5d",
        ):
            rows = by_period.loc[
                by_period["period"].eq(period)
                & pd.to_numeric(by_period["horizon"], errors="coerce").eq(5)
            ]
            if set(rows["variant"].astype(str)) != {
                BASELINE_VARIANT,
                CANDIDATE_VARIANT,
            }:
                raise ValueError(f"non-overlap date contract missing: {period}")
            selected_by_variant = {
                str(row["variant"]): str(row.get("selected_dates", ""))
                for _, row in rows.iterrows()
            }
            if (
                selected_by_variant[BASELINE_VARIANT]
                != selected_by_variant[CANDIDATE_VARIANT]
            ):
                raise ValueError(
                    f"non-overlap dates differ between models: {period}"
                )
            selected = selected_by_variant[BASELINE_VARIANT]
            result[period] = {
                value for value in selected.split("|") if value and value != "nan"
            }
        return result

    @staticmethod
    def adjacent_model_stability(frame: pd.DataFrame) -> pd.DataFrame:
        rows = []
        previous: pd.DataFrame | None = None
        previous_date: str | None = None
        for date, current in frame.groupby("prediction_date", sort=True):
            rank_spearman = None
            jaccard = None
            if previous is not None:
                merged = previous[["symbol", "rank"]].merge(
                    current[["symbol", "rank"]],
                    on="symbol",
                    suffixes=("_previous", "_current"),
                    validate="one_to_one",
                )
                rank_spearman = NonlinearCandidateFailureDiagnostics.correlation(
                    merged["rank_previous"], merged["rank_current"]
                )
                previous_top = set(
                    previous.loc[
                        pd.to_numeric(previous["rank"], errors="coerce").le(20),
                        "symbol",
                    ].astype(str)
                )
                current_top = set(
                    current.loc[
                        pd.to_numeric(current["rank"], errors="coerce").le(20),
                        "symbol",
                    ].astype(str)
                )
                union = previous_top | current_top
                jaccard = (
                    float(len(previous_top & current_top) / len(union))
                    if union
                    else None
                )
            rows.append({
                "prediction_date": str(date),
                "previous_prediction_date": previous_date,
                "adjacent_rank_spearman": rank_spearman,
                "adjacent_top20_jaccard": jaccard,
            })
            previous = current
            previous_date = str(date)
        return pd.DataFrame(rows)

    @staticmethod
    def candidate_paths(root: Path) -> dict[str, Path]:
        return {
            "summary": root / "nonlinear_same_target_summary.json",
            "metadata": root / "nonlinear_same_target_metadata.json",
            "candidate_oof": root / "hist_gradient_boosting_oof_predictions.csv",
            "by_date": root / "baseline_vs_candidate_by_date.csv",
            "by_month": root / "baseline_vs_candidate_by_month.csv",
            "by_week": root / "baseline_vs_candidate_by_week.csv",
            "by_period": root / "baseline_vs_candidate_by_period.csv",
            "window_audit": root / "training_window_audit.csv",
            "acceptance_spec": root / "acceptance_spec.json",
            "errata": root / "nonlinear_same_target_result_errata.json",
        }

    @staticmethod
    def executable_paths(root: Path) -> dict[str, Path]:
        return {
            "outcomes": root / "executable_symbol_outcomes.csv",
            "metadata": root / "executable_evaluation_metadata.json",
            "audit": root / "executable_data_audit.json",
            "manifest": root / "executable_contract_manifest.json",
        }

    @staticmethod
    def read_csv(path: str | Path) -> pd.DataFrame:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)

    @staticmethod
    def require_columns(
        frame: pd.DataFrame,
        columns: Iterable[str],
        label: str,
    ) -> None:
        missing = sorted(set(columns).difference(frame.columns))
        if missing:
            raise ValueError(f"{label} is missing columns: {missing}")

    @staticmethod
    def key_lines(frame: pd.DataFrame) -> list[str]:
        return (
            frame.loc[:, list(KEY_COLUMNS)]
            .astype("string")
            .fillna("")
            .agg("|".join, axis=1)
            .tolist()
        )

    @staticmethod
    def bool_series(values: pd.Series) -> pd.Series:
        return values.astype("string").str.strip().str.lower().isin(
            {"true", "1", "yes"}
        )

    @staticmethod
    def number(value: Any) -> float:
        result = float(value)
        if not np.isfinite(result):
            raise ValueError(f"required numeric value is missing: {value}")
        return result

    @staticmethod
    def optional_number(value: Any) -> float | None:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if np.isfinite(result) else None

    @staticmethod
    def subtract_optional(
        left: float | None,
        right: float | None,
    ) -> float | None:
        if left is None or right is None:
            return None
        return float(left - right)

    @staticmethod
    def mean(values: pd.Series) -> float | None:
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.mean())

    @staticmethod
    def correlation(left: pd.Series, right: pd.Series) -> float | None:
        frame = pd.DataFrame({
            "left": pd.to_numeric(left, errors="coerce"),
            "right": pd.to_numeric(right, errors="coerce"),
        }).dropna()
        if len(frame) < 2:
            return None
        ranked = frame.rank(method="average")
        value = ranked["left"].corr(ranked["right"])
        return None if pd.isna(value) else float(value)

    @staticmethod
    def date_strings(values: pd.DatetimeIndex) -> set[str]:
        return {value.date().isoformat() for value in values}

    @staticmethod
    def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return json.loads(frame.to_json(orient="records", date_format="iso"))

    @staticmethod
    def existing_hashes(paths: Iterable[Path]) -> dict[str, str]:
        return {
            str(path): file_sha256(path)
            for path in paths
            if path.is_file()
        }

    @staticmethod
    def verify_hashes(
        expected: dict[str, str],
        paths: Iterable[Path],
    ) -> None:
        current = NonlinearCandidateFailureDiagnostics.existing_hashes(paths)
        if current != expected:
            raise RuntimeError("protected diagnostic inputs changed")
