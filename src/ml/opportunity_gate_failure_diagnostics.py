from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from src.ml.executable_outcome_reconciliation import (
    validate_frozen_contract_manifest,
)
from src.ml.shadow_manifest import atomic_write_csv, atomic_write_json, file_sha256


DIAGNOSTIC_VERSION = "opportunity_gate_v1_failure_diagnostics_v1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORMAL_GATE_DIR = Path("data/ml/exposure_research/opportunity_gate_v1")
FORMAL_OUTPUT = Path(
    "data/ml/exposure_research/opportunity_gate_v1_failure_diagnostics"
)
DEFAULT_ARCHIVE_MANIFEST = Path(
    "data/research_state/july_2026_research_archive_manifest.json"
)
DEFAULT_STATE_DOCUMENT = Path("docs/current_research_state.md")
DEFAULT_BASELINE_METADATA = Path(
    "data/ml/evaluation/unified_model_evaluation_metadata.json"
)
DEFAULT_BASELINE_SUMMARY = Path(
    "data/ml/evaluation/unified_model_evaluation_summary.json"
)
DEFAULT_EXECUTABLE_DIR = Path(
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a"
)
PRE_JULY_END = pd.Timestamp("2026-06-30")
DIAGNOSTIC_JULY_START = pd.Timestamp("2026-07-01")
DIAGNOSTIC_JULY_END = pd.Timestamp("2026-07-24")
PRIMARY_TOP_K = 20
SENSITIVITY_TOP_K = 10

ALLOWED_PRIMARY_CONCLUSIONS = (
    "broad_over_deleveraging_supported",
    "concentrated_false_reductions_supported",
    "transition_cost_primary_supported",
    "opportunity_weakness_filter_not_effective",
    "july_specific_protection_not_generalizable",
    "mixed_failure_mechanism",
    "insufficient_evidence",
)

REQUIRED_GATE_FILES = {
    "gate_spec": "opportunity_gate_spec.json",
    "gate_acceptance_spec": "acceptance_spec.json",
    "gate_config_hash": "config_hash.json",
    "gate_input_contract": "input_contract.json",
    "gate_states": "gate_daily_states.csv",
    "gate_by_date": "baseline_vs_gate_by_date.csv",
    "gate_by_week": "baseline_vs_gate_by_week.csv",
    "gate_by_period": "baseline_vs_gate_by_period.csv",
    "gate_non_overlapping": "non_overlapping_5d_review.csv",
    "gate_top10": "top10_sensitivity.csv",
    "gate_threshold_audit": "training_or_threshold_audit.csv",
    "gate_summary": "opportunity_gate_summary.json",
    "gate_metadata": "opportunity_gate_metadata.json",
}

OUTPUT_NAMES = {
    "spec": "diagnostic_spec.json",
    "input_contract": "input_contract.json",
    "hashes_before": "input_hashes_before.json",
    "hashes_after": "input_hashes_after.json",
    "failed_rules": "failed_acceptance_rules.csv",
    "date_level": "date_level_failure_decomposition.csv",
    "period": "period_failure_summary.csv",
    "monthly": "monthly_failure_summary.csv",
    "state": "state_failure_summary.csv",
    "transition": "state_transition_cost_summary.csv",
    "flag": "flag_failure_summary.csv",
    "flag_count": "flag_count_matrix.csv",
    "reason": "reason_code_summary.csv",
    "concentration": "loss_concentration_summary.csv",
    "harmful_runs": "harmful_deleveraging_runs.csv",
    "july_comparison": "july_vs_pre_july_comparison.csv",
    "top10": "top10_sensitivity_diagnostics.csv",
    "summary": "opportunity_gate_v1_failure_summary.json",
    "metadata": "opportunity_gate_v1_failure_metadata.json",
}

EXPECTED_FAILED_RULES = {
    "pre_july_net_return_safety": {
        "threshold": -0.003,
        "value": -0.004396667773818728,
    },
    "q2_net_return_safety": {
        "threshold": -0.005,
        "value": -0.010375682982281892,
    },
}


class OpportunityGateFailureDiagnosticError(ValueError):
    """Raised when the immutable Gate v1 evidence does not meet its contract."""


@dataclass(frozen=True)
class OpportunityGateFailureDiagnosticConfig:
    primary_top_k: int = PRIMARY_TOP_K
    primary_horizon: int = 5

    def validate(self) -> None:
        if self.primary_top_k != PRIMARY_TOP_K:
            raise ValueError("Opportunity Gate v1 diagnostics require Top20")
        if self.primary_horizon != 5:
            raise ValueError("Opportunity Gate v1 diagnostics require horizon 5")


class OpportunityGateFailureDiagnostics:
    """Read-only attribution for the already rejected Opportunity Gate v1."""

    def __init__(
        self,
        config: OpportunityGateFailureDiagnosticConfig | None = None,
    ) -> None:
        self.config = config or OpportunityGateFailureDiagnosticConfig()
        self.config.validate()

    @staticmethod
    def input_paths(
        *,
        gate_dir: str | Path = FORMAL_GATE_DIR,
        dataset_path: str | Path = (
            "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv"
        ),
        baseline_oof_path: str | Path = (
            "data/ml/evaluation/unified_oof_predictions.csv"
        ),
        baseline_metadata_path: str | Path = DEFAULT_BASELINE_METADATA,
        baseline_summary_path: str | Path = DEFAULT_BASELINE_SUMMARY,
        executable_dir: str | Path = DEFAULT_EXECUTABLE_DIR,
        archive_manifest_path: str | Path = DEFAULT_ARCHIVE_MANIFEST,
        state_document_path: str | Path = DEFAULT_STATE_DOCUMENT,
    ) -> dict[str, Path]:
        gate = Path(gate_dir)
        executable = Path(executable_dir)
        return {
            **{name: gate / filename for name, filename in REQUIRED_GATE_FILES.items()},
            "dataset": Path(dataset_path),
            "baseline_oof": Path(baseline_oof_path),
            "baseline_metadata": Path(baseline_metadata_path),
            "baseline_summary": Path(baseline_summary_path),
            "executable_outcomes": executable / "executable_symbol_outcomes.csv",
            "executable_metadata": executable / "executable_evaluation_metadata.json",
            "executable_audit": executable / "executable_data_audit.json",
            "executable_contract_manifest": executable / "executable_contract_manifest.json",
            "market_source_manifest": executable / "executable_market_source_manifest.csv",
            "archive_manifest": Path(archive_manifest_path),
            "state_document": Path(state_document_path),
        }

    @staticmethod
    def output_paths(output_dir: str | Path) -> dict[str, Path]:
        root = Path(output_dir)
        return {name: root / filename for name, filename in OUTPUT_NAMES.items()}

    def diagnostic_spec(self) -> dict[str, Any]:
        return {
            "diagnostic_version": DIAGNOSTIC_VERSION,
            "source_candidate_status_required": "rejected",
            "read_only": True,
            "primary_top_k": PRIMARY_TOP_K,
            "sensitivity_top_k": SENSITIVITY_TOP_K,
            "horizon": self.config.primary_horizon,
            "maturity_rule": "outcome_status == completed; pending outcomes are excluded",
            "date_periods": {
                "pre_july": "prediction_date <= 2026-06-30",
                "2026_Q1": "2026-01-01 <= prediction_date <= 2026-03-31",
                "2026_Q2": "2026-04-01 <= prediction_date <= 2026-06-30",
                "diagnostic_july": "2026-07-01 <= prediction_date <= 2026-07-24",
                "non_overlapping_5d": "frozen Gate v1 full_history selections",
                "diagnostic_july_non_overlapping_5d": "frozen Gate v1 diagnostic_july selections",
                "weekly_full_week": "frozen Gate v1 full_week rows",
            },
            "return_definitions": {
                "gross_return_delta": "gate_gross_return - baseline_gross_return",
                "transaction_cost_delta": (
                    "gate_total_transaction_cost - baseline_total_transaction_cost"
                ),
                "net_return_delta": "gate_net_return - baseline_net_return",
                "identity": (
                    "net_return_delta = gross_return_delta - transaction_cost_delta"
                ),
                "beneficial_deleveraging": (
                    "completed and baseline_net_return < 0 and "
                    "gate_net_return > baseline_net_return"
                ),
                "avoided_loss": (
                    "net_return_delta when beneficial_deleveraging, otherwise 0"
                ),
                "harmful_deleveraging": (
                    "completed and baseline_net_return > 0 and "
                    "gate_net_return < baseline_net_return"
                ),
                "missed_upside": (
                    "baseline_net_return - gate_net_return when harmful_deleveraging, "
                    "otherwise 0"
                ),
            },
            "flag_source": "frozen gate_daily_states.csv and opportunity_gate_spec.json",
            "causality_warning": (
                "Flag and state summaries are conditional associations, not causal claims."
            ),
            "primary_conclusion_rules": {
                "transition_cost_primary_supported": (
                    "pre-July positive transaction-cost delta / absolute pre-July "
                    "negative net delta > 0.50"
                ),
                "broad_over_deleveraging_supported": (
                    "pre-July harmful rate >= 0.25; at least 3 negative natural months; "
                    "worst five dates share < 0.60"
                ),
                "concentrated_false_reductions_supported": (
                    "worst five dates share >= 0.60 and harmful deleveraging is "
                    "concentrated in no more than two natural months"
                ),
                "opportunity_weakness_filter_not_effective": (
                    "opportunity-weakness count >= 2 is rare (<= 5% of mature dates) "
                    "or has harmful rate no lower than other dates, and market-stress-only "
                    "REDUCED dates are at least half of all deleveraging triggers"
                ),
                "july_specific_protection_not_generalizable": (
                    "July avoided loss > July missed upside; pre-July or Q2 missed upside "
                    "> avoided loss; and July versus pre-July trigger-composition L1 "
                    "distance >= 0.20"
                ),
                "mixed_failure_mechanism": "two or more named mechanisms are supported",
                "insufficient_evidence": "no named mechanism is supported",
            },
            "prohibited_actions": {
                "gate_rerun_performed": False,
                "threshold_change_performed": False,
                "new_rule_created": False,
                "training_performed": False,
                "shadow_write_performed": False,
                "registry_write_performed": False,
                "production_change_allowed": False,
                "v2_approved": False,
            },
        }

    def run(
        self,
        *,
        dataset_path: str | Path,
        baseline_oof_path: str | Path,
        baseline_metadata_path: str | Path,
        baseline_summary_path: str | Path,
        executable_dir: str | Path,
        gate_dir: str | Path,
        archive_manifest_path: str | Path,
        state_document_path: str | Path,
        output_dir: str | Path,
    ) -> dict[str, Any]:
        output = Path(output_dir).resolve()
        required_output = (PROJECT_ROOT / FORMAL_OUTPUT).resolve()
        if output != required_output:
            raise ValueError(
                "Opportunity Gate failure diagnostics must write exactly to "
                + str(FORMAL_OUTPUT).replace("\\", "/")
            )
        self.ensure_output_available(output)
        inputs = self.input_paths(
            gate_dir=gate_dir,
            dataset_path=dataset_path,
            baseline_oof_path=baseline_oof_path,
            baseline_metadata_path=baseline_metadata_path,
            baseline_summary_path=baseline_summary_path,
            executable_dir=executable_dir,
            archive_manifest_path=archive_manifest_path,
            state_document_path=state_document_path,
        )
        hashes_before = self.existing_hashes(inputs.values())
        contract = self.validate_input_contract(inputs, output_dir=output)

        states = self.read_csv(inputs["gate_states"])
        by_date = self.read_csv(inputs["gate_by_date"])
        by_week = self.read_csv(inputs["gate_by_week"])
        non_overlapping = self.read_csv(inputs["gate_non_overlapping"])
        summary = self.read_json(inputs["gate_summary"])

        date_level = self.build_date_level(by_date, states)
        weekly_level = self.build_date_level(
            by_week,
            states,
            source_date_column="selection_date",
        )
        # The Gate artifact is emitted once per source scope.  Keep that scope
        # separate from the date-derived diagnostic period used below.
        non_overlapping_level = self.build_date_level(
            non_overlapping.rename(columns={"period": "source_period"}),
            states,
            partition_columns=("source_period",),
        )
        period_summary = self.build_period_summary(
            date_level,
            weekly_level,
            non_overlapping_level,
        )
        monthly_summary = self.build_monthly_summary(date_level)
        state_summary = self.build_state_summary(date_level)
        transition_summary = self.build_transition_summary(date_level)
        flag_summary = self.build_flag_summary(date_level, contract["field_mapping"])
        flag_count_matrix = self.build_flag_count_matrix(date_level)
        reason_summary = self.build_reason_code_summary(date_level)
        concentration, runs, concentration_metrics = self.build_concentration_outputs(
            date_level
        )
        july_comparison = self.build_july_comparison(date_level, contract["field_mapping"])
        top10 = self.build_top10_sensitivity(period_summary)
        failed_rules = self.failed_rules_frame(summary)
        conclusion = self.classify_primary_conclusion(
            period_summary=period_summary,
            concentration_metrics=concentration_metrics,
            state_summary=state_summary,
            flag_summary=flag_summary,
            july_comparison=july_comparison,
        )

        self.verify_hashes(hashes_before, inputs.values())
        paths = self.output_paths(output)
        output.mkdir(parents=True, exist_ok=False)
        spec = self.diagnostic_spec()
        atomic_write_json(paths["spec"], spec)
        atomic_write_json(paths["input_contract"], contract)
        atomic_write_json(paths["hashes_before"], hashes_before)
        atomic_write_csv(paths["failed_rules"], failed_rules)
        atomic_write_csv(paths["date_level"], date_level)
        atomic_write_csv(paths["period"], period_summary)
        atomic_write_csv(paths["monthly"], monthly_summary)
        atomic_write_csv(paths["state"], state_summary)
        atomic_write_csv(paths["transition"], transition_summary)
        atomic_write_csv(paths["flag"], flag_summary)
        atomic_write_csv(paths["flag_count"], flag_count_matrix)
        atomic_write_csv(paths["reason"], reason_summary)
        atomic_write_csv(paths["concentration"], concentration)
        atomic_write_csv(paths["harmful_runs"], runs)
        atomic_write_csv(paths["july_comparison"], july_comparison)
        atomic_write_csv(paths["top10"], top10)

        summary_payload = {
            "diagnostic_version": DIAGNOSTIC_VERSION,
            "diagnostic_status": "completed_read_only",
            "primary_conclusion": conclusion["primary_conclusion"],
            "primary_conclusion_evidence": conclusion,
            "source_candidate_status": summary["candidate_status"],
            "failed_acceptance_rules": self.records(failed_rules),
            "top20_period_summary": self.records(
                period_summary.loc[period_summary["top_k"].eq(PRIMARY_TOP_K)]
            ),
            "training_performed": False,
            "gate_rerun_performed": False,
            "threshold_change_performed": False,
            "new_rule_created": False,
            "shadow_write_performed": False,
            "registry_write_performed": False,
            "production_change_allowed": False,
            "v2_approved": False,
            "independent_validation_boundary": {
                "diagnostic_july_is_design_and_diagnostic_period": True,
                "future_independent_validation_required": True,
                "new_rule_not_approved": True,
            },
        }
        atomic_write_json(paths["summary"], summary_payload)
        hashes_after = self.existing_hashes(inputs.values())
        if hashes_after != hashes_before:
            raise RuntimeError("Opportunity Gate failure diagnostics changed a protected input")
        atomic_write_json(paths["hashes_after"], hashes_after)
        metadata = {
            "diagnostic_version": DIAGNOSTIC_VERSION,
            "diagnostic_status": "completed_read_only",
            "primary_conclusion": conclusion["primary_conclusion"],
            "source_candidate_status": "rejected",
            "input_contract": contract,
            "input_hashes_before": hashes_before,
            "input_hashes_after": hashes_after,
            "protected_inputs_unchanged": hashes_before == hashes_after,
            "output_files": {key: str(path) for key, path in paths.items()},
            "output_hashes": {
                key: file_sha256(path)
                for key, path in paths.items()
                if key != "metadata" and path.is_file()
            },
            "retraining_performed": False,
            "gate_rerun_performed": False,
            "threshold_change_performed": False,
            "new_rule_created": False,
            "shadow_write_performed": False,
            "registry_write_performed": False,
            "production_change_allowed": False,
            "v2_approved": False,
            "network_access_used": False,
        }
        atomic_write_json(paths["metadata"], metadata)
        return {
            "summary": summary_payload,
            "metadata": metadata,
            "date_level": date_level,
            "period": period_summary,
        }

    def validate_input_contract(
        self,
        paths: Mapping[str, Path],
        *,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        missing = [name for name, path in paths.items() if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError("diagnostic inputs are missing: " + ", ".join(sorted(missing)))
        if output_dir is not None and Path(output_dir).exists():
            raise FileExistsError("Opportunity Gate v1 failure diagnostic output already exists")

        summary = self.read_json(paths["gate_summary"])
        metadata = self.read_json(paths["gate_metadata"])
        input_contract = self.read_json(paths["gate_input_contract"])
        spec = self.read_json(paths["gate_spec"])
        acceptance_spec = self.read_json(paths["gate_acceptance_spec"])
        config_hash = self.read_json(paths["gate_config_hash"])
        archive = self.read_json(paths["archive_manifest"])
        failed_rules = self.validate_gate_summary(summary)
        gate_checks = self.validate_gate_artifact_hashes(paths, metadata)
        source_checks = self.validate_source_hashes(paths, input_contract)
        source_schema_checks = self.validate_gate_source_schema(
            paths,
            acceptance_spec=acceptance_spec,
            config_hash=config_hash,
            metadata=metadata,
        )

        executable_metadata = self.read_json(paths["executable_metadata"])
        frozen = validate_frozen_contract_manifest(
            paths["executable_contract_manifest"],
            outcomes_path=paths["executable_outcomes"],
            metadata_path=paths["executable_metadata"],
            audit_path=paths["executable_audit"],
            baseline_oof_path=paths["baseline_oof"],
            current_market_data_hash=executable_metadata.get("market_data_hash"),
        )
        if not frozen.get("frozen_outcomes_contract_valid"):
            raise OpportunityGateFailureDiagnosticError(
                "Frozen Executable Contract A is invalid: "
                + ", ".join(frozen.get("validation_errors", []))
            )

        field_mapping = list(metadata.get("field_mapping") or spec.get("field_mapping") or [])
        if len(field_mapping) != 7:
            raise OpportunityGateFailureDiagnosticError("Gate v1 must retain exactly seven frozen flag mappings")
        archive_checks = {
            "archive_phase_completed": (
                archive.get("archive_identity", {}).get("research_phase_status")
                == "completed"
            ),
            "archive_baseline_unchanged": bool(
                archive.get("final_boundaries", {}).get("baseline_unchanged")
            ),
            "archive_production_change_not_approved": (
                archive.get("final_boundaries", {}).get("production_change_approved")
                is False
            ),
        }
        state_text = paths["state_document"].read_text(encoding="utf-8")
        state_checks = {
            "state_records_gate_rejected": "Opportunity Gate v1" in state_text
            and "rejected" in state_text,
            "state_records_no_production_change": (
                "production" in state_text.lower()
                and "approved" in state_text.lower()
            ),
        }
        checks = {
            **gate_checks,
            **source_checks,
            **source_schema_checks,
            **archive_checks,
            **state_checks,
            "frozen_executable_parity_passed": (
                summary.get("frozen_executable_parity") == "passed"
            ),
            "gate_protected_inputs_unchanged": (
                metadata.get("protected_inputs_unchanged") is True
                and summary.get("protected_inputs_unchanged") is True
            ),
            "gate_never_trained": metadata.get("training_performed") is False,
            "gate_never_wrote_shadow": metadata.get("shadow_write_performed") is False,
            "gate_never_wrote_production": metadata.get("production_write_performed") is False,
        }
        failed = sorted(name for name, passed in checks.items() if not passed)
        if failed:
            raise OpportunityGateFailureDiagnosticError(
                "Opportunity Gate v1 failure diagnostic contract failed: " + ", ".join(failed)
            )
        return {
            "source_gate_dir": str(paths["gate_summary"].parent),
            "source_candidate_status": summary["candidate_status"],
            "accepted_summary_contract": {
                "evaluation_mode": summary["evaluation_mode"],
                "selected_prediction_date_count": summary["selected_prediction_date_count"],
                "passed_rule_count": summary["acceptance"]["passed_rule_count"],
                "failed_rule_count": summary["acceptance"]["failed_rule_count"],
                "inconclusive_rule_count": summary["acceptance"]["inconclusive_rule_count"],
            },
            "failed_rules": failed_rules,
            "field_mapping": field_mapping,
            "frozen_contract": frozen,
            "checks": checks,
            "read_only": True,
        }

    @staticmethod
    def validate_gate_source_schema(
        paths: Mapping[str, Path],
        *,
        acceptance_spec: Mapping[str, Any],
        config_hash: Mapping[str, Any],
        metadata: Mapping[str, Any],
    ) -> dict[str, bool]:
        states = OpportunityGateFailureDiagnostics.read_csv(paths["gate_states"])
        by_date = OpportunityGateFailureDiagnostics.read_csv(paths["gate_by_date"])
        by_week = OpportunityGateFailureDiagnostics.read_csv(paths["gate_by_week"])
        by_period = OpportunityGateFailureDiagnostics.read_csv(paths["gate_by_period"])
        non_overlapping = OpportunityGateFailureDiagnostics.read_csv(paths["gate_non_overlapping"])
        top10 = OpportunityGateFailureDiagnostics.read_csv(paths["gate_top10"])
        audit = OpportunityGateFailureDiagnostics.read_csv(paths["gate_threshold_audit"])
        required_state_columns = {
            "prediction_date", "exposure_state", "market_stress_count",
            "opportunity_weakness_count", "reason_codes",
        }
        required_performance_columns = {
            "prediction_date", "horizon", "top_k", "outcome_status",
            "baseline_gross_return", "gate_gross_return",
            "baseline_total_transaction_cost", "gate_total_transaction_cost",
            "baseline_net_return", "gate_net_return",
        }
        return {
            "gate_acceptance_spec_is_nonempty": bool(acceptance_spec.get("thresholds")),
            "gate_config_hash_matches_metadata": (
                config_hash.get("config_hash") == metadata.get("config_hash")
            ),
            "gate_states_schema_valid": required_state_columns.issubset(states.columns),
            "gate_states_prediction_date_unique": not states.duplicated(["prediction_date"]).any(),
            "gate_by_date_schema_valid": required_performance_columns.issubset(by_date.columns),
            "gate_by_week_schema_valid": required_performance_columns.issubset(by_week.columns)
            and "selection_date" in by_week.columns,
            "gate_by_period_has_top20_and_top10": {10, 20}.issubset(
                set(pd.to_numeric(by_period.get("top_k", pd.Series(dtype=float)), errors="coerce").dropna().astype(int))
            ),
            "gate_non_overlapping_schema_valid": required_performance_columns.issubset(non_overlapping.columns)
            and "period" in non_overlapping.columns,
            "gate_top10_is_sensitivity_output": set(
                pd.to_numeric(top10.get("top_k", pd.Series(dtype=float)), errors="coerce").dropna().astype(int)
            ) == {10},
            "gate_threshold_audit_no_training": "training_performed" in audit.columns
            and not audit["training_performed"].fillna(True).astype(bool).any(),
        }

    @staticmethod
    def validate_gate_summary(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
        acceptance = summary.get("acceptance") or {}
        checks = {
            "candidate_status_rejected": summary.get("candidate_status") == "rejected",
            "evaluation_mode_full": summary.get("evaluation_mode") == "full",
            "selected_prediction_dates_199": summary.get("selected_prediction_date_count") == 199,
            "ranking_unmodified": summary.get("baseline_ranking_modified") is False,
            "training_not_performed": summary.get("training_performed") is False,
            "protected_inputs_unchanged": summary.get("protected_inputs_unchanged") is True,
            "frozen_executable_parity_passed": summary.get("frozen_executable_parity") == "passed",
            "shadow_not_written": summary.get("shadow_write_performed") is False,
            "production_not_allowed": summary.get("production_change_allowed") is False,
            "passed_rule_count_13": acceptance.get("passed_rule_count") == 13,
            "failed_rule_count_2": acceptance.get("failed_rule_count") == 2,
            "inconclusive_rule_count_0": acceptance.get("inconclusive_rule_count") == 0,
        }
        rule_rows = list(acceptance.get("rules") or [])
        failed = {str(row.get("name")): row for row in rule_rows if row.get("passed") is False}
        checks["failed_rule_names_exact"] = set(failed) == set(EXPECTED_FAILED_RULES)
        for name, expected in EXPECTED_FAILED_RULES.items():
            row = failed.get(name, {})
            checks[f"{name}_threshold_matches"] = np.isclose(
                pd.to_numeric(row.get("threshold"), errors="coerce"),
                expected["threshold"], atol=1e-15, rtol=0.0,
            )
            checks[f"{name}_value_matches"] = np.isclose(
                pd.to_numeric(row.get("value"), errors="coerce"),
                expected["value"], atol=1e-15, rtol=0.0,
            )
        blockers = sorted(name for name, passed in checks.items() if not passed)
        if blockers:
            raise OpportunityGateFailureDiagnosticError(
                "Gate v1 is not the expected rejected Full artifact: " + ", ".join(blockers)
            )
        return [
            {
                "name": name,
                "operator": row.get("operator"),
                "threshold": row.get("threshold"),
                "value": row.get("value"),
                "passed": False,
            }
            for name, row in sorted(failed.items())
        ]

    @staticmethod
    def validate_gate_artifact_hashes(
        paths: Mapping[str, Path],
        metadata: Mapping[str, Any],
    ) -> dict[str, bool]:
        output_hashes = dict(metadata.get("output_hashes") or {})
        name_mapping = {
            "spec": "gate_spec",
            "acceptance_spec": "gate_acceptance_spec",
            "config_hash": "gate_config_hash",
            "input_contract": "gate_input_contract",
            "states": "gate_states",
            "by_date": "gate_by_date",
            "by_week": "gate_by_week",
            "by_period": "gate_by_period",
            "non_overlapping": "gate_non_overlapping",
            "top10": "gate_top10",
            "threshold_audit": "gate_threshold_audit",
            "summary": "gate_summary",
        }
        return {
            f"gate_artifact_hash_{name}_matches": (
                output_hashes.get(name) == file_sha256(paths[path_name])
            )
            for name, path_name in name_mapping.items()
        }

    @staticmethod
    def validate_source_hashes(
        paths: Mapping[str, Path],
        input_contract: Mapping[str, Any],
    ) -> dict[str, bool]:
        expected = dict(input_contract.get("input_hashes") or {})
        aliases = {
            "dataset": "dataset",
            "baseline_oof": "baseline_oof",
            "baseline_metadata": "baseline_metadata",
            "baseline_summary": "baseline_summary",
            "outcomes": "executable_outcomes",
            "metadata": "executable_metadata",
            "audit": "executable_audit",
            "manifest": "executable_contract_manifest",
            "market_source_manifest": "market_source_manifest",
        }
        return {
            f"gate_source_hash_{expected_name}_matches": (
                expected.get(expected_name) == file_sha256(paths[path_name])
            )
            for expected_name, path_name in aliases.items()
        }

    def build_date_level(
        self,
        source: pd.DataFrame,
        states: pd.DataFrame,
        *,
        source_date_column: str = "prediction_date",
        partition_columns: tuple[str, ...] = (),
    ) -> pd.DataFrame:
        required = {
            source_date_column, "top_k", "horizon", "outcome_status",
            "baseline_gross_return", "gate_gross_return",
            "baseline_total_transaction_cost", "gate_total_transaction_cost",
            "baseline_net_return", "gate_net_return",
            "baseline_cash_weight", "gate_cash_weight",
            "baseline_total_turnover", "gate_total_turnover",
            "exposure_state", "exposure", "gate_eligible",
            "market_stress_count", "opportunity_weakness_count", "reason_codes",
        }
        missing = sorted(required.difference(source.columns))
        if missing:
            raise OpportunityGateFailureDiagnosticError(
                "Gate performance frame is missing columns: " + ", ".join(missing)
            )
        missing_partitions = sorted(set(partition_columns).difference(source.columns))
        if missing_partitions:
            raise OpportunityGateFailureDiagnosticError(
                "Gate performance frame is missing partition columns: "
                + ", ".join(missing_partitions)
            )
        state_required = {"prediction_date", "exposure_state", "exposure", "gate_eligible"}
        missing_state = sorted(state_required.difference(states.columns))
        if missing_state:
            raise OpportunityGateFailureDiagnosticError(
                "Gate state frame is missing columns: " + ", ".join(missing_state)
            )
        state = states.copy()
        state["prediction_date"] = self.normalized_dates(state["prediction_date"])
        if state.duplicated(["prediction_date"]).any():
            raise OpportunityGateFailureDiagnosticError("gate_daily_states has duplicate prediction dates")
        frame = source.copy()
        frame["prediction_date"] = self.normalized_dates(frame[source_date_column])
        frame = frame.loc[
            frame["top_k"].isin((PRIMARY_TOP_K, SENSITIVITY_TOP_K))
            & pd.to_numeric(frame["horizon"], errors="coerce").eq(self.config.primary_horizon)
        ].copy()
        key_columns = [*partition_columns, "prediction_date", "top_k"]
        if frame.duplicated(key_columns).any():
            raise OpportunityGateFailureDiagnosticError(
                "Gate performance frame has duplicate " + "/".join(key_columns) + " rows"
            )
        state_columns = [column for column in state.columns if column != "prediction_date"]
        duplicate_state_columns = [column for column in state_columns if column in frame.columns]
        for column in duplicate_state_columns:
            left = frame[column]
            right = frame[["prediction_date"]].merge(
                state[["prediction_date", column]], on="prediction_date", how="left"
            )[column]
            if not self.series_equivalent(left, right):
                raise OpportunityGateFailureDiagnosticError(
                    f"Gate state mismatch between daily states and performance output: {column}"
                )
        frame = frame.drop(columns=duplicate_state_columns, errors="ignore")
        frame = frame.merge(state, on="prediction_date", how="left", validate="many_to_one")
        if frame["exposure_state"].isna().any():
            raise OpportunityGateFailureDiagnosticError("performance rows lack a frozen Gate state")
        for column in (
            "baseline_gross_return", "gate_gross_return",
            "baseline_total_transaction_cost", "gate_total_transaction_cost",
            "baseline_net_return", "gate_net_return",
            "baseline_cash_weight", "gate_cash_weight",
            "baseline_total_turnover", "gate_total_turnover",
        ):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["period"] = frame["prediction_date"].map(self.primary_period_label)
        frame["month"] = frame["prediction_date"].dt.to_period("M").astype(str)
        frame["completed"] = frame["outcome_status"].astype(str).eq("completed")
        frame["gross_return_delta"] = frame["gate_gross_return"] - frame["baseline_gross_return"]
        frame["transaction_cost_delta"] = (
            frame["gate_total_transaction_cost"] - frame["baseline_total_transaction_cost"]
        )
        frame["net_return_delta"] = frame["gate_net_return"] - frame["baseline_net_return"]
        mature = frame["completed"] & frame["net_return_delta"].notna()
        identity_ok = np.isclose(
            frame.loc[mature, "net_return_delta"],
            frame.loc[mature, "gross_return_delta"] - frame.loc[mature, "transaction_cost_delta"],
            atol=1e-12,
            rtol=0.0,
        )
        if not bool(np.all(identity_ok)):
            raise OpportunityGateFailureDiagnosticError("Gate gross/cost/net identity failed")
        frame["beneficial_deleveraging"] = (
            mature
            & frame["baseline_net_return"].lt(0)
            & frame["gate_net_return"].gt(frame["baseline_net_return"])
        )
        frame["harmful_deleveraging"] = (
            mature
            & frame["baseline_net_return"].gt(0)
            & frame["gate_net_return"].lt(frame["baseline_net_return"])
        )
        frame["avoided_loss"] = np.where(
            frame["beneficial_deleveraging"], frame["net_return_delta"], 0.0
        )
        frame["missed_upside"] = np.where(
            frame["harmful_deleveraging"], -frame["net_return_delta"], 0.0
        )
        frame["deleveraging_classification"] = np.select(
            [
                ~mature,
                frame["beneficial_deleveraging"],
                frame["harmful_deleveraging"],
                mature & frame["baseline_net_return"].le(0) & frame["gate_net_return"].le(0),
                mature & frame["baseline_net_return"].ge(0) & frame["gate_net_return"].ge(0),
            ],
            [
                "pending_or_incomplete",
                "beneficial_deleveraging",
                "harmful_deleveraging",
                "both_nonpositive_other",
                "both_nonnegative_other",
            ],
            default="mixed_or_equal",
        )
        group_columns = [*partition_columns, "top_k"]
        frame = frame.sort_values([*partition_columns, "top_k", "prediction_date"]).reset_index(drop=True)
        frame["previous_exposure_state"] = frame.groupby(group_columns)["exposure_state"].shift()
        frame["state_transition"] = np.where(
            frame["previous_exposure_state"].isna(),
            "initial",
            frame["previous_exposure_state"].astype(str) + " -> " + frame["exposure_state"].astype(str),
        )
        frame["state_switch"] = (
            frame["previous_exposure_state"].notna()
            & frame["previous_exposure_state"].ne(frame["exposure_state"])
        )
        for window in (5, 10):
            frame[f"rolling_{window}_prediction_date_net_return_delta"] = (
                frame.groupby(group_columns, group_keys=False)["net_return_delta"]
                .transform(lambda series: series.where(frame.loc[series.index, "completed"]).rolling(window, min_periods=1).mean())
            )
        return frame

    def build_period_summary(
        self,
        daily: pd.DataFrame,
        weekly: pd.DataFrame,
        non_overlapping: pd.DataFrame,
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        if "source_period" not in non_overlapping.columns:
            raise OpportunityGateFailureDiagnosticError(
                "non-overlapping performance frame is missing source_period"
            )
        dates = pd.to_datetime(daily["prediction_date"])
        scopes = {
            "full_history": pd.Series(True, index=daily.index),
            "pre_july": dates.le(PRE_JULY_END),
            "2026_Q1": dates.between("2026-01-01", "2026-03-31"),
            "2026_Q2": dates.between("2026-04-01", "2026-06-30"),
            "diagnostic_july": dates.between(DIAGNOSTIC_JULY_START, DIAGNOSTIC_JULY_END),
        }
        for top_k in (PRIMARY_TOP_K, SENSITIVITY_TOP_K):
            top = daily.loc[daily["top_k"].eq(top_k)]
            for name, mask in scopes.items():
                frames.append(self.metric_summary(top.loc[mask.loc[top.index]], name, top_k, "daily"))
            for name in ("non_overlapping_5d", "diagnostic_july_non_overlapping_5d"):
                selected = non_overlapping.loc[
                    non_overlapping["top_k"].eq(top_k)
                    & non_overlapping["source_period"].eq(
                        "full_history" if name == "non_overlapping_5d" else "diagnostic_july"
                    )
                ]
                frames.append(self.metric_summary(selected, name, top_k, "non_overlapping"))
            selected_weekly = weekly.loc[
                weekly["top_k"].eq(top_k)
                & weekly.get("week_type", pd.Series(index=weekly.index, dtype="string")).eq("full_week")
            ]
            frames.append(self.metric_summary(selected_weekly, "weekly_full_week", top_k, "weekly"))
        return pd.DataFrame(frames)

    def build_monthly_summary(self, frame: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for month, subset in frame.loc[frame["top_k"].eq(PRIMARY_TOP_K)].groupby("month", sort=True):
            rows.append(self.metric_summary(subset, str(month), PRIMARY_TOP_K, "natural_month"))
        return pd.DataFrame(rows)

    def metric_summary(
        self,
        frame: pd.DataFrame,
        period: str,
        top_k: int,
        source: str,
    ) -> dict[str, Any]:
        completed = frame.loc[frame.get("completed", pd.Series(False, index=frame.index)).astype(bool)].copy()
        state_counts = completed["exposure_state"].value_counts() if not completed.empty else pd.Series(dtype=int)
        net_delta = completed.get("net_return_delta", pd.Series(dtype=float))
        negative_abs = float(-net_delta.loc[net_delta.lt(0)].sum()) if not net_delta.empty else 0.0
        avoided = float(completed.get("avoided_loss", pd.Series(dtype=float)).sum())
        missed = float(completed.get("missed_upside", pd.Series(dtype=float)).sum())
        switch = completed.get("state_switch", pd.Series(False, dtype=bool)).astype(bool)
        baseline_turnover = self.mean(completed, "baseline_total_turnover")
        gate_turnover = self.mean(completed, "gate_total_turnover")
        return {
            "period": period,
            "source": source,
            "top_k": top_k,
            "date_count": int(len(completed)),
            "all_row_count": int(len(frame)),
            "pending_or_incomplete_count": int(len(frame) - len(completed)),
            "gate_eligible_count": int(completed.get("gate_eligible", pd.Series(False, dtype=bool)).astype(bool).sum()),
            "gate_eligible_rate": self.rate(completed.get("gate_eligible", pd.Series(dtype=bool))),
            "full_count": int(state_counts.get("FULL", 0)),
            "full_rate": self.rate(completed.get("exposure_state", pd.Series(dtype="string")).eq("FULL")),
            "reduced_count": int(state_counts.get("REDUCED", 0)),
            "reduced_rate": self.rate(completed.get("exposure_state", pd.Series(dtype="string")).eq("REDUCED")),
            "cash_count": int(state_counts.get("CASH", 0)),
            "cash_rate": self.rate(completed.get("exposure_state", pd.Series(dtype="string")).eq("CASH")),
            "baseline_avg_gross_return": self.mean(completed, "baseline_gross_return"),
            "gate_avg_gross_return": self.mean(completed, "gate_gross_return"),
            "gross_return_delta": self.mean(completed, "gross_return_delta"),
            "baseline_avg_transaction_cost": self.mean(completed, "baseline_total_transaction_cost"),
            "gate_avg_transaction_cost": self.mean(completed, "gate_total_transaction_cost"),
            "transaction_cost_delta": self.mean(completed, "transaction_cost_delta"),
            "baseline_avg_net_return": self.mean(completed, "baseline_net_return"),
            "gate_avg_net_return": self.mean(completed, "gate_net_return"),
            "net_return_delta": self.mean(completed, "net_return_delta"),
            "baseline_avg_cash_weight": self.mean(completed, "baseline_cash_weight"),
            "gate_avg_cash_weight": self.mean(completed, "gate_cash_weight"),
            "baseline_avg_turnover": baseline_turnover,
            "gate_avg_turnover": gate_turnover,
            "turnover_delta": (
                None if baseline_turnover is None or gate_turnover is None
                else gate_turnover - baseline_turnover
            ),
            "baseline_positive_date_count": int(completed.get("baseline_net_return", pd.Series(dtype=float)).gt(0).sum()),
            "gate_positive_date_count": int(completed.get("gate_net_return", pd.Series(dtype=float)).gt(0).sum()),
            "beneficial_deleveraging_count": int(completed.get("beneficial_deleveraging", pd.Series(dtype=bool)).astype(bool).sum()),
            "beneficial_deleveraging_rate": self.rate(completed.get("beneficial_deleveraging", pd.Series(dtype=bool))),
            "harmful_deleveraging_count": int(completed.get("harmful_deleveraging", pd.Series(dtype=bool)).astype(bool).sum()),
            "harmful_deleveraging_rate": self.rate(completed.get("harmful_deleveraging", pd.Series(dtype=bool))),
            "total_avoided_loss": avoided,
            "total_missed_upside": missed,
            "avoided_loss_to_missed_upside_ratio": (avoided / missed) if missed > 0 else None,
            "state_switch_count": int(switch.sum()),
            "state_switch_rate": self.rate(switch),
            "switch_date_net_return_delta": self.mean(completed.loc[switch], "net_return_delta"),
            "non_switch_date_net_return_delta": self.mean(completed.loc[~switch], "net_return_delta"),
            "negative_net_return_delta_total_absolute": negative_abs,
            "positive_transaction_cost_delta_total": float(
                completed.get("transaction_cost_delta", pd.Series(dtype=float)).clip(lower=0).sum()
            ),
        }

    def build_state_summary(self, frame: pd.DataFrame) -> pd.DataFrame:
        rows = []
        completed = frame.loc[frame["completed"]]
        for top_k in (PRIMARY_TOP_K, SENSITIVITY_TOP_K):
            top = completed.loc[completed["top_k"].eq(top_k)]
            for state in ("FULL", "REDUCED", "CASH"):
                subset = top.loc[top["exposure_state"].eq(state)]
                rows.append({
                    "top_k": top_k,
                    "exposure_state": state,
                    "count": int(len(subset)),
                    "average_baseline_net_return": self.mean(subset, "baseline_net_return"),
                    "average_gate_net_return": self.mean(subset, "gate_net_return"),
                    "average_net_return_delta": self.mean(subset, "net_return_delta"),
                    "positive_baseline_return_rate": self.rate(subset.get("baseline_net_return", pd.Series(dtype=float)).gt(0)),
                    "beneficial_deleveraging_rate": self.rate(subset.get("beneficial_deleveraging", pd.Series(dtype=bool))),
                    "harmful_deleveraging_rate": self.rate(subset.get("harmful_deleveraging", pd.Series(dtype=bool))),
                    "average_gate_turnover": self.mean(subset, "gate_total_turnover"),
                    "average_gate_transaction_cost": self.mean(subset, "gate_total_transaction_cost"),
                    "total_missed_upside": float(subset.get("missed_upside", pd.Series(dtype=float)).sum()),
                    "total_avoided_loss": float(subset.get("avoided_loss", pd.Series(dtype=float)).sum()),
                })
        return pd.DataFrame(rows)

    def build_transition_summary(self, frame: pd.DataFrame) -> pd.DataFrame:
        rows = []
        completed = frame.loc[frame["completed"]]
        transitions = (
            "FULL -> REDUCED", "REDUCED -> FULL", "REDUCED -> CASH",
            "CASH -> REDUCED", "FULL -> CASH", "CASH -> FULL", "no change",
        )
        for top_k in (PRIMARY_TOP_K, SENSITIVITY_TOP_K):
            top = completed.loc[completed["top_k"].eq(top_k)].copy()
            top["transition_bucket"] = np.where(
                top["state_switch"], top["state_transition"], "no change"
            )
            for transition in transitions:
                subset = top.loc[top["transition_bucket"].eq(transition)]
                rows.append({
                    "top_k": top_k,
                    "transition": transition,
                    "transition_count": int(len(subset)),
                    "average_transaction_cost_delta": self.mean(subset, "transaction_cost_delta"),
                    "average_gross_return_delta": self.mean(subset, "gross_return_delta"),
                    "average_net_return_delta": self.mean(subset, "net_return_delta"),
                    "total_transaction_cost_delta": float(subset.get("transaction_cost_delta", pd.Series(dtype=float)).sum()),
                    "total_gross_return_delta": float(subset.get("gross_return_delta", pd.Series(dtype=float)).sum()),
                    "total_net_return_delta": float(subset.get("net_return_delta", pd.Series(dtype=float)).sum()),
                })
        return pd.DataFrame(rows)

    def build_flag_summary(
        self,
        frame: pd.DataFrame,
        mapping: Iterable[Mapping[str, Any]],
    ) -> pd.DataFrame:
        rows = []
        top = frame.loc[frame["top_k"].eq(PRIMARY_TOP_K) & frame["completed"]]
        scopes = self.named_scopes(top)
        for scope_name, scope in scopes.items():
            for item in mapping:
                flag = str(item["flag"])
                if flag not in scope.columns:
                    raise OpportunityGateFailureDiagnosticError(f"frozen Gate flag is absent: {flag}")
                active = scope[flag].fillna(False).astype(bool)
                for active_value, subset in ((True, scope.loc[active]), (False, scope.loc[~active])):
                    rows.append({
                        "period": scope_name,
                        "flag": flag,
                        "concept": item["concept"],
                        "flag_group": item["group"],
                        "flag_active": active_value,
                        "date_count": int(len(subset)),
                        "activation_count": int(active.sum()) if active_value else int((~active).sum()),
                        "activation_rate": self.rate(active) if active_value else self.rate(~active),
                        "average_net_return_delta": self.mean(subset, "net_return_delta"),
                        "beneficial_deleveraging_rate": self.rate(subset.get("beneficial_deleveraging", pd.Series(dtype=bool))),
                        "harmful_deleveraging_rate": self.rate(subset.get("harmful_deleveraging", pd.Series(dtype=bool))),
                        "total_avoided_loss": float(subset.get("avoided_loss", pd.Series(dtype=float)).sum()),
                        "total_missed_upside": float(subset.get("missed_upside", pd.Series(dtype=float)).sum()),
                    })
        return pd.DataFrame(rows)

    def build_flag_count_matrix(self, frame: pd.DataFrame) -> pd.DataFrame:
        rows = []
        top = frame.loc[frame["top_k"].eq(PRIMARY_TOP_K) & frame["completed"]]
        for period, scope in self.named_scopes(top).items():
            for count in range(5):
                subset = scope.loc[pd.to_numeric(scope["market_stress_count"], errors="coerce").eq(count)]
                rows.append(self.count_summary(period, "market_stress_count", count, None, subset, len(scope)))
            for count in range(4):
                subset = scope.loc[pd.to_numeric(scope["opportunity_weakness_count"], errors="coerce").eq(count)]
                rows.append(self.count_summary(period, "opportunity_weakness_count", None, count, subset, len(scope)))
            for market_count in range(5):
                for opportunity_count in range(4):
                    subset = scope.loc[
                        pd.to_numeric(scope["market_stress_count"], errors="coerce").eq(market_count)
                        & pd.to_numeric(scope["opportunity_weakness_count"], errors="coerce").eq(opportunity_count)
                    ]
                    rows.append(self.count_summary(period, "joint", market_count, opportunity_count, subset, len(scope)))
        return pd.DataFrame(rows)

    def count_summary(
        self,
        period: str,
        record_type: str,
        market_count: int | None,
        opportunity_count: int | None,
        subset: pd.DataFrame,
        denominator: int,
    ) -> dict[str, Any]:
        return {
            "period": period,
            "record_type": record_type,
            "market_stress_count": market_count,
            "opportunity_weakness_count": opportunity_count,
            "date_count": int(len(subset)),
            "date_rate": (len(subset) / denominator) if denominator else None,
            "average_net_return_delta": self.mean(subset, "net_return_delta"),
            "beneficial_deleveraging_rate": self.rate(subset.get("beneficial_deleveraging", pd.Series(dtype=bool))),
            "harmful_deleveraging_rate": self.rate(subset.get("harmful_deleveraging", pd.Series(dtype=bool))),
            "total_avoided_loss": float(subset.get("avoided_loss", pd.Series(dtype=float)).sum()),
            "total_missed_upside": float(subset.get("missed_upside", pd.Series(dtype=float)).sum()),
        }

    def build_reason_code_summary(self, frame: pd.DataFrame) -> pd.DataFrame:
        rows = []
        top = frame.loc[frame["top_k"].eq(PRIMARY_TOP_K) & frame["completed"]]
        for period, scope in self.named_scopes(top).items():
            for reason, subset in scope.groupby(scope["reason_codes"].fillna(""), dropna=False, sort=True):
                rows.append({
                    "period": period,
                    "reason_code_combination": str(reason),
                    "date_count": int(len(subset)),
                    "date_rate": self.rate(pd.Series(True, index=subset.index), denominator=len(scope)),
                    "average_net_return_delta": self.mean(subset, "net_return_delta"),
                    "beneficial_deleveraging_rate": self.rate(subset.get("beneficial_deleveraging", pd.Series(dtype=bool))),
                    "harmful_deleveraging_rate": self.rate(subset.get("harmful_deleveraging", pd.Series(dtype=bool))),
                    "total_avoided_loss": float(subset.get("avoided_loss", pd.Series(dtype=float)).sum()),
                    "total_missed_upside": float(subset.get("missed_upside", pd.Series(dtype=float)).sum()),
                })
        return pd.DataFrame(rows)

    def build_concentration_outputs(
        self,
        frame: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
        top = frame.loc[frame["top_k"].eq(PRIMARY_TOP_K) & frame["completed"]].copy()
        rows: list[dict[str, Any]] = []
        runs: list[dict[str, Any]] = []
        metrics: dict[str, dict[str, Any]] = {}
        for period, scope in {
            "pre_july": top.loc[top["prediction_date"].le(PRE_JULY_END)],
            "2026_Q2": top.loc[top["prediction_date"].between("2026-04-01", "2026-06-30")],
        }.items():
            scoped = scope.sort_values("prediction_date").copy()
            negatives = scoped.loc[scoped["net_return_delta"].lt(0)].sort_values("net_return_delta")
            total_negative = float(-negatives["net_return_delta"].sum())
            worst_five_share = None
            for size in (1, 3, 5, 10):
                worst = negatives.head(size)
                amount = float(-worst["net_return_delta"].sum())
                share = (amount / total_negative) if total_negative > 0 else None
                if size == 5:
                    worst_five_share = share
                rows.append({
                    "record_type": "worst_negative_dates",
                    "period": period,
                    "top_n": size,
                    "prediction_date": None,
                    "month": None,
                    "date_count": int(len(worst)),
                    "net_return_delta": float(worst["net_return_delta"].sum()),
                    "negative_net_return_delta_absolute": amount,
                    "share_of_total_negative_net_return_delta": share,
                    "harmful_deleveraging_count": int(worst["harmful_deleveraging"].sum()),
                })
            monthly = scoped.groupby("month", sort=True)
            negative_month_count = 0
            for month, subset in monthly:
                monthly_delta = float(subset["net_return_delta"].mean()) if not subset.empty else None
                if monthly_delta is not None and monthly_delta < 0:
                    negative_month_count += 1
                rows.append({
                    "record_type": "monthly_net_delta",
                    "period": period,
                    "top_n": None,
                    "prediction_date": None,
                    "month": month,
                    "date_count": int(len(subset)),
                    "net_return_delta": monthly_delta,
                    "negative_net_return_delta_absolute": float(-subset.loc[subset["net_return_delta"].lt(0), "net_return_delta"].sum()),
                    "share_of_total_negative_net_return_delta": None,
                    "harmful_deleveraging_count": int(subset["harmful_deleveraging"].sum()),
                })
            for window in (5, 10):
                rolling = scoped["net_return_delta"].rolling(window, min_periods=1).mean()
                for date, value in zip(scoped["prediction_date"], rolling, strict=True):
                    rows.append({
                        "record_type": "rolling_net_delta",
                        "period": period,
                        "top_n": window,
                        "prediction_date": date.date().isoformat(),
                        "month": date.to_period("M").strftime("%Y-%m"),
                        "date_count": None,
                        "net_return_delta": float(value),
                        "negative_net_return_delta_absolute": None,
                        "share_of_total_negative_net_return_delta": None,
                        "harmful_deleveraging_count": None,
                    })
            harmful = scoped["harmful_deleveraging"].astype(bool)
            run_group = (harmful.ne(harmful.shift())).cumsum()
            harmful_months: set[str] = set()
            for _, run in scoped.loc[harmful].groupby(run_group.loc[harmful], sort=False):
                harmful_months.update(run["month"].astype(str).tolist())
                runs.append({
                    "period": period,
                    "start_prediction_date": run["prediction_date"].min().date().isoformat(),
                    "end_prediction_date": run["prediction_date"].max().date().isoformat(),
                    "consecutive_prediction_date_count": int(len(run)),
                    "cumulative_net_return_delta": float(run["net_return_delta"].sum()),
                    "total_missed_upside": float(run["missed_upside"].sum()),
                    "exposure_states": "|".join(sorted(run["exposure_state"].astype(str).unique())),
                    "reason_code_combinations": "|".join(sorted(run["reason_codes"].fillna("").astype(str).unique())),
                })
            metrics[period] = {
                "worst_five_share": worst_five_share,
                "harmful_deleveraging_rate": self.rate(scoped["harmful_deleveraging"]),
                "negative_month_count": negative_month_count,
                "harmful_month_count": len(harmful_months),
                "longest_harmful_run": max(
                    [item["consecutive_prediction_date_count"] for item in runs if item["period"] == period],
                    default=0,
                ),
            }
        return pd.DataFrame(rows), pd.DataFrame(runs), metrics

    def build_july_comparison(
        self,
        frame: pd.DataFrame,
        mapping: Iterable[Mapping[str, Any]],
    ) -> pd.DataFrame:
        top = frame.loc[frame["top_k"].eq(PRIMARY_TOP_K) & frame["completed"]]
        periods = {
            "pre_july": top.loc[top["prediction_date"].le(PRE_JULY_END)],
            "2026_Q2": top.loc[top["prediction_date"].between("2026-04-01", "2026-06-30")],
            "diagnostic_july": top.loc[top["prediction_date"].between(DIAGNOSTIC_JULY_START, DIAGNOSTIC_JULY_END)],
        }
        rows = []
        for name, scope in periods.items():
            conditions: dict[str, pd.Series] = {
                "market_stress_only_reduced": (
                    scope["exposure_state"].eq("REDUCED")
                    & pd.to_numeric(scope["market_stress_count"], errors="coerce").ge(2)
                    & pd.to_numeric(scope["opportunity_weakness_count"], errors="coerce").lt(2)
                ),
                "dual_side_cash": (
                    scope["exposure_state"].eq("CASH")
                    & pd.to_numeric(scope["market_stress_count"], errors="coerce").ge(2)
                    & pd.to_numeric(scope["opportunity_weakness_count"], errors="coerce").ge(2)
                ),
            }
            for item in mapping:
                flag = str(item["flag"])
                conditions[f"flag:{flag}"] = scope[flag].fillna(False).astype(bool)
            for group, condition in conditions.items():
                subset = scope.loc[condition]
                rows.append({
                    "period": name,
                    "comparison_group": group,
                    "date_count": int(len(subset)),
                    "date_rate": self.rate(condition),
                    "average_net_return_delta": self.mean(subset, "net_return_delta"),
                    "total_avoided_loss": float(subset.get("avoided_loss", pd.Series(dtype=float)).sum()),
                    "total_missed_upside": float(subset.get("missed_upside", pd.Series(dtype=float)).sum()),
                    "harmful_deleveraging_rate": self.rate(subset.get("harmful_deleveraging", pd.Series(dtype=bool))),
                    "beneficial_deleveraging_rate": self.rate(subset.get("beneficial_deleveraging", pd.Series(dtype=bool))),
                })
        return pd.DataFrame(rows)

    def build_top10_sensitivity(self, periods: pd.DataFrame) -> pd.DataFrame:
        primary = periods.loc[periods["top_k"].eq(PRIMARY_TOP_K), ["period", "source", "net_return_delta"]].rename(
            columns={"net_return_delta": "top20_net_return_delta"}
        )
        sensitivity = periods.loc[periods["top_k"].eq(SENSITIVITY_TOP_K)].merge(
            primary, on=["period", "source"], how="left", validate="one_to_one"
        )
        sensitivity["direction_consistent_with_top20"] = (
            np.sign(sensitivity["net_return_delta"]).eq(np.sign(sensitivity["top20_net_return_delta"]))
        )
        return sensitivity

    def classify_primary_conclusion(
        self,
        *,
        period_summary: pd.DataFrame,
        concentration_metrics: Mapping[str, Mapping[str, Any]],
        state_summary: pd.DataFrame,
        flag_summary: pd.DataFrame,
        july_comparison: pd.DataFrame,
    ) -> dict[str, Any]:
        primary = period_summary.loc[period_summary["top_k"].eq(PRIMARY_TOP_K)]
        pre = self.summary_row(primary, "pre_july", "daily")
        q2 = self.summary_row(primary, "2026_Q2", "daily")
        july = self.summary_row(primary, "diagnostic_july", "daily")
        negative_total = float(pre.get("negative_net_return_delta_total_absolute") or 0.0)
        cost_total = float(pre.get("positive_transaction_cost_delta_total") or 0.0)
        transaction_cost_share = cost_total / negative_total if negative_total > 0 else None
        pre_metrics = concentration_metrics.get("pre_july", {})
        broad = bool(
            (pre_metrics.get("harmful_deleveraging_rate") or 0.0) >= 0.25
            and int(pre_metrics.get("negative_month_count") or 0) >= 3
            and (pre_metrics.get("worst_five_share") is not None)
            and float(pre_metrics["worst_five_share"]) < 0.60
        )
        concentrated = bool(
            (pre_metrics.get("worst_five_share") is not None)
            and float(pre_metrics["worst_five_share"]) >= 0.60
            and int(pre_metrics.get("harmful_month_count") or 0) <= 2
        )
        transition_cost_primary = bool(
            transaction_cost_share is not None and transaction_cost_share > 0.50
        )
        pre_flags = flag_summary.loc[flag_summary["period"].eq("pre_july")]
        active_weak = pre_flags.loc[
            pre_flags["flag_group"].eq("opportunity_weakness") & pre_flags["flag_active"]
        ]
        inactive_weak = pre_flags.loc[
            pre_flags["flag_group"].eq("opportunity_weakness") & ~pre_flags["flag_active"]
        ]
        weak_rare = bool(active_weak.empty or active_weak["activation_rate"].max() <= 0.05)
        weak_harmful_not_lower = bool(
            not active_weak.empty
            and not inactive_weak.empty
            and active_weak["harmful_deleveraging_rate"].mean()
            >= inactive_weak["harmful_deleveraging_rate"].mean()
        )
        deleveraging_count = int(
            state_summary.loc[
                state_summary["top_k"].eq(PRIMARY_TOP_K)
                & state_summary["exposure_state"].isin(["REDUCED", "CASH"]),
                "count",
            ].sum()
        )
        pre_market_reduced = july_comparison.loc[
            july_comparison["period"].eq("pre_july")
            & july_comparison["comparison_group"].eq("market_stress_only_reduced")
        ]
        market_reduced_count = int(pre_market_reduced["date_count"].iloc[0]) if not pre_market_reduced.empty else 0
        market_stress_primary = (
            deleveraging_count > 0 and market_reduced_count / deleveraging_count >= 0.50
        )
        opportunity_weakness_not_effective = bool(
            (weak_rare or weak_harmful_not_lower) and market_stress_primary
        )
        july_rows = july_comparison.loc[july_comparison["period"].eq("diagnostic_july")]
        pre_rows = july_comparison.loc[july_comparison["period"].eq("pre_july")]
        july_avoided = float(july.get("total_avoided_loss") or 0.0)
        july_missed = float(july.get("total_missed_upside") or 0.0)
        prior_missed_exceeds_avoided = (
            float(pre.get("total_missed_upside") or 0.0) > float(pre.get("total_avoided_loss") or 0.0)
            or float(q2.get("total_missed_upside") or 0.0) > float(q2.get("total_avoided_loss") or 0.0)
        )
        trigger_distance = self.trigger_composition_distance(july_rows, pre_rows)
        july_specific = bool(
            july_avoided > july_missed
            and prior_missed_exceeds_avoided
            and trigger_distance >= 0.20
        )
        mechanisms = {
            "broad_over_deleveraging_supported": broad,
            "concentrated_false_reductions_supported": concentrated,
            "transition_cost_primary_supported": transition_cost_primary,
            "opportunity_weakness_filter_not_effective": opportunity_weakness_not_effective,
            "july_specific_protection_not_generalizable": july_specific,
        }
        active = [name for name, supported in mechanisms.items() if supported]
        primary_conclusion = (
            "mixed_failure_mechanism" if len(active) >= 2
            else active[0] if active
            else "insufficient_evidence"
        )
        future_hypothesis = (
            "independent_validation_of_state_trigger_transportability"
            if july_specific else
            "independent_observational_study_of_exposure_trigger_false_reductions"
            if broad or concentrated else
            "no_new_gate_hypothesis_from_v1_diagnostics"
        )
        return {
            "primary_conclusion": primary_conclusion,
            "mechanism_support": mechanisms,
            "transaction_cost_share_of_pre_july_negative_net_delta": transaction_cost_share,
            "pre_july_worst_five_negative_delta_share": pre_metrics.get("worst_five_share"),
            "pre_july_harmful_deleveraging_rate": pre_metrics.get("harmful_deleveraging_rate"),
            "pre_july_negative_month_count": pre_metrics.get("negative_month_count"),
            "market_stress_only_reduced_share_of_all_deleveraging_triggers": (
                market_reduced_count / deleveraging_count if deleveraging_count else None
            ),
            "july_vs_pre_july_trigger_composition_l1_distance": trigger_distance,
            "future_research_hypothesis": future_hypothesis,
            "future_hypothesis_is_not_v2_approval": True,
        }

    @staticmethod
    def trigger_composition_distance(
        july: pd.DataFrame,
        pre: pd.DataFrame,
    ) -> float:
        if july.empty or pre.empty:
            return 0.0
        index = sorted(set(july["comparison_group"]).union(pre["comparison_group"]))
        july_rates = july.set_index("comparison_group")["date_rate"].reindex(index).fillna(0.0)
        pre_rates = pre.set_index("comparison_group")["date_rate"].reindex(index).fillna(0.0)
        return float(np.abs(july_rates - pre_rates).sum())

    @staticmethod
    def failed_rules_frame(summary: Mapping[str, Any]) -> pd.DataFrame:
        rows = [
            row for row in list((summary.get("acceptance") or {}).get("rules") or [])
            if row.get("passed") is False
        ]
        return pd.DataFrame(rows)

    @staticmethod
    def primary_period_label(date: pd.Timestamp) -> str:
        if date <= PRE_JULY_END:
            return "pre_july"
        if DIAGNOSTIC_JULY_START <= date <= DIAGNOSTIC_JULY_END:
            return "diagnostic_july"
        return "post_diagnostic_window"

    @staticmethod
    def named_scopes(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
        dates = pd.to_datetime(frame["prediction_date"])
        return {
            "full_history": frame,
            "pre_july": frame.loc[dates.le(PRE_JULY_END)],
            "2026_Q2": frame.loc[dates.between("2026-04-01", "2026-06-30")],
            "diagnostic_july": frame.loc[dates.between(DIAGNOSTIC_JULY_START, DIAGNOSTIC_JULY_END)],
        }

    @staticmethod
    def summary_row(
        frame: pd.DataFrame,
        period: str,
        source: str,
    ) -> dict[str, Any]:
        rows = frame.loc[frame["period"].eq(period) & frame["source"].eq(source)]
        return {} if rows.empty else rows.iloc[0].to_dict()

    @staticmethod
    def ensure_output_available(output: Path) -> None:
        if output.exists():
            raise FileExistsError("Opportunity Gate v1 failure diagnostic output already exists")

    @staticmethod
    def normalized_dates(series: pd.Series) -> pd.Series:
        result = pd.to_datetime(series, errors="coerce").dt.normalize()
        if result.isna().any():
            raise OpportunityGateFailureDiagnosticError("Gate diagnostic input contains an invalid date")
        return result

    @staticmethod
    def series_equivalent(left: pd.Series, right: pd.Series) -> bool:
        if len(left) != len(right):
            return False
        if pd.api.types.is_numeric_dtype(left) or pd.api.types.is_numeric_dtype(right):
            numeric_left = pd.to_numeric(left, errors="coerce")
            numeric_right = pd.to_numeric(right, errors="coerce")
            return bool(np.all(np.isclose(numeric_left, numeric_right, equal_nan=True, atol=1e-12, rtol=0.0)))
        return bool(left.fillna("").astype(str).eq(right.fillna("").astype(str)).all())

    @staticmethod
    def mean(frame: pd.DataFrame, column: str) -> float | None:
        if column not in frame.columns or frame.empty:
            return None
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        return None if values.empty else float(values.mean())

    @staticmethod
    def rate(series: pd.Series, denominator: int | None = None) -> float | None:
        values = pd.Series(series).dropna()
        divisor = len(values) if denominator is None else denominator
        return None if divisor == 0 else float(values.astype(bool).sum() / divisor)

    @staticmethod
    def read_csv(path: str | Path) -> pd.DataFrame:
        return pd.read_csv(path, low_memory=False)

    @staticmethod
    def read_json(path: str | Path) -> dict[str, Any]:
        return json.loads(Path(path).read_text(encoding="utf-8"))

    @staticmethod
    def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return json.loads(frame.to_json(orient="records", date_format="iso"))

    @staticmethod
    def existing_hashes(paths: Iterable[Path]) -> dict[str, str]:
        unique = sorted({Path(path) for path in paths}, key=lambda item: str(item))
        return {str(path): file_sha256(path) for path in unique if path.is_file()}

    @staticmethod
    def verify_hashes(expected: Mapping[str, str], paths: Iterable[Path]) -> None:
        actual = OpportunityGateFailureDiagnostics.existing_hashes(paths)
        if dict(expected) != actual:
            raise RuntimeError("a protected Opportunity Gate input changed during diagnostics")
