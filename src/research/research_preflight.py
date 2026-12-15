from __future__ import annotations

import importlib
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.ml.executable_outcome_reconciliation import (
    build_evaluator_from_metadata,
    validate_frozen_contract_manifest,
)
from src.ml.regime_interaction_challenger import (
    BaselineBundle,
    BaselineContractError,
    RegimeInteractionChallenger,
    RegimeInteractionConfig,
)
from src.ml.shadow_manifest import atomic_write_json, file_sha256
from src.ml.nonlinear_same_target_candidate import (
    FIXED_MODEL_PARAMETERS,
)
from src.ml.nonlinear_candidate_failure_diagnostics import (
    NonlinearCandidateFailureDiagnostics,
)
from src.ml.baseline_failure_opportunity_diagnostics import (
    BaselineFailureOpportunityDiagnostics,
)
from src.ml.opportunity_gate_counterfactual import (
    DEFAULT_FULL_OUTPUT as DEFAULT_OPPORTUNITY_GATE_FULL_OUTPUT,
    DEFAULT_SMOKE_OUTPUT as DEFAULT_OPPORTUNITY_GATE_SMOKE_OUTPUT,
    OpportunityGateCounterfactual,
)
from src.ml.opportunity_gate_failure_diagnostics import (
    DEFAULT_ARCHIVE_MANIFEST as DEFAULT_GATE_FAILURE_ARCHIVE_MANIFEST,
    DEFAULT_BASELINE_METADATA as DEFAULT_GATE_FAILURE_BASELINE_METADATA,
    DEFAULT_BASELINE_SUMMARY as DEFAULT_GATE_FAILURE_BASELINE_SUMMARY,
    DEFAULT_STATE_DOCUMENT as DEFAULT_GATE_FAILURE_STATE_DOCUMENT,
    FORMAL_GATE_DIR as DEFAULT_OPPORTUNITY_GATE_RESULT_DIR,
    FORMAL_OUTPUT as DEFAULT_OPPORTUNITY_GATE_FAILURE_OUTPUT,
    OpportunityGateFailureDiagnosticError,
    OpportunityGateFailureDiagnostics,
)
from src.ml.training_memory_counterfactual import (
    TrainingMemoryCounterfactual,
)
from src.ml.unified_model_evaluation import UnifiedModelEvaluator
from src.ml.post_july_independent_refresh import (
    DEFAULT_CACHE_DIR as DEFAULT_POST_JULY_CACHE_DIR,
    DEFAULT_EXECUTABLE_DIR as DEFAULT_POST_JULY_EXECUTABLE_DIR,
    DEFAULT_FROZEN_DATASET as DEFAULT_POST_JULY_FROZEN_DATASET,
    DEFAULT_TARGET_DATE as DEFAULT_POST_JULY_TARGET_DATE,
    DEFAULT_WORKING_DATASET as DEFAULT_POST_JULY_WORKING_DATASET,
    PostJulyIndependentRefresh,
    PostJulyIndependentRefreshConfig,
    PostJulyIndependentRefreshError,
)


WORKFLOW = "training-memory"
NONLINEAR_WORKFLOW = "nonlinear-same-target"
NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW = (
    "nonlinear-failure-diagnostics"
)
BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW = (
    "baseline-failure-opportunity-diagnostics"
)
OPPORTUNITY_GATE_WORKFLOW = "opportunity-gate-counterfactual"
OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW = (
    "opportunity-gate-failure-diagnostics"
)
POST_JULY_INDEPENDENT_REFRESH_WORKFLOW = "post-july-independent-refresh"
SUPPORTED_WORKFLOWS = (
    WORKFLOW,
    NONLINEAR_WORKFLOW,
    NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
    BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
    OPPORTUNITY_GATE_WORKFLOW,
    OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW,
    POST_JULY_INDEPENDENT_REFRESH_WORKFLOW,
)
PREFLIGHT_VERSION = "research_preflight_v1_2"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = r".\.venv\Scripts\python.exe"

DEFAULT_DATASET = (
    "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv"
)
DEFAULT_BASELINE_OOF = "data/ml/evaluation/unified_oof_predictions.csv"
DEFAULT_BASELINE_METADATA = (
    "data/ml/evaluation/unified_model_evaluation_metadata.json"
)
DEFAULT_BASELINE_SUMMARY = (
    "data/ml/evaluation/unified_model_evaluation_summary.json"
)
DEFAULT_EXECUTABLE_DIR = (
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a"
)
DEFAULT_EXECUTABLE_OUTCOMES = (
    f"{DEFAULT_EXECUTABLE_DIR}/executable_symbol_outcomes.csv"
)
DEFAULT_EXECUTABLE_METADATA = (
    f"{DEFAULT_EXECUTABLE_DIR}/executable_evaluation_metadata.json"
)
DEFAULT_EXECUTABLE_AUDIT = (
    f"{DEFAULT_EXECUTABLE_DIR}/executable_data_audit.json"
)
DEFAULT_EXECUTABLE_CONTRACT_MANIFEST = (
    f"{DEFAULT_EXECUTABLE_DIR}/executable_contract_manifest.json"
)
DEFAULT_MARKET_SOURCE_MANIFEST = (
    f"{DEFAULT_EXECUTABLE_DIR}/executable_market_source_manifest.csv"
)
DEFAULT_SMOKE_OUTPUT = "data/ml/challengers/training_memory_v1_smoke"
DEFAULT_FULL_OUTPUT = "data/ml/challengers/training_memory_v1"
DEFAULT_NONLINEAR_SMOKE_OUTPUT = (
    "data/ml/challengers/nonlinear_same_target_v1_smoke"
)
DEFAULT_NONLINEAR_FULL_OUTPUT = (
    "data/ml/challengers/nonlinear_same_target_v1"
)
DEFAULT_NONLINEAR_FAILURE_OUTPUT = (
    "data/ml/diagnostics/nonlinear_candidate_failure_v1"
)
DEFAULT_BASELINE_FAILURE_OPPORTUNITY_OUTPUT = (
    "data/ml/diagnostics/baseline_failure_opportunity_v1"
)
DEFAULT_POST_JULY_OUTPUT = (
    "data/ml/post_july_refresh/20260814"
)


def training_memory_cli_arguments(mode: str) -> list[str]:
    if mode not in {"smoke", "full"}:
        raise ValueError("mode must be smoke or full")
    arguments = [
        "--mode",
        mode,
    ]
    if mode == "smoke":
        arguments.extend(["--smoke-date-count", "3"])
    arguments.extend([
        "--dataset",
        DEFAULT_DATASET,
        "--baseline-oof",
        DEFAULT_BASELINE_OOF,
        "--executable-outcomes",
        DEFAULT_EXECUTABLE_OUTCOMES,
        "--executable-metadata",
        DEFAULT_EXECUTABLE_METADATA,
        "--executable-audit",
        DEFAULT_EXECUTABLE_AUDIT,
        "--executable-contract-manifest",
        DEFAULT_EXECUTABLE_CONTRACT_MANIFEST,
        "--output-dir",
        DEFAULT_SMOKE_OUTPUT if mode == "smoke" else DEFAULT_FULL_OUTPUT,
    ])
    if mode == "smoke":
        arguments.append("--overwrite")
    return arguments


def training_memory_command(mode: str) -> str:
    tokens = [
        VENV_PYTHON,
        "-m",
        "scripts.run_training_memory_counterfactual",
        *training_memory_cli_arguments(mode),
    ]
    lines = [" ".join(tokens[:3]) + " `"]
    arguments = tokens[3:]
    index = 0
    while index < len(arguments):
        option = arguments[index]
        if option == "--overwrite":
            lines.append(f"  {option}")
            index += 1
            continue
        value = arguments[index + 1]
        suffix = " `" if index + 2 < len(arguments) else ""
        lines.append(f"  {option} {value}{suffix}")
        index += 2
    return "\n".join(lines)


def nonlinear_same_target_cli_arguments(mode: str) -> list[str]:
    if mode not in {"smoke", "full"}:
        raise ValueError("mode must be smoke or full")
    arguments = ["--mode", mode]
    if mode == "smoke":
        arguments.extend(["--smoke-date-count", "3"])
    arguments.extend([
        "--dataset",
        DEFAULT_DATASET,
        "--baseline-oof",
        DEFAULT_BASELINE_OOF,
        "--executable-outcomes",
        DEFAULT_EXECUTABLE_OUTCOMES,
        "--executable-metadata",
        DEFAULT_EXECUTABLE_METADATA,
        "--executable-audit",
        DEFAULT_EXECUTABLE_AUDIT,
        "--executable-contract-manifest",
        DEFAULT_EXECUTABLE_CONTRACT_MANIFEST,
        "--output-dir",
        (
            DEFAULT_NONLINEAR_SMOKE_OUTPUT
            if mode == "smoke"
            else DEFAULT_NONLINEAR_FULL_OUTPUT
        ),
    ])
    if mode == "smoke":
        arguments.append("--overwrite")
    return arguments


def nonlinear_same_target_command(mode: str) -> str:
    tokens = [
        VENV_PYTHON,
        "-m",
        "scripts.run_nonlinear_same_target_candidate",
        *nonlinear_same_target_cli_arguments(mode),
    ]
    lines = [" ".join(tokens[:3]) + " `"]
    arguments = tokens[3:]
    index = 0
    while index < len(arguments):
        option = arguments[index]
        if option == "--overwrite":
            lines.append(f"  {option}")
            index += 1
            continue
        value = arguments[index + 1]
        suffix = " `" if index + 2 < len(arguments) else ""
        lines.append(f"  {option} {value}{suffix}")
        index += 2
    return "\n".join(lines)


def nonlinear_failure_diagnostic_cli_arguments() -> list[str]:
    return [
        "--baseline-oof",
        DEFAULT_BASELINE_OOF,
        "--candidate-dir",
        DEFAULT_NONLINEAR_FULL_OUTPUT,
        "--executable-dir",
        DEFAULT_EXECUTABLE_DIR,
        "--output-dir",
        DEFAULT_NONLINEAR_FAILURE_OUTPUT,
    ]


def nonlinear_failure_diagnostic_command() -> str:
    tokens = [
        VENV_PYTHON,
        "-m",
        "scripts.run_nonlinear_candidate_failure_diagnostics",
        *nonlinear_failure_diagnostic_cli_arguments(),
    ]
    lines = [" ".join(tokens[:3]) + " `"]
    arguments = tokens[3:]
    for index in range(0, len(arguments), 2):
        suffix = " `" if index + 2 < len(arguments) else ""
        lines.append(
            f"  {arguments[index]} {arguments[index + 1]}{suffix}"
        )
    return "\n".join(lines)


def baseline_failure_opportunity_diagnostic_cli_arguments() -> list[str]:
    return [
        "--dataset",
        DEFAULT_DATASET,
        "--baseline-oof",
        DEFAULT_BASELINE_OOF,
        "--baseline-metadata",
        DEFAULT_BASELINE_METADATA,
        "--baseline-summary",
        DEFAULT_BASELINE_SUMMARY,
        "--executable-dir",
        DEFAULT_EXECUTABLE_DIR,
        "--output-dir",
        DEFAULT_BASELINE_FAILURE_OPPORTUNITY_OUTPUT,
    ]


def baseline_failure_opportunity_diagnostic_command() -> str:
    tokens = [
        VENV_PYTHON,
        "-m",
        "scripts.run_baseline_failure_opportunity_diagnostics",
        *baseline_failure_opportunity_diagnostic_cli_arguments(),
    ]
    lines = [" ".join(tokens[:3]) + " `"]
    arguments = tokens[3:]
    for index in range(0, len(arguments), 2):
        suffix = " `" if index + 2 < len(arguments) else ""
        lines.append(
            f"  {arguments[index]} {arguments[index + 1]}{suffix}"
        )
    return "\n".join(lines)


def opportunity_gate_failure_diagnostic_cli_arguments() -> list[str]:
    return [
        "--dataset",
        DEFAULT_DATASET,
        "--baseline-oof",
        DEFAULT_BASELINE_OOF,
        "--baseline-metadata",
        str(DEFAULT_GATE_FAILURE_BASELINE_METADATA).replace("\\", "/"),
        "--baseline-summary",
        str(DEFAULT_GATE_FAILURE_BASELINE_SUMMARY).replace("\\", "/"),
        "--executable-dir",
        DEFAULT_EXECUTABLE_DIR,
        "--gate-dir",
        str(DEFAULT_OPPORTUNITY_GATE_RESULT_DIR).replace("\\", "/"),
        "--archive-manifest",
        str(DEFAULT_GATE_FAILURE_ARCHIVE_MANIFEST).replace("\\", "/"),
        "--state-document",
        str(DEFAULT_GATE_FAILURE_STATE_DOCUMENT).replace("\\", "/"),
        "--output-dir",
        str(DEFAULT_OPPORTUNITY_GATE_FAILURE_OUTPUT).replace("\\", "/"),
    ]


def opportunity_gate_failure_diagnostic_command() -> str:
    tokens = [
        VENV_PYTHON,
        "-m",
        "scripts.run_opportunity_gate_failure_diagnostics",
        *opportunity_gate_failure_diagnostic_cli_arguments(),
    ]
    lines = [" ".join(tokens[:3]) + " `"]
    arguments = tokens[3:]
    for index in range(0, len(arguments), 2):
        suffix = " `" if index + 2 < len(arguments) else ""
        lines.append(f"  {arguments[index]} {arguments[index + 1]}{suffix}")
    return "\n".join(lines)


def opportunity_gate_cli_arguments(mode: str) -> list[str]:
    if mode not in {"smoke", "full"}:
        raise ValueError("mode must be smoke or full")
    arguments = [
        "--mode",
        mode,
    ]
    if mode == "smoke":
        arguments.extend(["--smoke-date-count", "3"])
    arguments.extend([
        "--dataset",
        DEFAULT_DATASET,
        "--baseline-oof",
        DEFAULT_BASELINE_OOF,
        "--baseline-metadata",
        DEFAULT_BASELINE_METADATA,
        "--baseline-summary",
        DEFAULT_BASELINE_SUMMARY,
        "--executable-dir",
        DEFAULT_EXECUTABLE_DIR,
        "--output-dir",
        str(
            DEFAULT_OPPORTUNITY_GATE_SMOKE_OUTPUT
            if mode == "smoke"
            else DEFAULT_OPPORTUNITY_GATE_FULL_OUTPUT
        ).replace("\\", "/"),
    ])
    if mode == "smoke":
        arguments.append("--overwrite")
    return arguments


def opportunity_gate_command(mode: str) -> str:
    tokens = [
        VENV_PYTHON,
        "-m",
        "scripts.run_opportunity_gate_counterfactual",
        *opportunity_gate_cli_arguments(mode),
    ]
    lines = [" ".join(tokens[:3]) + " `"]
    arguments = tokens[3:]
    index = 0
    while index < len(arguments):
        option = arguments[index]
        if option == "--overwrite":
            lines.append(f"  {option}")
            index += 1
            continue
        value = arguments[index + 1]
        suffix = " `" if index + 2 < len(arguments) else ""
        lines.append(f"  {option} {value}{suffix}")
        index += 2
    return "\n".join(lines)


def post_july_independent_refresh_cli_arguments() -> list[str]:
    return [
        "--mode",
        "execute",
        "--target-date",
        DEFAULT_POST_JULY_TARGET_DATE,
        "--working-dataset",
        DEFAULT_POST_JULY_WORKING_DATASET,
        "--frozen-dataset",
        DEFAULT_POST_JULY_FROZEN_DATASET,
        "--frozen-oof",
        DEFAULT_BASELINE_OOF,
        "--frozen-metadata",
        DEFAULT_BASELINE_METADATA,
        "--frozen-summary",
        DEFAULT_BASELINE_SUMMARY,
        "--executable-contract-dir",
        DEFAULT_POST_JULY_EXECUTABLE_DIR,
        "--canonical-cache-dir",
        DEFAULT_POST_JULY_CACHE_DIR,
    ]


def post_july_independent_refresh_command() -> str:
    tokens = [
        VENV_PYTHON,
        "-m",
        "scripts.run_post_july_independent_refresh",
        *post_july_independent_refresh_cli_arguments(),
    ]
    lines = [" ".join(tokens[:3]) + " `"]
    arguments = tokens[3:]
    for index in range(0, len(arguments), 2):
        suffix = " `" if index + 2 < len(arguments) else ""
        lines.append(f"  {arguments[index]} {arguments[index + 1]}{suffix}")
    return "\n".join(lines)


@dataclass(frozen=True)
class ResearchPreflightConfig:
    workflow: str = WORKFLOW
    project_root: str | Path = PROJECT_ROOT
    dataset: str = DEFAULT_DATASET
    baseline_oof: str = DEFAULT_BASELINE_OOF
    baseline_metadata: str = DEFAULT_BASELINE_METADATA
    baseline_summary: str = DEFAULT_BASELINE_SUMMARY
    executable_outcomes: str = DEFAULT_EXECUTABLE_OUTCOMES
    executable_metadata: str = DEFAULT_EXECUTABLE_METADATA
    executable_audit: str = DEFAULT_EXECUTABLE_AUDIT
    executable_contract_manifest: str = DEFAULT_EXECUTABLE_CONTRACT_MANIFEST
    market_source_manifest: str = DEFAULT_MARKET_SOURCE_MANIFEST
    nonlinear_candidate_dir: str = DEFAULT_NONLINEAR_FULL_OUTPUT
    opportunity_gate_dir: str = str(DEFAULT_OPPORTUNITY_GATE_RESULT_DIR)
    opportunity_gate_failure_output: str = str(DEFAULT_OPPORTUNITY_GATE_FAILURE_OUTPUT)
    archive_manifest: str = str(DEFAULT_GATE_FAILURE_ARCHIVE_MANIFEST)
    state_document: str = str(DEFAULT_GATE_FAILURE_STATE_DOCUMENT)
    post_july_working_dataset: str = DEFAULT_POST_JULY_WORKING_DATASET
    post_july_frozen_dataset: str = DEFAULT_POST_JULY_FROZEN_DATASET
    post_july_executable_contract_dir: str = DEFAULT_POST_JULY_EXECUTABLE_DIR
    post_july_canonical_cache_dir: str = DEFAULT_POST_JULY_CACHE_DIR
    post_july_target_date: str = DEFAULT_POST_JULY_TARGET_DATE
    post_july_output_dir: str = DEFAULT_POST_JULY_OUTPUT

    def validate(self) -> None:
        if self.workflow not in SUPPORTED_WORKFLOWS:
            raise ValueError(f"unsupported workflow: {self.workflow}")


class ResearchPreflight:
    def __init__(self, config: ResearchPreflightConfig | None = None) -> None:
        self.config = config or ResearchPreflightConfig()
        self.config.validate()
        self.root = Path(self.config.project_root).resolve()

    def run(self, output_path: str | Path | None = None) -> dict[str, Any]:
        paths = self._paths()
        input_hashes_before = self._input_hashes(paths)
        files = self.check_files(paths)
        environment = self.check_environment()
        data_contract = self.check_data_contract(
            paths,
            environment_ready=bool(environment["environment_ready"]),
        )
        executable_contract = self.check_executable_contract(paths)
        workflow_contract = self.check_workflow_contract(
            environment,
            data_contract,
            paths,
        )

        blocking_reasons = []
        if not environment["environment_ready"]:
            blocking_reasons.extend(environment["blocking_reasons"])
        if not data_contract["data_contract_ready"]:
            blocking_reasons.extend(data_contract["blocking_reasons"])
        if not executable_contract["executable_contract_ready"]:
            blocking_reasons.extend(
                executable_contract["blocking_reasons"]
            )
        if not workflow_contract["workflow_contract_ready"]:
            blocking_reasons.extend(workflow_contract["blocking_reasons"])
        workflow_ready = not blocking_reasons
        report = {
            "preflight_version": PREFLIGHT_VERSION,
            "workflow": self.config.workflow,
            "environment_ready": bool(environment["environment_ready"]),
            "data_contract_ready": bool(data_contract["data_contract_ready"]),
            "executable_contract_ready": bool(
                executable_contract["executable_contract_ready"]
            ),
            "workflow_contract_ready": bool(
                workflow_contract["workflow_contract_ready"]
            ),
            "workflow_ready": workflow_ready,
            "blocking_reasons": sorted(set(blocking_reasons)),
            "warnings": sorted(set([
                *environment["warnings"],
            *data_contract["warnings"],
            *executable_contract["warnings"],
            *workflow_contract["warnings"],
            ])),
            "next_command": self._next_command() if workflow_ready else None,
            "environment_repair_commands": environment[
                "environment_repair_commands"
            ],
            "python_environment": environment,
            "file_contract": files,
            "data_contract": data_contract,
            "executable_contract": executable_contract,
            "workflow_contract": workflow_contract,
            "network_access_used": False,
            "automatic_install_performed": False,
            "model_training_performed": False,
            "formal_data_modified": False,
            "input_hashes_before": input_hashes_before,
        }
        input_hashes_after = self._input_hashes(paths)
        report["input_hashes_after"] = input_hashes_after
        report["protected_inputs_unchanged"] = (
            input_hashes_before == input_hashes_after
        )
        if not report["protected_inputs_unchanged"]:
            raise RuntimeError("preflight modified a protected input")
        if output_path is not None:
            output = self._resolve(output_path)
            atomic_write_json(output, report)
            report["report_path"] = str(output)
        return report

    def check_workflow_contract(
        self,
        environment: dict[str, Any],
        data_contract: dict[str, Any],
        paths: dict[str, Path] | None = None,
    ) -> dict[str, Any]:
        if self.config.workflow == WORKFLOW:
            return {
                "workflow_contract_ready": True,
                "workflow": WORKFLOW,
                "blocking_reasons": [],
                "warnings": [],
            }
        if self.config.workflow == NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW:
            if paths is None:
                return {
                    "workflow_contract_ready": False,
                    "workflow": NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
                    "blocking_reasons": ["diagnostic_paths_not_provided"],
                    "warnings": [],
                }
            return self.check_nonlinear_failure_diagnostic_contract(paths)
        if self.config.workflow == BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW:
            if paths is None:
                return {
                    "workflow_contract_ready": False,
                    "workflow": BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
                    "blocking_reasons": ["diagnostic_paths_not_provided"],
                    "warnings": [],
                }
            return self.check_baseline_failure_opportunity_diagnostic_contract(paths)
        if self.config.workflow == OPPORTUNITY_GATE_WORKFLOW:
            if paths is None:
                return {
                    "workflow_contract_ready": False,
                    "workflow": OPPORTUNITY_GATE_WORKFLOW,
                    "blocking_reasons": ["gate_paths_not_provided"],
                    "warnings": [],
                }
            return self.check_opportunity_gate_contract(paths)
        if self.config.workflow == OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW:
            if paths is None:
                return {
                    "workflow_contract_ready": False,
                    "workflow": OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW,
                    "blocking_reasons": ["gate_failure_diagnostic_paths_not_provided"],
                    "warnings": [],
                }
            return self.check_opportunity_gate_failure_diagnostic_contract(paths)
        if self.config.workflow == POST_JULY_INDEPENDENT_REFRESH_WORKFLOW:
            if paths is None:
                return {
                    "workflow_contract_ready": False,
                    "workflow": POST_JULY_INDEPENDENT_REFRESH_WORKFLOW,
                    "blocking_reasons": ["post_july_paths_not_provided"],
                    "warnings": [],
                }
            return self.check_post_july_independent_refresh_contract(paths)
        checks = {
            "hist_gradient_boosting_available": bool(
                environment.get("hist_gradient_boosting_available")
            ),
            "frozen_feature_count_is_72": (
                data_contract.get("feature_count") == 72
            ),
            "target_is_future_top30_5d": (
                data_contract.get("target") == "future_top30_5d"
            ),
            "prediction_timing_is_after_close": (
                data_contract.get("prediction_timing") == "after_close"
            ),
        }
        blockers = sorted(name for name, passed in checks.items() if not passed)
        return {
            "workflow_contract_ready": not blockers,
            "workflow": NONLINEAR_WORKFLOW,
            "candidate_model": "HistGradientBoostingClassifier",
            "fixed_model_parameters": dict(FIXED_MODEL_PARAMETERS),
            "checks": checks,
            "blocking_reasons": blockers,
            "warnings": [],
        }

    def _next_command(self) -> str:
        if self.config.workflow == NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW:
            return nonlinear_failure_diagnostic_command()
        if self.config.workflow == BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW:
            return baseline_failure_opportunity_diagnostic_command()
        if self.config.workflow == OPPORTUNITY_GATE_WORKFLOW:
            return opportunity_gate_command("smoke")
        if self.config.workflow == OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW:
            return opportunity_gate_failure_diagnostic_command()
        if self.config.workflow == POST_JULY_INDEPENDENT_REFRESH_WORKFLOW:
            return post_july_independent_refresh_command()
        if self.config.workflow == NONLINEAR_WORKFLOW:
            return nonlinear_same_target_command("smoke")
        return training_memory_command("smoke")

    def check_nonlinear_failure_diagnostic_contract(
        self,
        paths: dict[str, Path],
    ) -> dict[str, Any]:
        required = (
            "nonlinear_summary",
            "nonlinear_metadata",
            "nonlinear_candidate_oof",
            "nonlinear_by_date",
            "nonlinear_by_month",
            "nonlinear_by_week",
            "nonlinear_by_period",
            "nonlinear_window_audit",
            "nonlinear_acceptance_spec",
            "nonlinear_errata",
            "baseline_oof",
        )
        missing = [name for name in required if not paths[name].is_file()]
        if missing:
            return {
                "workflow_contract_ready": False,
                "workflow": NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
                "blocking_reasons": [
                    f"missing_required_file:{name}" for name in missing
                ],
                "warnings": [],
            }
        checks: dict[str, bool] = {}
        details: dict[str, Any] = {}
        try:
            summary = json.loads(
                paths["nonlinear_summary"].read_text(encoding="utf-8")
            )
            errata = json.loads(
                paths["nonlinear_errata"].read_text(encoding="utf-8")
            )
            audit = pd.read_csv(
                paths["nonlinear_window_audit"], low_memory=False
            )
            baseline = pd.read_csv(paths["baseline_oof"], low_memory=False)
            candidate = pd.read_csv(
                paths["nonlinear_candidate_oof"], low_memory=False
            )
            NonlinearCandidateFailureDiagnostics.validate_errata(
                errata,
                paths["nonlinear_summary"],
                paths["nonlinear_candidate_oof"],
            )
            alignment = (
                NonlinearCandidateFailureDiagnostics.validate_oof_alignment(
                    baseline,
                    candidate,
                )
            )
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            return {
                "workflow_contract_ready": False,
                "workflow": NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
                "blocking_reasons": [
                    f"diagnostic_contract_read_failed:{type(exc).__name__}"
                ],
                "error": str(exc),
                "warnings": [],
            }
        model_classes = sorted(
            audit.get("model_class", pd.Series(dtype="string"))
            .dropna().astype(str).unique().tolist()
        )
        checks.update({
            "candidate_is_rejected": (
                summary.get("candidate_status") == "rejected"
            ),
            "candidate_result_is_full": (
                summary.get("evaluation_mode") == "full"
            ),
            "outcome_contract_parity_passed": (
                (summary.get("outcome_contract_parity") or {}).get(
                    "outcome_contract_parity"
                ) == "passed"
            ),
            "candidate_model_is_hist_gradient_boosting": (
                model_classes == ["HistGradientBoostingClassifier"]
            ),
            "errata_hashes_match": True,
            "oof_keys_strictly_aligned": bool(
                alignment["strictly_aligned"]
            ),
        })
        details.update({
            "candidate_status": summary.get("candidate_status"),
            "model_classes": model_classes,
            "training_window_count": int(
                audit.get(
                    "training_window_id", pd.Series(dtype="string")
                ).nunique()
            ),
            "oof_alignment": alignment,
            "formal_summary_sha256": file_sha256(
                paths["nonlinear_summary"]
            ),
            "candidate_oof_sha256": file_sha256(
                paths["nonlinear_candidate_oof"]
            ),
        })
        blockers = sorted(name for name, passed in checks.items() if not passed)
        return {
            "workflow_contract_ready": not blockers,
            "workflow": NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
            "checks": checks,
            "details": details,
            "blocking_reasons": blockers,
            "warnings": [],
            "read_only": True,
            "training_allowed": False,
        }

    def check_baseline_failure_opportunity_diagnostic_contract(
        self,
        paths: dict[str, Path],
    ) -> dict[str, Any]:
        required = (
            "dataset",
            "baseline_oof",
            "baseline_metadata",
            "baseline_summary",
            "executable_outcomes",
            "executable_metadata",
            "executable_audit",
            "executable_contract_manifest",
            "market_source_manifest",
        )
        missing = [name for name in required if not paths[name].is_file()]
        if missing:
            return {
                "workflow_contract_ready": False,
                "workflow": BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
                "blocking_reasons": [
                    f"missing_required_file:{name}" for name in missing
                ],
                "warnings": [],
            }
        diagnostic_paths = {
            "dataset": paths["dataset"],
            "baseline_oof": paths["baseline_oof"],
            "baseline_metadata": paths["baseline_metadata"],
            "baseline_summary": paths["baseline_summary"],
            "outcomes": paths["executable_outcomes"],
            "metadata": paths["executable_metadata"],
            "audit": paths["executable_audit"],
            "manifest": paths["executable_contract_manifest"],
            "market_source_manifest": paths["market_source_manifest"],
        }
        try:
            contract = BaselineFailureOpportunityDiagnostics().validate_input_contract(
                diagnostic_paths
            )
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            return {
                "workflow_contract_ready": False,
                "workflow": BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
                "blocking_reasons": [
                    f"diagnostic_contract_read_failed:{type(exc).__name__}"
                ],
                "error": str(exc),
                "warnings": [],
            }
        return {
            "workflow_contract_ready": True,
            "workflow": BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
            "checks": contract["checks"],
            "details": contract,
            "blocking_reasons": [],
            "warnings": [],
            "read_only": True,
            "training_allowed": False,
            "new_model_allowed": False,
            "production_change_allowed": False,
        }

    def check_opportunity_gate_contract(
        self,
        paths: dict[str, Path],
    ) -> dict[str, Any]:
        base = self.check_baseline_failure_opportunity_diagnostic_contract(paths)
        if not base.get("workflow_contract_ready"):
            return {
                **base,
                "workflow": OPPORTUNITY_GATE_WORKFLOW,
            }
        try:
            dataset_columns = pd.read_csv(paths["dataset"], nrows=0).columns
            oof_columns = pd.read_csv(paths["baseline_oof"], nrows=0).columns
            mapping = OpportunityGateCounterfactual.validate_mapping_columns(
                dataset_columns,
                oof_columns,
            )
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            return {
                "workflow_contract_ready": False,
                "workflow": OPPORTUNITY_GATE_WORKFLOW,
                "blocking_reasons": [
                    f"gate_context_contract_read_failed:{type(exc).__name__}"
                ],
                "error": str(exc),
                "warnings": [],
            }
        blockers = [
            "missing_gate_concept:"
            + str(item["concept"])
            + ":missing="
            + ",".join(item["missing_input_columns"])
            + ":available_fields="
            + ",".join(item["available_fields"])
            for item in mapping["missing_concepts"]
        ]
        return {
            "workflow_contract_ready": not blockers,
            "workflow": OPPORTUNITY_GATE_WORKFLOW,
            "checks": {
                **base.get("checks", {}),
                "gate_context_mapping_complete": not blockers,
                "future_or_realized_gate_inputs_absent": not mapping[
                    "prohibited_realized_or_future_fields_used"
                ],
            },
            "details": {
                "frozen_contract": base.get("details"),
                "context_mapping": mapping,
            },
            "blocking_reasons": blockers,
            "warnings": [],
            "read_only": True,
            "training_allowed": False,
            "new_model_allowed": False,
            "shadow_write_allowed": False,
            "production_change_allowed": False,
        }

    def check_opportunity_gate_failure_diagnostic_contract(
        self,
        paths: dict[str, Path],
    ) -> dict[str, Any]:
        base = self.check_opportunity_gate_contract(paths)
        if not base.get("workflow_contract_ready"):
            return {
                **base,
                "workflow": OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW,
            }
        try:
            diagnostic_inputs = {
                name: path
                for name, path in paths.items()
                if name != "gate_failure_output"
            }
            contract = OpportunityGateFailureDiagnostics().validate_input_contract(
                diagnostic_inputs,
                output_dir=paths["gate_failure_output"],
            )
        except (
            OSError,
            ValueError,
            pd.errors.ParserError,
            OpportunityGateFailureDiagnosticError,
        ) as exc:
            return {
                "workflow_contract_ready": False,
                "workflow": OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW,
                "blocking_reasons": [
                    f"gate_failure_diagnostic_contract_failed:{type(exc).__name__}"
                ],
                "error": str(exc),
                "warnings": [],
                "read_only": True,
                "training_allowed": False,
            }
        return {
            "workflow_contract_ready": True,
            "workflow": OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW,
            "checks": {
                **base.get("checks", {}),
                **contract["checks"],
                "gate_v1_rejected_full_result": True,
                "gate_failure_output_absent": True,
            },
            "details": contract,
            "blocking_reasons": [],
            "warnings": [],
            "read_only": True,
            "training_allowed": False,
            "gate_rerun_allowed": False,
            "threshold_change_allowed": False,
            "new_rule_allowed": False,
            "shadow_write_allowed": False,
            "production_change_allowed": False,
            "v2_approved": False,
        }

    def check_post_july_independent_refresh_contract(
        self,
        paths: dict[str, Path],
    ) -> dict[str, Any]:
        required = (
            "post_july_working_dataset",
            "post_july_working_dataset_metadata",
            "post_july_frozen_dataset",
            "baseline_oof",
            "baseline_metadata",
            "baseline_summary",
            "executable_outcomes",
            "executable_metadata",
            "executable_audit",
            "executable_contract_manifest",
            "market_source_manifest",
        )
        blockers = [
            f"missing_required_file:{name}"
            for name in required
            if not paths[name].is_file()
        ]
        frozen = None
        snapshot = None
        archived_boundaries = None
        protected_input_hash_count = 0
        if not blockers:
            try:
                candidate = PostJulyIndependentRefresh(
                    PostJulyIndependentRefreshConfig(
                        target_date=self.config.post_july_target_date,
                        working_dataset_path=paths["post_july_working_dataset"],
                        frozen_dataset_path=paths["post_july_frozen_dataset"],
                        frozen_oof_path=paths["baseline_oof"],
                        frozen_metadata_path=paths["baseline_metadata"],
                        frozen_summary_path=paths["baseline_summary"],
                        executable_contract_dir=paths[
                            "executable_outcomes"
                        ].parent,
                        canonical_cache_dir=self.config.post_july_canonical_cache_dir,
                        output_dir=paths["post_july_output_dir"],
                    )
                )
                input_paths = candidate._input_paths()
                frozen = candidate._validate_frozen_contract(
                    UnifiedModelEvaluator.read_research_csv(
                        paths["post_july_frozen_dataset"]
                    ),
                    pd.read_csv(paths["baseline_oof"], low_memory=False),
                    json.loads(paths["baseline_metadata"].read_text(encoding="utf-8")),
                    json.loads(paths["baseline_summary"].read_text(encoding="utf-8")),
                    candidate._hashes(input_paths.values()),
                )
                archived_boundaries = (
                    candidate._validate_archived_research_boundaries()
                )
                protected_input_hash_count = len(
                    candidate._hashes(candidate._protected_paths(input_paths))
                )
                snapshot = candidate._snapshot_contract(
                    UnifiedModelEvaluator.read_research_csv(
                        paths["post_july_working_dataset"]
                    ),
                    frozen,
                    json.loads(
                        paths["post_july_working_dataset_metadata"].read_text(
                            encoding="utf-8"
                        )
                    ),
                )
                if paths["post_july_output_dir"].exists():
                    blockers.append("post_july_output_directory_already_exists")
            except (
                OSError,
                ValueError,
                PostJulyIndependentRefreshError,
                pd.errors.ParserError,
            ) as exc:
                blockers.append(
                    "post_july_contract_read_or_validation_failed:"
                    + type(exc).__name__
                    + ":"
                    + str(exc)
                )
                exception_type = type(exc).__name__
                exception_message = str(exc)
            else:
                exception_type = None
                exception_message = None
        else:
            exception_type = None
            exception_message = None
        return {
            "workflow_contract_ready": not blockers,
            "workflow": POST_JULY_INDEPENDENT_REFRESH_WORKFLOW,
            "checks": {
                "frozen_baseline_contract": (
                    None if frozen is None else frozen.get("contract")
                ),
                "snapshot_contract": snapshot,
                "archived_research_boundaries": archived_boundaries,
                "protected_input_hash_count": protected_input_hash_count,
                "output_directory_must_not_exist": not paths[
                    "post_july_output_dir"
                ].exists(),
            },
            "blocking_reasons": sorted(set(blockers)),
            "warnings": [],
            "exception_type": exception_type,
            "exception_message": exception_message,
            "research_only": True,
            "historical_oof_refit_allowed": False,
            "production_write_allowed": False,
        }

    def check_environment(self) -> dict[str, Any]:
        package_names = {
            "sklearn": "sklearn",
            "pandas": "pandas",
            "numpy": "numpy",
            "scipy": "scipy",
            "joblib": "joblib",
        }
        packages: dict[str, dict[str, Any]] = {}
        for output_name, import_name in package_names.items():
            try:
                module = importlib.import_module(import_name)
                packages[output_name] = {
                    "available": True,
                    "version": str(getattr(module, "__version__", "unknown")),
                }
            except (ImportError, OSError) as exc:
                packages[output_name] = {
                    "available": False,
                    "version": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        hist_gradient_boosting_available = False
        hist_gradient_boosting_error = None
        if packages["sklearn"]["available"]:
            try:
                ensemble = importlib.import_module("sklearn.ensemble")
                hist_gradient_boosting_available = hasattr(
                    ensemble,
                    "HistGradientBoostingClassifier",
                )
            except (ImportError, OSError) as exc:
                hist_gradient_boosting_error = (
                    f"{type(exc).__name__}: {exc}"
                )

        executable = Path(sys.executable).resolve()
        expected_venv = (self.root / ".venv").resolve()
        executable_in_project_venv = self._is_relative_to(
            executable,
            expected_venv,
        )
        dependency = self._dependency_declarations()
        read_only_diagnostic = self.config.workflow in {
            NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
            BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
            OPPORTUNITY_GATE_WORKFLOW,
            OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW,
        }
        required_packages = (
            ("pandas", "numpy")
            if read_only_diagnostic
            else ("sklearn", "pandas", "numpy", "scipy", "joblib")
        )
        required_available = all(
            packages[name]["available"] for name in required_packages
        )
        ready = executable_in_project_venv and required_available
        blockers = []
        if not executable_in_project_venv:
            blockers.append("python_executable_is_not_project_venv")
        blockers.extend(
            f"missing_python_package:{name}"
            for name in required_packages
            if not packages[name]["available"]
        )
        if (
            self.config.workflow == NONLINEAR_WORKFLOW
            and not hist_gradient_boosting_available
        ):
            blockers.append(
                "missing_sklearn_hist_gradient_boosting_classifier"
            )
        warnings = []
        if not dependency["scikit_learn_declared"]:
            warnings.append("scikit_learn_not_declared_in_repository_dependencies")
        return {
            "environment_ready": ready,
            "sys_executable": str(executable),
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "executable_in_project_venv": executable_in_project_venv,
            "expected_project_venv": str(expected_venv),
            "current_working_directory": str(Path.cwd().resolve()),
            "project_root": str(self.root),
            "packages": packages,
            "sklearn_available": packages["sklearn"]["available"],
            "sklearn_version": packages["sklearn"]["version"],
            "hist_gradient_boosting_available": (
                hist_gradient_boosting_available
            ),
            "hist_gradient_boosting_error": hist_gradient_boosting_error,
            "dependency_declarations": dependency,
            "environment_repair_commands": dependency["repair_commands"],
            "automatic_install_performed": False,
            "blocking_reasons": blockers,
            "warnings": warnings,
        }

    def check_files(self, paths: dict[str, Path]) -> dict[str, Any]:
        # Versioned workflow outputs are deliberate non-input guards.  Their
        # absence is required for a first run, so they cannot be reported as
        # missing files alongside immutable inputs.
        output_guards = {
            "gate_failure_output",
            "post_july_output_dir",
        }
        statuses = {
            name: {
                "path": str(path),
                "exists": path.is_file(),
            }
            for name, path in paths.items()
            if name not in output_guards
        }
        missing = sorted(
            name for name, item in statuses.items() if not item["exists"]
        )
        return {
            "required_files": statuses,
            "all_required_files_present": not missing,
            "missing_files": missing,
        }

    def check_data_contract(
        self,
        paths: dict[str, Path],
        *,
        environment_ready: bool,
    ) -> dict[str, Any]:
        required = (
            "dataset",
            "baseline_oof",
            "baseline_metadata",
            "baseline_summary",
        )
        missing = [name for name in required if not paths[name].is_file()]
        if missing:
            return self._blocked_contract(
                "data_contract_ready",
                [f"missing_required_file:{name}" for name in missing],
            )
        try:
            frame = UnifiedModelEvaluator.read_research_csv(paths["dataset"])
            oof = pd.read_csv(
                paths["baseline_oof"], encoding="utf-8-sig", low_memory=False
            )
            metadata = json.loads(
                paths["baseline_metadata"].read_text(encoding="utf-8")
            )
            summary = json.loads(
                paths["baseline_summary"].read_text(encoding="utf-8")
            )
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            return self._blocked_contract(
                "data_contract_ready",
                [f"data_contract_read_failed:{type(exc).__name__}"],
            )

        signature = RegimeInteractionChallenger._dataset_signature(
            paths["dataset"], frame
        )
        metadata_signature = dict(metadata.get("dataset_signature") or {})
        checks: dict[str, bool] = {}
        for field in (
            "dataset_hash",
            "dataset_rows",
            "dataset_min_date",
            "dataset_max_date",
        ):
            checks[f"dataset_signature_{field}_match"] = (
                signature.get(field) == metadata_signature.get(field)
            )
        checks["dataset_top_level_hash_match"] = (
            signature["dataset_hash"] == metadata.get("dataset_hash")
        )

        dataset_key = ["as_of_date", "symbol"]
        oof_key = ["prediction_date", "symbol", "prediction_timing"]
        dataset_columns_present = set(dataset_key).issubset(frame.columns)
        oof_columns_present = set(oof_key).issubset(oof.columns)
        dataset_duplicates = (
            int(frame.duplicated(dataset_key).sum())
            if dataset_columns_present
            else -1
        )
        oof_duplicates = (
            int(oof.duplicated(oof_key).sum()) if oof_columns_present else -1
        )
        oof_dates = pd.to_datetime(
            oof.get("prediction_date", pd.Series(dtype="string")),
            errors="coerce",
        ).dropna()
        oof_max = (
            None if oof_dates.empty else oof_dates.max().date().isoformat()
        )
        feature_columns = list(metadata.get("feature_columns") or [])
        target_values = sorted(
            oof.get("target", pd.Series(dtype="string"))
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        timing_values = sorted(
            oof.get("prediction_timing", pd.Series(dtype="string"))
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        checks.update({
            "dataset_key_columns_present": dataset_columns_present,
            "oof_key_columns_present": oof_columns_present,
            "dataset_duplicate_key_zero": dataset_duplicates == 0,
            "oof_duplicate_key_zero": oof_duplicates == 0,
            "dataset_max_matches_oof_max": (
                signature["dataset_max_date"] == oof_max
            ),
            "feature_count_matches_columns": (
                int(metadata.get("feature_count", -1)) == len(feature_columns)
                and len(feature_columns) > 0
            ),
            "target_matches": (
                metadata.get("target") == "future_top30_5d"
                and target_values == ["future_top30_5d"]
            ),
            "prediction_timing_matches": (
                metadata.get("prediction_timing") == "after_close"
                and timing_values == ["after_close"]
            ),
        })

        baseline_validator = {
            "attempted": False,
            "status": "skipped_environment_not_ready",
            "mismatch_fields": [],
        }
        warnings = []
        if environment_ready:
            baseline_validator["attempted"] = True
            try:
                validator = RegimeInteractionChallenger(
                    RegimeInteractionConfig(required_dataset_max_date=None)
                )
                _, baseline = validator.validate_baseline_contract(
                    paths["dataset"],
                    paths["baseline_oof"],
                    paths["baseline_metadata"],
                    paths["baseline_summary"],
                )
                date_contract = (
                    TrainingMemoryCounterfactual.validate_baseline_date_contract(
                        baseline
                    )
                )
                baseline_validator.update({
                    "status": "passed",
                    "date_contract": date_contract,
                })
            except BaselineContractError as exc:
                baseline_validator.update({
                    "status": "failed",
                    "mismatch_fields": [
                        str(item.get("field")) for item in exc.mismatches
                    ],
                })
                checks["shared_baseline_validator_passed"] = False
            except (ImportError, OSError, ValueError) as exc:
                baseline_validator.update({
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                checks["shared_baseline_validator_passed"] = False
            else:
                checks["shared_baseline_validator_passed"] = True
        else:
            warnings.append(
                "full_baseline_validator_skipped_until_python_environment_is_ready"
            )

        blockers = sorted(name for name, passed in checks.items() if not passed)
        return {
            "data_contract_ready": not blockers,
            "dataset_signature": signature,
            "baseline_metadata_dataset_signature": metadata_signature,
            "dataset_row_count": int(len(frame)),
            "dataset_symbol_count": int(frame["symbol"].nunique())
            if "symbol" in frame.columns
            else 0,
            "dataset_duplicate_key_count": dataset_duplicates,
            "dataset_max_date": signature["dataset_max_date"],
            "oof_row_count": int(len(oof)),
            "oof_prediction_date_count": int(oof_dates.nunique()),
            "oof_duplicate_key_count": oof_duplicates,
            "oof_max_prediction_date": oof_max,
            "feature_count": int(metadata.get("feature_count", 0)),
            "target": metadata.get("target"),
            "prediction_timing": metadata.get("prediction_timing"),
            "checks": checks,
            "baseline_validator": baseline_validator,
            "baseline_summary_loaded": bool(summary),
            "blocking_reasons": blockers,
            "warnings": warnings,
        }

    def check_executable_contract(
        self,
        paths: dict[str, Path],
    ) -> dict[str, Any]:
        static_contract_mode = (
            self.config.workflow == POST_JULY_INDEPENDENT_REFRESH_WORKFLOW
        )
        required = (
            "baseline_oof",
            "executable_outcomes",
            "executable_metadata",
            "executable_audit",
            "executable_contract_manifest",
            "market_source_manifest",
        )
        missing = [name for name in required if not paths[name].is_file()]
        if missing:
            return self._blocked_contract(
                "executable_contract_ready",
                [f"missing_required_file:{name}" for name in missing],
            )
        replay_error: str | None = None
        try:
            metadata = json.loads(
                paths["executable_metadata"].read_text(encoding="utf-8")
            )
            manifest_payload = json.loads(
                paths["executable_contract_manifest"].read_text(
                    encoding="utf-8"
                )
            )
            source_integrity = self._verify_market_sources(
                paths["market_source_manifest"]
            )
            historical_market_hash = manifest_payload.get("market_data_hash")
            current_market_hash = (
                historical_market_hash
                if static_contract_mode
                else (
                    metadata.get("market_data_hash")
                    if source_integrity["source_snapshot_unchanged"]
                    else None
                )
            )
            frozen = validate_frozen_contract_manifest(
                paths["executable_contract_manifest"],
                outcomes_path=paths["executable_outcomes"],
                metadata_path=paths["executable_metadata"],
                audit_path=paths["executable_audit"],
                baseline_oof_path=paths["baseline_oof"],
                current_market_data_hash=current_market_hash,
            )
            replay = None
            if static_contract_mode:
                try:
                    replay = build_evaluator_from_metadata(
                        metadata,
                        allow_legacy_best_effort=False,
                    )
                except (OSError, ValueError) as exc:
                    replay_error = f"{type(exc).__name__}:{exc}"
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            blocked = self._blocked_contract(
                "executable_contract_ready",
                [
                    "executable_contract_read_failed:"
                    f"{type(exc).__name__}:{exc}"
                ],
            )
            blocked["exception_type"] = type(exc).__name__
            blocked["exception_message"] = str(exc)
            return blocked

        stored_contract_replayable = (
            bool(replay.report.get("stored_contract_replayable"))
            if replay is not None
            else (False if static_contract_mode else None)
        )
        declared_historical_market_hash_match = bool(
            historical_market_hash
            and historical_market_hash == metadata.get("market_data_hash")
        )
        blockers = []
        if not frozen["frozen_outcomes_contract_valid"]:
            blockers.extend(frozen["validation_errors"])
        if static_contract_mode and not stored_contract_replayable:
            blockers.append("stored_contract_not_replayable")
        if replay_error is not None:
            blockers.append(f"stored_contract_replay_unreadable:{replay_error}")
        if static_contract_mode and not declared_historical_market_hash_match:
            blockers.append("declared_historical_market_data_hash_mismatch")
        if (
            not static_contract_mode
            and not source_integrity["source_snapshot_unchanged"]
        ):
            blockers.append("market_source_snapshot_changed")
        manifest = dict(frozen.get("manifest") or {})
        warnings = []
        if (
            static_contract_mode
            and not source_integrity["source_snapshot_unchanged"]
        ):
            warnings.append(
                "historical_source_bytes_drift_expected_for_mutable_canonical_cache"
            )
        ready = bool(not blockers)
        return {
            "executable_contract_ready": ready,
            "contract_validation_mode": (
                "frozen_static_integrity"
                if static_contract_mode
                else "frozen_source_snapshot"
            ),
            "frozen_outcomes_contract_valid": bool(
                frozen["frozen_outcomes_contract_valid"]
            ),
            "outcomes_hash_match": bool(frozen["outcomes_hash_match"]),
            "metadata_hash_match": bool(frozen["metadata_hash_match"]),
            "audit_hash_match": bool(frozen["audit_hash_match"]),
            "baseline_oof_hash_match": bool(
                frozen["baseline_oof_hash_match"]
            ),
            "market_source_manifest_hash_match": bool(
                frozen["market_source_manifest_hash_match"]
            ),
            "market_data_hash_match": bool(frozen["market_data_hash_match"]),
            "historical_market_data_hash": historical_market_hash,
            "historical_market_data_hash_declared_match": (
                declared_historical_market_hash_match
            ),
            "stored_contract_replayable": stored_contract_replayable,
            "stored_contract_replay_error": replay_error,
            "current_mutable_cache_matches_historical_snapshot": bool(
                source_integrity["source_snapshot_unchanged"]
            ),
            "tradability_rule_version_match": bool(
                frozen["tradability_rule_version_match"]
            ),
            "cost_config_match": bool(frozen["cost_config_match"]),
            "duplicate_key_count_match": bool(
                frozen["duplicate_key_count_match"]
            ),
            "market_data_hash": manifest.get("market_data_hash"),
            "market_snapshot_verification_method": (
                "frozen_source_hashes_and_reader_contract"
            ),
            "market_source_integrity": source_integrity,
            "validation_errors": frozen["validation_errors"],
            "blocking_reasons": sorted(set(blockers)),
            "warnings": warnings,
        }

    def _verify_market_sources(self, manifest_path: Path) -> dict[str, Any]:
        frame = pd.read_csv(manifest_path, low_memory=False)
        required = {
            "source_path",
            "source_file_sha256",
            "manifest_sha256",
            "reader_contract_version",
        }
        if not required.issubset(frame.columns):
            return {
                "source_snapshot_unchanged": False,
                "row_count": int(len(frame)),
                "missing_columns": sorted(required.difference(frame.columns)),
                "missing_source_count": 0,
                "source_hash_mismatch_count": 0,
                "manifest_hash_mismatch_count": 0,
                "mismatches": [],
            }
        missing_source = 0
        source_mismatch = 0
        manifest_mismatch = 0
        mismatches: list[dict[str, Any]] = []
        for row in frame.itertuples(index=False):
            source = self._resolve(str(row.source_path))
            sidecar = source.with_suffix(source.suffix + ".manifest.json")
            reason = None
            if not source.is_file():
                missing_source += 1
                reason = "missing_source"
            elif file_sha256(source) != str(row.source_file_sha256):
                source_mismatch += 1
                reason = "source_hash_mismatch"
            expected_manifest_hash = str(row.manifest_sha256)
            if expected_manifest_hash not in {"", "nan", "None"}:
                if not sidecar.is_file() or file_sha256(sidecar) != expected_manifest_hash:
                    manifest_mismatch += 1
                    reason = reason or "manifest_hash_mismatch"
            if reason and len(mismatches) < 100:
                mismatches.append({
                    "symbol": str(getattr(row, "symbol", "")),
                    "source_path": str(source),
                    "reason": reason,
                })
        unchanged = not (
            missing_source or source_mismatch or manifest_mismatch
        )
        return {
            "source_snapshot_unchanged": unchanged,
            "row_count": int(len(frame)),
            "source_symbol_count": int(frame.get("symbol", pd.Series()).nunique()),
            "missing_columns": [],
            "missing_source_count": missing_source,
            "source_hash_mismatch_count": source_mismatch,
            "manifest_hash_mismatch_count": manifest_mismatch,
            "reader_contract_versions": sorted(
                frame["reader_contract_version"].dropna().astype(str).unique().tolist()
            ),
            "mismatches": mismatches,
        }

    def _dependency_declarations(self) -> dict[str, Any]:
        candidates = sorted({
            *self.root.glob("requirements*.txt"),
            *self.root.glob("pyproject.toml"),
        })
        declarations = []
        declared_in = []
        for path in candidates:
            text = path.read_text(encoding="utf-8", errors="replace")
            declared = "scikit-learn" in text.lower()
            declarations.append({
                "path": str(path),
                "scikit_learn_declared": declared,
            })
            if declared:
                declared_in.append(str(path))
        requirements = self.root / "requirements.txt"
        repair_commands = (
            [f"{VENV_PYTHON} -m pip install -r requirements.txt"]
            if requirements.is_file()
            else []
        )
        return {
            "files_checked": declarations,
            "scikit_learn_declared": bool(declared_in),
            "scikit_learn_declared_in": declared_in,
            "repair_commands": repair_commands,
        }

    def _paths(self) -> dict[str, Path]:
        paths = {
            "dataset": self._resolve(self.config.dataset),
            "baseline_oof": self._resolve(self.config.baseline_oof),
            "baseline_metadata": self._resolve(self.config.baseline_metadata),
            "baseline_summary": self._resolve(self.config.baseline_summary),
            "executable_outcomes": self._resolve(self.config.executable_outcomes),
            "executable_metadata": self._resolve(self.config.executable_metadata),
            "executable_audit": self._resolve(self.config.executable_audit),
            "executable_contract_manifest": self._resolve(
                self.config.executable_contract_manifest
            ),
            "market_source_manifest": self._resolve(
                self.config.market_source_manifest
            ),
        }
        if self.config.workflow == NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW:
            root = self._resolve(self.config.nonlinear_candidate_dir)
            candidate = NonlinearCandidateFailureDiagnostics.candidate_paths(
                root
            )
            paths.update({
                "nonlinear_summary": candidate["summary"],
                "nonlinear_metadata": candidate["metadata"],
                "nonlinear_candidate_oof": candidate["candidate_oof"],
                "nonlinear_by_date": candidate["by_date"],
                "nonlinear_by_month": candidate["by_month"],
                "nonlinear_by_week": candidate["by_week"],
                "nonlinear_by_period": candidate["by_period"],
                "nonlinear_window_audit": candidate["window_audit"],
                "nonlinear_acceptance_spec": candidate["acceptance_spec"],
                "nonlinear_errata": candidate["errata"],
            })
        if self.config.workflow == OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW:
            gate_paths = OpportunityGateFailureDiagnostics.input_paths(
                gate_dir=self._resolve(self.config.opportunity_gate_dir),
                dataset_path=paths["dataset"],
                baseline_oof_path=paths["baseline_oof"],
                baseline_metadata_path=paths["baseline_metadata"],
                baseline_summary_path=paths["baseline_summary"],
                executable_dir=paths["executable_outcomes"].parent,
                archive_manifest_path=self._resolve(self.config.archive_manifest),
                state_document_path=self._resolve(self.config.state_document),
            )
            paths.update(gate_paths)
            paths["gate_failure_output"] = self._resolve(
                self.config.opportunity_gate_failure_output
            )
        if self.config.workflow == POST_JULY_INDEPENDENT_REFRESH_WORKFLOW:
            paths.update({
                "post_july_working_dataset": self._resolve(
                    self.config.post_july_working_dataset
                ),
                "post_july_working_dataset_metadata": self._resolve(
                    str(self.config.post_july_working_dataset) + ".meta.json"
                ),
                "post_july_frozen_dataset": self._resolve(
                    self.config.post_july_frozen_dataset
                ),
                "post_july_output_dir": self._resolve(
                    self.config.post_july_output_dir
                ),
            })
        return paths

    def _resolve(self, path: str | Path) -> Path:
        candidate = Path(path)
        return candidate.resolve() if candidate.is_absolute() else (self.root / candidate).resolve()

    @staticmethod
    def _is_relative_to(path: Path, parent: Path) -> bool:
        try:
            path.relative_to(parent)
        except ValueError:
            return False
        return True

    @staticmethod
    def _blocked_contract(key: str, blockers: list[str]) -> dict[str, Any]:
        return {
            key: False,
            "blocking_reasons": sorted(set(blockers)),
            "warnings": [],
        }

    @staticmethod
    def _input_hashes(paths: dict[str, Path]) -> dict[str, str]:
        return {
            name: file_sha256(path)
            for name, path in sorted(paths.items())
            if path.is_file()
        }
