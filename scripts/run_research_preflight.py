from __future__ import annotations

import argparse
from pathlib import Path

from src.research.research_preflight import (
    DEFAULT_BASELINE_METADATA,
    DEFAULT_BASELINE_OOF,
    DEFAULT_BASELINE_SUMMARY,
    DEFAULT_DATASET,
    DEFAULT_EXECUTABLE_AUDIT,
    DEFAULT_EXECUTABLE_CONTRACT_MANIFEST,
    DEFAULT_EXECUTABLE_METADATA,
    DEFAULT_EXECUTABLE_OUTCOMES,
    DEFAULT_MARKET_SOURCE_MANIFEST,
    DEFAULT_POST_JULY_OUTPUT,
    DEFAULT_POST_JULY_TARGET_DATE,
    DEFAULT_POST_JULY_WORKING_DATASET,
    NONLINEAR_WORKFLOW,
    NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
    BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
    OPPORTUNITY_GATE_WORKFLOW,
    OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW,
    POST_JULY_INDEPENDENT_REFRESH_WORKFLOW,
    PROJECT_ROOT,
    ResearchPreflight,
    ResearchPreflightConfig,
    WORKFLOW,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only StockLens AI research workflow preflight"
    )
    parser.add_argument(
        "--workflow",
        choices=[
            WORKFLOW,
            NONLINEAR_WORKFLOW,
            NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
            BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
            OPPORTUNITY_GATE_WORKFLOW,
            OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW,
            POST_JULY_INDEPENDENT_REFRESH_WORKFLOW,
        ],
        default=WORKFLOW,
    )
    parser.add_argument(
        "--output",
        default=None,
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--baseline-oof", default=DEFAULT_BASELINE_OOF)
    parser.add_argument(
        "--baseline-metadata", default=DEFAULT_BASELINE_METADATA
    )
    parser.add_argument("--baseline-summary", default=DEFAULT_BASELINE_SUMMARY)
    parser.add_argument(
        "--executable-outcomes", default=DEFAULT_EXECUTABLE_OUTCOMES
    )
    parser.add_argument(
        "--executable-metadata", default=DEFAULT_EXECUTABLE_METADATA
    )
    parser.add_argument("--executable-audit", default=DEFAULT_EXECUTABLE_AUDIT)
    parser.add_argument(
        "--executable-contract-manifest",
        default=DEFAULT_EXECUTABLE_CONTRACT_MANIFEST,
    )
    parser.add_argument(
        "--market-source-manifest", default=DEFAULT_MARKET_SOURCE_MANIFEST
    )
    parser.add_argument(
        "--nonlinear-candidate-dir",
        default="data/ml/challengers/nonlinear_same_target_v1",
    )
    parser.add_argument(
        "--opportunity-gate-dir",
        default="data/ml/exposure_research/opportunity_gate_v1",
    )
    parser.add_argument(
        "--opportunity-gate-failure-output",
        default="data/ml/exposure_research/opportunity_gate_v1_failure_diagnostics",
    )
    parser.add_argument(
        "--archive-manifest",
        default="data/research_state/july_2026_research_archive_manifest.json",
    )
    parser.add_argument("--state-document", default="docs/current_research_state.md")
    parser.add_argument(
        "--post-july-working-dataset",
        default=DEFAULT_POST_JULY_WORKING_DATASET,
    )
    parser.add_argument(
        "--post-july-frozen-dataset",
        default="data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv",
    )
    parser.add_argument(
        "--post-july-executable-contract-dir",
        default="data/ml/executable_evaluation_runs/month_end_20260731_contract_a",
    )
    parser.add_argument(
        "--post-july-canonical-cache-dir",
        default="data/ml/cache/baostock/1d/qfq",
    )
    parser.add_argument(
        "--post-july-target-date", default=DEFAULT_POST_JULY_TARGET_DATE
    )
    parser.add_argument(
        "--post-july-output-dir",
        default=DEFAULT_POST_JULY_OUTPUT,
    )
    return parser


def execute(args: argparse.Namespace) -> dict:
    service = ResearchPreflight(ResearchPreflightConfig(
        workflow=args.workflow,
        project_root=args.project_root,
        dataset=args.dataset,
        baseline_oof=args.baseline_oof,
        baseline_metadata=args.baseline_metadata,
        baseline_summary=args.baseline_summary,
        executable_outcomes=args.executable_outcomes,
        executable_metadata=args.executable_metadata,
        executable_audit=args.executable_audit,
        executable_contract_manifest=args.executable_contract_manifest,
        market_source_manifest=args.market_source_manifest,
        nonlinear_candidate_dir=args.nonlinear_candidate_dir,
        opportunity_gate_dir=args.opportunity_gate_dir,
        opportunity_gate_failure_output=args.opportunity_gate_failure_output,
        archive_manifest=args.archive_manifest,
        state_document=args.state_document,
        post_july_working_dataset=args.post_july_working_dataset,
        post_july_frozen_dataset=args.post_july_frozen_dataset,
        post_july_executable_contract_dir=args.post_july_executable_contract_dir,
        post_july_canonical_cache_dir=args.post_july_canonical_cache_dir,
        post_july_target_date=args.post_july_target_date,
        post_july_output_dir=args.post_july_output_dir,
    ))
    output = args.output or (
        "data/research_state/opportunity_gate_failure_diagnostics_preflight.json"
        if args.workflow == OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW
        else (
        "data/research_state/opportunity_gate_preflight.json"
        if args.workflow == OPPORTUNITY_GATE_WORKFLOW
        else (
        "data/research_state/baseline_failure_opportunity_preflight.json"
        if args.workflow == BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW
        else (
        "data/research_state/post_july_independent_refresh_preflight.json"
        if args.workflow == POST_JULY_INDEPENDENT_REFRESH_WORKFLOW
        else (
            "data/research_state/nonlinear_failure_diagnostics_preflight.json"
        if args.workflow == NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW
        else (
            "data/research_state/nonlinear_same_target_preflight.json"
            if args.workflow == NONLINEAR_WORKFLOW
            else "data/research_state/training_memory_preflight.json"
        )))))
    )
    return service.run(output)


def main() -> None:
    args = build_parser().parse_args()
    report = execute(args)
    print("Research Preflight")
    print(
        "Python environment: "
        + ("PASSED" if report["environment_ready"] else "FAILED")
    )
    print(
        "Data contract: "
        + ("PASSED" if report["data_contract_ready"] else "FAILED")
    )
    print(
        "Executable contract: "
        + ("PASSED" if report["executable_contract_ready"] else "FAILED")
    )
    print("Workflow ready: " + str(report["workflow_ready"]).upper())
    print("Report: " + str(Path(report["report_path"])))


if __name__ == "__main__":
    main()
