from __future__ import annotations

import json
import inspect
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd

from src.ml.shadow_manifest import atomic_write_json, file_sha256


WORKFLOW_VERSION = "unified_daily_research_v1"
DEFAULT_INITIAL_REVIEW_ANCHOR_DATE = "2026-07-24"
STAGE_STATUSES = {
    "pending",
    "running",
    "success",
    "skipped",
    "blocked",
    "failed",
}


@dataclass(frozen=True)
class StageSpec:
    name: str
    command: tuple[str, ...] | None = None
    dependencies: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class WorkflowRunContext:
    profile: str
    as_of: str
    run_id: str
    project_root: Path
    dry_run: bool
    stage_output_path: Path


STAGES: dict[str, StageSpec] = {
    "preflight": StageSpec("preflight"),
    "dataset_update": StageSpec(
        "dataset_update",
        ("-m", "scripts.build_ml_research_dataset"),
        ("preflight",),
    ),
    "baseline_prediction_or_oof_extension": StageSpec(
        "baseline_prediction_or_oof_extension",
        None,
        ("dataset_update",),
        "Baseline extension hook; full OOF is never implied.",
    ),
    "live_shadow_generation": StageSpec(
        "live_shadow_generation",
        ("-m", "scripts.generate_ml_shadow_signals"),
        ("baseline_prediction_or_oof_extension",),
    ),
    "shadow_outcome_update": StageSpec(
        "shadow_outcome_update",
        ("-m", "scripts.update_ml_shadow_outcomes"),
        ("live_shadow_generation",),
    ),
    "recommendation_tracking_update": StageSpec(
        "recommendation_tracking_update",
        ("-m", "scripts.update_recommendation_tracking"),
        ("preflight",),
    ),
    "feedback_outcome_update": StageSpec(
        "feedback_outcome_update",
        ("-m", "scripts.update_feedback"),
        ("recommendation_tracking_update",),
    ),
    "sell_outcome_update": StageSpec(
        "sell_outcome_update",
        ("-m", "scripts.update_sell_signal_outcomes", "--mode", "update"),
        ("preflight",),
    ),
    "tracking_data_quality": StageSpec(
        "tracking_data_quality",
        ("-m", "scripts.audit_recommendation_tracking_feedback"),
        ("preflight",),
    ),
    "executable_evaluation_update": StageSpec(
        "executable_evaluation_update",
        ("-m", "scripts.run_executable_evaluation", "--mode", "audit"),
        ("preflight",),
    ),
    "temporal_stability": StageSpec(
        "temporal_stability",
        None,
        ("baseline_oof_extension_hook",),
    ),
    "failure_diagnostics": StageSpec(
        "failure_diagnostics",
        None,
        ("baseline_oof_extension_hook",),
    ),
    "non_overlapping_5d_cohort": StageSpec(
        "non_overlapping_5d_cohort",
        None,
        ("baseline_oof_extension_hook",),
    ),
    "dataset_status_hook": StageSpec("dataset_status_hook", None, ("preflight",)),
    "baseline_oof_extension_hook": StageSpec(
        "baseline_oof_extension_hook",
        None,
        ("dataset_status_hook",),
    ),
    "live_shadow_outcome": StageSpec(
        "live_shadow_outcome",
        ("-m", "scripts.update_ml_shadow_outcomes"),
        ("baseline_oof_extension_hook",),
    ),
    "tracking_feedback_outcome": StageSpec(
        "tracking_feedback_outcome",
        None,
        ("baseline_oof_extension_hook",),
    ),
    "unified_report": StageSpec("unified_report", None, ("preflight",)),
    "unified_five_day_report": StageSpec(
        "unified_five_day_report",
        None,
        (
            "temporal_stability",
            "failure_diagnostics",
            "non_overlapping_5d_cohort",
            "executable_evaluation_update",
        ),
    ),
}

PROFILES: dict[str, tuple[str, ...]] = {
    "offline-research": (
        "preflight",
        "tracking_data_quality",
        "executable_evaluation_update",
        "unified_report",
    ),
    "after-close": (
        "preflight",
        "dataset_update",
        "baseline_prediction_or_oof_extension",
        "live_shadow_generation",
        "shadow_outcome_update",
        "recommendation_tracking_update",
        "feedback_outcome_update",
        "sell_outcome_update",
        "executable_evaluation_update",
        "unified_report",
    ),
    "five-day-review": (
        "preflight",
        "dataset_status_hook",
        "baseline_oof_extension_hook",
        "live_shadow_outcome",
        "sell_outcome_update",
        "tracking_feedback_outcome",
        "temporal_stability",
        "failure_diagnostics",
        "non_overlapping_5d_cohort",
        "executable_evaluation_update",
        "unified_five_day_report",
    ),
}


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(
            row,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        + "\n"
        for row in rows
    ).encode("utf-8")
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


class UnifiedDailyResearchWorkflow:
    def __init__(
        self,
        *,
        project_root: str | Path = ".",
        clock: Callable[[], datetime] | None = None,
        stage_runner: Callable[..., dict[str, Any]] | None = None,
        initial_review_anchor_date: str | None = DEFAULT_INITIAL_REVIEW_ANCHOR_DATE,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.stage_runner = stage_runner or self._subprocess_runner
        self.initial_review_anchor_date = (
            self._date_text(initial_review_anchor_date)
            if initial_review_anchor_date
            else None
        )

    def run(
        self,
        *,
        profile: str,
        as_of: str | None = None,
        stages: Iterable[str] | None = None,
        skip_stages: Iterable[str] = (),
        dry_run: bool = True,
        resume: bool = False,
        output_dir: str | Path = "data/workflows/unified_daily_research",
        continue_on_error: bool = False,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        if profile not in PROFILES:
            raise ValueError(f"unknown workflow profile: {profile}")
        as_of_value = as_of or date.today().isoformat()
        enabled = self._select_stages(profile, stages, skip_stages)
        output_root = self._resolve_output(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        run_path, existing = self._run_path(
            output_root,
            profile,
            as_of_value,
            run_id,
            resume,
        )
        run_path.mkdir(parents=True, exist_ok=True)
        context = WorkflowRunContext(
            profile=profile,
            as_of=as_of_value,
            run_id=run_path.name,
            project_root=self.project_root,
            dry_run=bool(dry_run),
            stage_output_path=run_path / "stage_outputs",
        )
        context.stage_output_path.mkdir(parents=True, exist_ok=True)
        started = self.clock()
        preflight = self._preflight()
        stage_results = self._initial_results(enabled, existing, context)
        abort = False
        for stage_name in enabled:
            prior = stage_results.get(stage_name, {})
            if resume and prior.get("status") == "success":
                prior["resumed_without_rerun"] = True
                continue
            spec = STAGES[stage_name]
            blocked_by = [
                dependency
                for dependency in spec.dependencies
                if stage_results.get(dependency, {}).get("status")
                not in {"success", "skipped"}
            ]
            if abort:
                stage_results[stage_name] = self._stage_result(
                    spec,
                    "blocked",
                    command=self._command_for(spec, context),
                    blocked_by=["workflow_aborted"],
                )
                continue
            if blocked_by:
                stage_results[stage_name] = self._stage_result(
                    spec,
                    "blocked",
                    command=self._command_for(spec, context),
                    blocked_by=blocked_by,
                )
                continue
            if stage_name == "preflight":
                stage_results[stage_name] = self._stage_result(
                    spec,
                    "success",
                    outputs=preflight,
                )
                continue
            if spec.command is None and stage_name not in {
                "unified_report",
                "unified_five_day_report",
            }:
                stage_results[stage_name] = self._stage_result(
                    spec,
                    "blocked",
                    command=self._command_for(spec, context),
                    blocked_by=["stage_not_implemented"],
                    warnings=[
                        f"{stage_name} is an explicit unimplemented orchestration hook"
                    ],
                )
                continue
            if stage_name in {"unified_report", "unified_five_day_report"}:
                stage_results[stage_name] = self._stage_result(
                    spec,
                    "success",
                    command=(),
                    outputs={
                        "report_generated_by_workflow": True,
                        "as_of": as_of_value,
                    },
                )
                continue
            if dry_run:
                stage_results[stage_name] = self._stage_result(
                    spec,
                    "skipped",
                    command=self._command_for(spec, context),
                    warnings=["dry_run: command not executed"],
                )
                continue
            started_stage = time.perf_counter()
            try:
                result = self._invoke_stage_runner(spec, context)
                status = str(result.get("status", "success"))
                if status not in STAGE_STATUSES:
                    raise ValueError(f"invalid stage status: {status}")
                stage_results[stage_name] = self._stage_result(
                    spec,
                    status,
                    command=self._command_for(spec, context),
                    duration=time.perf_counter() - started_stage,
                    outputs=result.get("outputs", {}),
                    warnings=result.get("warnings", []),
                    errors=result.get("errors", []),
                )
                if status == "failed" and not continue_on_error:
                    abort = True
            except Exception as exc:
                stage_results[stage_name] = self._stage_result(
                    spec,
                    "failed",
                    command=self._command_for(spec, context),
                    duration=time.perf_counter() - started_stage,
                    errors=[f"{type(exc).__name__}: {exc}"],
                )
                if not continue_on_error:
                    abort = True

        finished = self.clock()
        overall = self._overall_status(stage_results, dry_run)
        manifest = {
            "workflow_version": WORKFLOW_VERSION,
            "run_id": run_path.name,
            "profile": profile,
            "as_of": as_of_value,
            "dry_run": bool(dry_run),
            "started_at": started.astimezone(timezone.utc).isoformat(),
            "finished_at": finished.astimezone(timezone.utc).isoformat(),
            "git_commit": preflight["git_commit"],
            "working_tree_dirty": preflight["working_tree_dirty"],
            "dataset_path": preflight["dataset_path"],
            "dataset_hash": preflight["dataset_hash"],
            "dataset_max_date": preflight["dataset_max_date"],
            "baseline_metadata_hash": preflight["baseline_metadata_hash"],
            "enabled_stages": enabled,
            "skipped_stages": [
                name
                for name, result in stage_results.items()
                if result["status"] == "skipped"
            ],
            "stage_status": {
                name: result["status"] for name, result in stage_results.items()
            },
            "overall_status": overall,
            "online_data_update_executed": self._online_update_executed(
                stage_results
            ),
            "future_trading_dates_fabricated": False,
            "initial_review_anchor_date": self.initial_review_anchor_date,
        }
        report = self._unified_report(
            preflight,
            stage_results,
            profile,
            as_of_value,
            run_path,
        )
        summary = {
            **report,
            "workflow_version": WORKFLOW_VERSION,
            "run_id": run_path.name,
            "profile": profile,
            "as_of": as_of_value,
            "dry_run": bool(dry_run),
            "overall_status": overall,
            "warnings": self._collect(stage_results, "warnings"),
            "errors": self._collect(stage_results, "errors"),
        }
        manifest_path = run_path / "workflow_manifest.json"
        results_path = run_path / "workflow_stage_results.json"
        summary_path = run_path / "workflow_summary.json"
        atomic_write_json(results_path, stage_results)
        atomic_write_json(summary_path, summary)
        atomic_write_json(manifest_path, manifest)
        self._append_history(output_root / "history.jsonl", manifest)
        return {
            "manifest": manifest,
            "stage_results": stage_results,
            "summary": summary,
            "outputs": {
                "manifest": str(manifest_path),
                "stage_results": str(results_path),
                "summary": str(summary_path),
                "history": str(output_root / "history.jsonl"),
            },
        }

    @staticmethod
    def _select_stages(
        profile: str,
        stages: Iterable[str] | None,
        skip_stages: Iterable[str],
    ) -> list[str]:
        requested = list(stages) if stages is not None else list(PROFILES[profile])
        unknown = sorted(set(requested).difference(STAGES))
        if unknown:
            raise ValueError(f"unknown workflow stages: {unknown}")
        skipped = set(skip_stages)
        unknown_skips = sorted(skipped.difference(STAGES))
        if unknown_skips:
            raise ValueError(f"unknown skipped stages: {unknown_skips}")
        return [stage for stage in requested if stage not in skipped]

    def _resolve_output(self, output: str | Path) -> Path:
        path = Path(output)
        return path if path.is_absolute() else self.project_root / path

    def _run_path(
        self,
        output_root: Path,
        profile: str,
        as_of: str,
        run_id: str | None,
        resume: bool,
    ) -> tuple[Path, dict[str, Any]]:
        if resume:
            candidates: list[tuple[Path, dict[str, Any]]] = []
            for manifest_path in output_root.glob("*/workflow_manifest.json"):
                try:
                    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if payload.get("profile") == profile and payload.get("as_of") == as_of:
                    candidates.append((manifest_path.parent, payload))
            if not candidates:
                raise FileNotFoundError("no matching workflow run is available to resume")
            path, _ = sorted(candidates, key=lambda item: item[0].name)[-1]
            results_path = path / "workflow_stage_results.json"
            existing = (
                json.loads(results_path.read_text(encoding="utf-8"))
                if results_path.exists()
                else {}
            )
            return path, existing
        if run_id is None:
            stamp = self.clock().astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            run_id = f"{as_of}-{profile}-{stamp}"
        if Path(run_id).name != run_id:
            raise ValueError("run_id must be a single path component")
        return output_root / run_id, {}

    @staticmethod
    def _initial_results(
        enabled: list[str],
        existing: dict[str, Any],
        context: WorkflowRunContext,
    ) -> dict[str, dict[str, Any]]:
        return {
            name: dict(existing.get(name) or {
                "stage": name,
                "status": "pending",
                "stage_duration": 0.0,
                "stage_command": list(
                    UnifiedDailyResearchWorkflow._command_for(
                        STAGES[name], context
                    )
                ),
                "stage_outputs": {},
                "warnings": [],
                "errors": [],
                "blocked_by": [],
            })
            for name in enabled
        }

    @staticmethod
    def _stage_result(
        spec: StageSpec,
        status: str,
        *,
        command: tuple[str, ...] | list[str] | None = None,
        duration: float = 0.0,
        outputs: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
        errors: list[str] | None = None,
        blocked_by: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "stage": spec.name,
            "status": status,
            "stage_duration": float(duration),
            "stage_command": list(
                spec.command or () if command is None else command
            ),
            "stage_outputs": outputs or {},
            "warnings": warnings or [],
            "errors": errors or [],
            "blocked_by": blocked_by or [],
        }

    def _preflight(self) -> dict[str, Any]:
        metadata_path = (
            self.project_root
            / "data/ml/evaluation/unified_model_evaluation_metadata.json"
        )
        metadata: dict[str, Any] = {}
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        dataset_value = metadata.get("dataset_path")
        dataset_path = (
            self.project_root / dataset_value
            if dataset_value and not Path(dataset_value).is_absolute()
            else Path(dataset_value) if dataset_value else None
        )
        return {
            "git_commit": None,
            "working_tree_dirty": None,
            "git_command_executed": False,
            "dataset_path": str(dataset_path) if dataset_path else None,
            "dataset_hash": (
                file_sha256(dataset_path)
                if dataset_path and dataset_path.exists()
                else metadata.get("dataset_hash")
            ),
            "dataset_max_date": (
                metadata.get("dataset_signature", {}).get("dataset_max_date")
            ),
            "baseline_metadata_path": str(metadata_path),
            "baseline_metadata_hash": (
                file_sha256(metadata_path) if metadata_path.exists() else None
            ),
            "baseline_metadata_available": metadata_path.exists(),
        }

    def _subprocess_runner(
        self,
        stage: StageSpec,
        context: WorkflowRunContext,
    ) -> dict[str, Any]:
        command = self._command_for(stage, context)
        if not command:
            return {
                "status": "blocked",
                "warnings": [f"{stage.name} is an explicit orchestration hook"],
            }
        process = subprocess.run(
            [sys.executable, *command],
            cwd=self.project_root,
            check=False,
            capture_output=True,
            text=True,
        )
        return {
            "status": "success" if process.returncode == 0 else "failed",
            "outputs": {
                "returncode": process.returncode,
                "stdout_tail": process.stdout[-4000:],
                "stderr_tail": process.stderr[-4000:],
            },
        }

    def _invoke_stage_runner(
        self,
        stage: StageSpec,
        context: WorkflowRunContext,
    ) -> dict[str, Any]:
        try:
            parameter_count = len(inspect.signature(self.stage_runner).parameters)
        except (TypeError, ValueError):
            parameter_count = 2
        if parameter_count >= 2:
            return self.stage_runner(stage, context)
        return self.stage_runner(stage)

    @staticmethod
    def _command_for(
        stage: StageSpec,
        context: WorkflowRunContext,
    ) -> tuple[str, ...]:
        if stage.command is None:
            return ()
        command = list(stage.command)
        stage_output = context.stage_output_path / stage.name
        if stage.name == "dataset_update":
            command.extend(["--end", context.as_of, "--incremental"])
        elif stage.name == "live_shadow_generation":
            command.extend([
                "--as-of-date",
                context.as_of,
                "--output-dir",
                str(stage_output),
            ])
        elif stage.name == "sell_outcome_update":
            command.extend([
                "--as-of-date",
                context.as_of,
                "--output-dir",
                str(stage_output),
            ])
        elif stage.name == "executable_evaluation_update":
            command.extend([
                "--overwrite",
                "--output-dir",
                str(stage_output),
            ])
        elif stage.name == "tracking_data_quality":
            command.extend([
                "--data-quality-dir",
                str(stage_output / "data_quality"),
                "--tracking-dir",
                str(stage_output / "tracking"),
                "--feedback-dir",
                str(stage_output / "feedback"),
            ])
        return tuple(command)

    @staticmethod
    def _online_update_executed(
        stage_results: dict[str, dict[str, Any]],
    ) -> bool:
        online_stages = {
            "dataset_update",
            "live_shadow_generation",
            "recommendation_tracking_update",
            "feedback_outcome_update",
            "sell_outcome_update",
        }
        return any(
            name in online_stages and result.get("status") == "success"
            for name, result in stage_results.items()
        )

    def _unified_report(
        self,
        preflight: dict[str, Any],
        stage_results: dict[str, dict[str, Any]],
        profile: str,
        as_of: str,
        run_path: Path,
    ) -> dict[str, Any]:
        stage_root = run_path / "stage_outputs"
        executable_current = (
            stage_root
            / "executable_evaluation_update"
            / "executable_evaluation_summary.json"
        )
        tracking_current = (
            stage_root
            / "tracking_data_quality"
            / "tracking"
            / "recommendation_tracking_data_quality.json"
        )
        feedback_current = (
            stage_root
            / "tracking_data_quality"
            / "feedback"
            / "signal_feedback_data_quality.json"
        )
        sell_current = (
            stage_root
            / "sell_outcome_update"
            / "sell_signal_outcome_summary.json"
        )
        module_specs = {
            "baseline": (
                "preflight",
                self.project_root
                / "data/ml/evaluation/unified_model_evaluation_summary.json",
            ),
            "challenger_archive": (
                "preflight",
                self.project_root
                / "data/ml/challengers/regime_interaction/ARCHIVED.json",
            ),
            "executable": (
                "executable_evaluation_update",
                executable_current
                if executable_current.exists()
                else self.project_root
                / "data/ml/executable_evaluation/executable_evaluation_summary.json",
            ),
            "tracking": (
                "tracking_data_quality",
                tracking_current
                if tracking_current.exists()
                else self.project_root
                / "data/recommendation_tracking/recommendation_tracking_data_quality.json",
            ),
            "feedback": (
                "tracking_data_quality",
                feedback_current
                if feedback_current.exists()
                else self.project_root
                / "data/feedback/signal_feedback_data_quality.json",
            ),
            "sell_outcome": (
                "sell_outcome_update",
                sell_current
                if sell_current.exists()
                else self.project_root
                / "data/tracking/sell_signal_outcome_summary.json",
            ),
        }
        artifacts = {
            name: self._artifact_record(
                path,
                stage_results.get(stage_name, {}).get("status", "missing"),
                as_of,
                stage_name,
                run_path,
            )
            for name, (stage_name, path) in module_specs.items()
        }
        payloads = {
            name: self._read_json_path(Path(record["artifact_path"]))
            if record["artifact_path"] else {}
            for name, record in artifacts.items()
        }
        stage_blockers = [
            name
            for name, result in stage_results.items()
            if result["status"] == "blocked"
        ]
        module_blockers = [
            f"{name}:{record['artifact_status']}"
            for name, record in artifacts.items()
            if record["artifact_status"] in {"missing", "blocked"}
        ]
        readiness = self._five_day_readiness(
            preflight,
            stage_results,
            profile,
            as_of,
            run_path.parent,
        )
        maturity_blockers = (
            [f"five_day_review:{readiness['status']}"]
            if profile == "five-day-review"
            and readiness["status"] != "ready"
            else []
        )
        blocked = sorted(set(
            stage_blockers + module_blockers + maturity_blockers
        ))
        executable = payloads["executable"]
        evaluation = payloads["baseline"]
        archive = payloads["challenger_archive"]
        tracking = payloads["tracking"]
        feedback = payloads["feedback"]
        sell = payloads["sell_outcome"]
        shadow_result = stage_results.get("live_shadow_generation", {})
        return {
            "data_status": (
                "available" if preflight["dataset_hash"] else "missing"
            ),
            "online_data_update_executed": self._online_update_executed(
                stage_results
            ),
            "baseline_historical_status": evaluation.get(
                "historical_signal_status", "unknown"
            ),
            "baseline_recent_status": evaluation.get(
                "recent_signal_status", "unknown"
            ),
            "executable_signal_status": executable.get(
                "executable_signal_status", "not_evaluated"
            ),
            "shadow_live_status": shadow_result.get("status", "not_executed"),
            "shadow_legacy_status": "legacy_unknown",
            "tracking_data_quality": self._quality_status(tracking),
            "feedback_data_quality": self._quality_status(feedback),
            "sell_outcome_status": (
                stage_results.get("sell_outcome_update", {}).get(
                    "status",
                    "existing" if sell else "not_evaluated",
                )
            ),
            "challenger_archive_status": archive.get("status", "not_archived"),
            "five_day_review_readiness": readiness["status"],
            "five_day_review_readiness_details": readiness,
            "module_artifacts": artifacts,
            "blocked_items": blocked,
            "next_actions": self._next_actions(blocked, executable),
            "champion_change_allowed": False,
            "formal_recommendation_generated": False,
        }

    def _artifact_record(
        self,
        path: Path,
        stage_status: str,
        workflow_as_of: str,
        stage_name: str,
        run_path: Path,
    ) -> dict[str, Any]:
        payload = self._read_json_path(path) if path.exists() else {}
        artifact_as_of = self._artifact_as_of(payload)
        if stage_status == "blocked":
            status = "blocked"
        elif (
            stage_status == "success"
            and path.exists()
            and run_path in path.parents
        ):
            status = "generated_this_run"
        elif not path.exists():
            status = "missing"
        elif artifact_as_of == workflow_as_of:
            status = "existing_current"
        else:
            status = "existing_stale"
        stat = path.stat() if path.exists() else None
        return {
            "module": stage_name,
            "current_run_stage_status": stage_status,
            "artifact_status": status,
            "artifact_path": str(path) if path.exists() else None,
            "artifact_hash": file_sha256(path) if path.exists() else None,
            "artifact_generated_at": (
                payload.get("generated_at")
                or payload.get("created_at")
                or (
                    datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat()
                    if stat else None
                )
            ),
            "artifact_as_of": artifact_as_of,
            "artifact_is_stale": status == "existing_stale",
        }

    @staticmethod
    def _artifact_as_of(payload: dict[str, Any]) -> str | None:
        for key in (
            "as_of",
            "as_of_date",
            "dataset_max_date",
            "prediction_date_max",
            "prediction_end",
        ):
            value = payload.get(key)
            if value:
                return str(value)[:10]
        return None

    def _five_day_readiness(
        self,
        preflight: dict[str, Any],
        stage_results: dict[str, dict[str, Any]],
        profile: str,
        as_of: str,
        output_root: Path,
    ) -> dict[str, Any]:
        current_max = preflight.get("dataset_max_date")
        last_review_max = None
        last_successful_review_date = None
        history_path = output_root / "history.jsonl"
        if history_path.exists():
            for line in history_path.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    item.get("profile") == "five-day-review"
                    and item.get("overall_status") == "success"
                ):
                    last_review_max = item.get("dataset_max_date")
                    last_successful_review_date = (
                        item.get("as_of")
                        or str(item.get("finished_at") or "")[:10]
                        or None
                    )
        if last_review_max:
            review_anchor_source = "last_successful_five_day_review"
            review_anchor_date = self._date_text(last_review_max)
        elif self.initial_review_anchor_date:
            review_anchor_source = "configured_initial_anchor"
            review_anchor_date = self.initial_review_anchor_date
        else:
            raise ValueError(
                "five-day review has no successful history and "
                "initial_review_anchor_date is not configured"
            )
        trading_dates = self._dataset_trading_dates(
            preflight.get("dataset_path")
        )
        if current_max:
            current_max = self._date_text(current_max)
            trading_dates = [
                value for value in trading_dates if value <= current_max
            ]
        new_dates = [
            value
            for value in trading_dates
            if value > review_anchor_date
        ]
        previous_dates = [
            value for value in trading_dates if value <= review_anchor_date
        ]
        previous_mature = self._mature_prediction_dates(previous_dates, horizon=5)
        current_mature = self._mature_prediction_dates(trading_dates, horizon=5)
        previous_mature_set = set(previous_mature)
        newly_matured = [
            value for value in current_mature if value not in previous_mature_set
        ]
        previous_non_overlapping = set(previous_mature[::5])
        current_non_overlapping = current_mature[::5]
        new_non_overlapping = [
            value
            for value in current_non_overlapping
            if value not in previous_non_overlapping
        ]
        required = list(PROFILES.get(profile, ()))
        unimplemented = [
            name
            for name in required
            if STAGES[name].command is None
            and name not in {"preflight", "unified_report", "unified_five_day_report"}
        ]
        manifested_live_batches = self._manifested_live_batch_count(
            review_anchor_date
        )
        if profile != "five-day-review":
            status = "not_ready"
        elif current_max is None:
            status = "not_ready"
        elif unimplemented:
            status = "blocked_by_unimplemented_stages"
        elif len(new_dates) < 5:
            status = "waiting_for_trading_days"
        elif not newly_matured:
            status = "waiting_for_5d_maturity"
        elif manifested_live_batches == 0:
            status = "waiting_for_manifested_live_batches"
        else:
            status = "ready"
        return {
            "status": status,
            "review_anchor_source": review_anchor_source,
            "review_anchor_date": review_anchor_date,
            "last_successful_review_date": last_successful_review_date,
            "last_review_dataset_max_date": last_review_max,
            "current_dataset_max_date": current_max,
            "new_trading_date_count": len(new_dates),
            "newly_matured_5d_prediction_date_count": len(newly_matured),
            "new_non_overlapping_5d_cohort_count": len(new_non_overlapping),
            "new_mature_5d_cohort_count": len(new_non_overlapping),
            "previous_latest_mature_5d_prediction_date": (
                previous_mature[-1] if previous_mature else None
            ),
            "current_latest_mature_5d_prediction_date": (
                current_mature[-1] if current_mature else None
            ),
            "newly_matured_5d_prediction_dates": newly_matured,
            "new_non_overlapping_5d_cohort_dates": new_non_overlapping,
            "manifested_live_batch_count": manifested_live_batches,
            "required_stage_implementation_status": {
                name: (
                    "implemented"
                    if STAGES[name].command is not None
                    or name in {"preflight", "unified_report", "unified_five_day_report"}
                    else "unimplemented"
                )
                for name in required
            },
            "unimplemented_stages": unimplemented,
            "as_of": as_of,
        }

    @staticmethod
    def _date_text(value: Any) -> str:
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            raise ValueError(f"invalid workflow date: {value!r}")
        return parsed.date().isoformat()

    @staticmethod
    def _mature_prediction_dates(
        trading_dates: Iterable[str],
        *,
        horizon: int,
    ) -> list[str]:
        values = sorted(dict.fromkeys(str(value) for value in trading_dates))
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        return values[:-horizon] if len(values) > horizon else []

    @staticmethod
    def _dataset_trading_dates(path_value: Any) -> list[str]:
        if not path_value:
            return []
        path = Path(path_value)
        if not path.exists():
            return []
        try:
            frame = pd.read_csv(
                path,
                usecols=lambda value: value in {
                    "as_of_date",
                    "prediction_date",
                    "date",
                },
                low_memory=False,
            )
        except (OSError, ValueError):
            return []
        for column in ("as_of_date", "prediction_date", "date"):
            if column in frame:
                values = pd.to_datetime(
                    frame[column], errors="coerce"
                ).dropna()
                return sorted(values.dt.date.astype(str).unique())
        return []

    def _manifested_live_batch_count(
        self, after_date: str | None
    ) -> int:
        shadow_root = self.project_root / "data/ml/shadow_mode"
        if not shadow_root.exists():
            return 0
        batch_ids: set[str] = set()
        for path in shadow_root.glob("*manifest*history*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                prediction = str(
                    item.get("prediction_date")
                    or item.get("prediction_end")
                    or ""
                )[:10]
                if item.get("run_type") != "live_shadow":
                    continue
                if after_date and prediction and prediction <= str(after_date):
                    continue
                if item.get("shadow_batch_id"):
                    batch_ids.add(str(item["shadow_batch_id"]))
        return len(batch_ids)

    @staticmethod
    def _quality_status(payload: dict[str, Any]) -> dict[str, Any]:
        if not payload:
            return {"status": "not_audited"}
        return {
            "status": "audited",
            "source_row_mode": payload.get("source_row_mode"),
            "raw_row_count": payload.get("raw_row_count"),
            "dedup_row_count": payload.get("dedup_row_count"),
            "duplicate_group_count": payload.get("duplicate_group_count"),
        }

    def _read_json(self, relative: str) -> dict[str, Any]:
        return self._read_json_path(self.project_root / relative)

    @staticmethod
    def _read_json_path(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    @staticmethod
    def _next_actions(
        blocked: list[str],
        executable: dict[str, Any],
    ) -> list[str]:
        actions: list[str] = []
        if executable.get("executable_signal_status") == "blocked":
            actions.append("extend reliable local open-price coverage")
        if blocked:
            actions.append("resolve blocked workflow dependencies")
        if not actions:
            actions.append("review existing research outputs")
        return actions

    @staticmethod
    def _collect(
        stage_results: dict[str, dict[str, Any]],
        field: str,
    ) -> list[str]:
        return [
            f"{stage}: {value}"
            for stage, result in stage_results.items()
            for value in result.get(field, [])
        ]

    @staticmethod
    def _overall_status(
        stage_results: dict[str, dict[str, Any]],
        dry_run: bool,
    ) -> str:
        statuses = {result["status"] for result in stage_results.values()}
        if "failed" in statuses:
            return "failed"
        if "blocked" in statuses:
            return "blocked"
        if dry_run:
            return "dry_run"
        return "success"

    @staticmethod
    def _append_history(path: Path, manifest: dict[str, Any]) -> None:
        rows: list[dict[str, Any]] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        rows = [row for row in rows if row.get("run_id") != manifest["run_id"]]
        rows.append(manifest)
        rows.sort(key=lambda row: str(row.get("run_id")))
        _atomic_write_jsonl(path, rows)
