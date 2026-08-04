"""Stable Shadow batch identity and atomic history persistence.

``generated_at`` is intentionally part of both identity hashes. Independently
built Manifests are idempotent only when their complete content, including that
timestamp, is identical; a later generation time represents a new batch.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


GENERATION_MODES = ("live_shadow", "historical_replay")

SHADOW_MANIFEST_REQUIRED_FIELDS = (
    "manifest_id",
    "shadow_batch_id",
    "model_name",
    "model_version",
    "target",
    "model_type",
    "model_parameters",
    "feature_count",
    "feature_columns",
    "feature_columns_hash",
    "dataset_path",
    "dataset_hash",
    "training_start_date",
    "training_end_date",
    "label_maturity_cutoff",
    "purge_method",
    "purge_version",
    "universe_mode",
    "universe_size",
    "prediction_timing",
    "top_k_definition",
    "random_seed",
    "prediction_date",
    "feature_cutoff_date",
    "generated_at",
    "generation_mode",
    "backfill",
    "git_commit",
    "research_only",
    "formal_recommendation_enabled",
)

SHADOW_HISTORY_MANIFEST_COLUMNS = (
    "shadow_batch_id",
    "manifest_id",
    "prediction_date",
    "model_version",
    "feature_columns_hash",
    "purge_version",
    "prediction_timing",
    "generation_mode",
    "backfill",
    "generated_at",
    "manifest_status",
)

MANIFEST_HISTORY_COLUMNS = (
    "shadow_batch_id",
    "manifest_id",
    "prediction_date",
    "feature_cutoff_date",
    "generated_at",
    "generation_mode",
    "backfill",
    "model_name",
    "model_version",
    "target",
    "model_type",
    "feature_count",
    "feature_columns_hash",
    "training_start_date",
    "training_end_date",
    "label_maturity_cutoff",
    "purge_version",
    "universe_mode",
    "universe_size",
    "prediction_timing",
    "dataset_hash",
    "git_commit",
    "manifest_path",
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _json_safe(value),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _normalized_timestamp(value: str | None) -> str:
    if value is None:
        return datetime.now().astimezone().isoformat(timespec="microseconds")
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed.isoformat(timespec="auto")


def _date_text(value: str | None, fallback: str = "unknown") -> str:
    if value is None or not str(value).strip():
        return fallback
    if str(value) == "unknown":
        return "unknown"
    return pd.Timestamp(value).date().isoformat()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    serialized = json.dumps(
        _json_safe(payload),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"
    _atomic_write_bytes(Path(path), serialized.encode("utf-8"))


def atomic_write_csv(path: str | Path, frame: pd.DataFrame) -> None:
    payload = frame.to_csv(index=False).encode("utf-8-sig")
    _atomic_write_bytes(Path(path), payload)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_columns_sha256(feature_columns: Iterable[str]) -> str:
    serialized = json.dumps(
        [str(column) for column in feature_columns],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def pipeline_model_parameters(pipeline: Any) -> dict[str, Any]:
    model = getattr(pipeline, "named_steps", {}).get("model")
    if model is None or not hasattr(model, "get_params"):
        return {"status": "unknown"}
    return _json_safe(model.get_params(deep=False))


def pipeline_model_type(pipeline: Any) -> str:
    model = getattr(pipeline, "named_steps", {}).get("model")
    if model is None:
        raise ValueError("model pipeline must contain a model step")
    model_class = type(model)
    if (
        model_class.__name__ == "LogisticRegression"
        and model_class.__module__.startswith("sklearn.linear_model")
    ):
        return "logistic"
    return f"{model_class.__module__}.{model_class.__name__}"


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    return value or None


def shadow_batch_id(manifest: dict[str, Any]) -> str:
    identity = {
        key: value
        for key, value in manifest.items()
        if key not in {"manifest_id", "shadow_batch_id"}
    }
    digest = hashlib.sha256(_canonical_json(identity).encode("utf-8")).hexdigest()
    return f"shadow_batch_{digest[:20]}"


def shadow_manifest_id(manifest: dict[str, Any]) -> str:
    payload = {key: value for key, value in manifest.items() if key != "manifest_id"}
    digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    return f"shadow_{digest[:20]}"


def build_shadow_manifest(
    *,
    model_name: str,
    model_version: str,
    target: str,
    model_type: str,
    model_parameters: dict[str, Any],
    feature_columns: Iterable[str],
    dataset_path: str | Path,
    training_start_date: str,
    training_end_date: str,
    label_maturity_cutoff: str,
    purge_method: str,
    purge_version: str,
    universe_mode: str,
    universe_size: int,
    prediction_timing: str,
    top_k_definition: str,
    random_seed: int,
    prediction_date: str | None = None,
    feature_cutoff_date: str | None = None,
    generation_mode: str = "live_shadow",
    backfill: bool | None = None,
    generated_at: str | None = None,
    dataset_hash: str | None = None,
    commit: str | None = None,
    batch_id: str | None = None,
    research_only: bool = True,
    formal_recommendation_enabled: bool = False,
) -> dict[str, Any]:
    if generation_mode not in GENERATION_MODES:
        raise ValueError(f"unsupported Shadow generation_mode: {generation_mode}")
    expected_backfill = generation_mode == "historical_replay"
    if backfill is not None and bool(backfill) != expected_backfill:
        raise ValueError("backfill must be false for live_shadow and true for historical_replay")
    features = [str(column) for column in feature_columns]
    dataset = Path(dataset_path)
    prediction = _date_text(prediction_date)
    feature_cutoff = _date_text(feature_cutoff_date, prediction)
    manifest: dict[str, Any] = {
        "model_name": str(model_name),
        "model_version": str(model_version),
        "target": str(target),
        "model_type": str(model_type),
        "model_parameters": _json_safe(model_parameters),
        "feature_count": int(len(features)),
        "feature_columns": features,
        "feature_columns_hash": feature_columns_sha256(features),
        "dataset_path": str(dataset),
        "dataset_hash": dataset_hash or file_sha256(dataset),
        "training_start_date": _date_text(training_start_date),
        "training_end_date": _date_text(training_end_date),
        "label_maturity_cutoff": _date_text(label_maturity_cutoff),
        "purge_method": str(purge_method),
        "purge_version": str(purge_version),
        "universe_mode": str(universe_mode),
        "universe_size": int(universe_size),
        "prediction_timing": str(prediction_timing),
        "top_k_definition": str(top_k_definition),
        "random_seed": int(random_seed),
        "prediction_date": prediction,
        "feature_cutoff_date": feature_cutoff,
        "generated_at": _normalized_timestamp(generated_at),
        "generation_mode": generation_mode,
        "backfill": expected_backfill,
        "git_commit": commit if commit is not None else git_commit(),
        "research_only": bool(research_only),
        "formal_recommendation_enabled": bool(formal_recommendation_enabled),
    }
    manifest["shadow_batch_id"] = str(batch_id or shadow_batch_id(manifest))
    manifest["manifest_id"] = shadow_manifest_id(manifest)
    missing = [field for field in SHADOW_MANIFEST_REQUIRED_FIELDS if field not in manifest]
    if missing:
        raise ValueError(f"shadow manifest fields missing: {missing}")
    return manifest


def write_shadow_manifest(
    output_dir: str | Path,
    manifest: dict[str, Any],
) -> tuple[str, Path]:
    payload = _json_safe(dict(manifest))
    if "shadow_batch_id" not in payload:
        payload["shadow_batch_id"] = shadow_batch_id(payload)
    expected_manifest_id = shadow_manifest_id(payload)
    supplied_manifest_id = payload.get("manifest_id")
    if supplied_manifest_id not in {None, expected_manifest_id}:
        raise ValueError("manifest_id conflicts with Manifest content")
    payload["manifest_id"] = expected_manifest_id
    missing = [field for field in SHADOW_MANIFEST_REQUIRED_FIELDS if field not in payload]
    if missing:
        raise ValueError(f"shadow manifest fields missing: {missing}")

    directory = Path(output_dir) / "manifests"
    path = directory / f"{expected_manifest_id}.json"
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"existing Shadow Manifest is unreadable: {path}") from exc
        if _canonical_json(existing) != _canonical_json(payload):
            raise ValueError(f"Manifest content conflict for {expected_manifest_id}")
    else:
        atomic_write_json(path, payload)
    manifest.clear()
    manifest.update(payload)
    return expected_manifest_id, path


def manifest_history_values(
    manifest_id: str,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    if str(manifest.get("manifest_id")) != str(manifest_id):
        raise ValueError("Manifest id does not match manifest payload")
    return {
        "shadow_batch_id": manifest["shadow_batch_id"],
        "manifest_id": manifest_id,
        "prediction_date": manifest["prediction_date"],
        "model_version": manifest["model_version"],
        "feature_columns_hash": manifest["feature_columns_hash"],
        "purge_version": manifest["purge_version"],
        "prediction_timing": manifest["prediction_timing"],
        "generation_mode": manifest["generation_mode"],
        "backfill": manifest["backfill"],
        "generated_at": manifest["generated_at"],
        "manifest_status": "available",
    }


def manifest_history_row(manifest: dict[str, Any], manifest_path: str | Path) -> dict[str, Any]:
    return {
        **{column: manifest.get(column) for column in MANIFEST_HISTORY_COLUMNS},
        "manifest_path": str(manifest_path),
    }


def _read_csv_strings(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def _blank(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").str.strip().eq("")


def union_shadow_history_schema(existing: pd.DataFrame) -> pd.DataFrame:
    result = existing.copy()
    for column in SHADOW_HISTORY_MANIFEST_COLUMNS:
        if column not in result.columns:
            result[column] = "legacy_unknown"
    legacy = _blank(result["shadow_batch_id"]) | result["shadow_batch_id"].eq(
        "legacy_unknown"
    )
    legacy &= _blank(result["manifest_id"]) | result["manifest_id"].eq(
        "legacy_unknown"
    )
    for column in SHADOW_HISTORY_MANIFEST_COLUMNS:
        missing = _blank(result[column])
        legacy_missing = legacy & missing
        if legacy_missing.any():
            result[column] = result[column].astype(object)
            result.loc[legacy_missing, column] = "legacy_unknown"
    result.loc[legacy, "manifest_status"] = "legacy_unknown"
    return result


def append_shadow_history(path: str | Path, output: pd.DataFrame) -> dict[str, int]:
    history_path = Path(path)
    required = set(SHADOW_HISTORY_MANIFEST_COLUMNS).difference({"manifest_status"})
    missing = sorted(required.difference(output.columns))
    if missing:
        raise ValueError(f"new Shadow rows are missing Manifest index columns: {missing}")
    for column in required:
        if _blank(output[column]).any() or output[column].astype(str).eq("legacy_unknown").any():
            raise ValueError(f"new Shadow rows contain an empty Manifest index: {column}")
    if output.duplicated(["shadow_batch_id", "symbol"]).any():
        raise ValueError("new Shadow batch contains duplicate shadow_batch_id + symbol keys")

    if history_path.exists():
        original = _read_csv_strings(history_path)
        original_columns = list(original.columns)
        existing = union_shadow_history_schema(original)
    else:
        original_columns = []
        existing = pd.DataFrame()
    columns = list(original_columns)
    for column in output.columns:
        if column not in columns:
            columns.append(column)
    for column in SHADOW_HISTORY_MANIFEST_COLUMNS:
        if column not in columns:
            columns.append(column)
    existing = existing.reindex(columns=columns, fill_value="")
    incoming = output.reindex(columns=columns, fill_value="").copy()

    existing_batches = existing.loc[
        ~existing.get("shadow_batch_id", pd.Series(dtype="string")).isin(
            ["", "legacy_unknown"]
        )
    ]
    batch_manifests = existing_batches.groupby("shadow_batch_id", sort=False)[
        "manifest_id"
    ].nunique()
    if batch_manifests.gt(1).any():
        raise ValueError("existing Shadow history maps one batch to multiple Manifests")
    known_pairs = set(
        existing_batches[["shadow_batch_id", "manifest_id"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    incoming_pairs = set(
        incoming[["shadow_batch_id", "manifest_id"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    for batch_id, manifest_id in incoming_pairs:
        conflicts = [pair for pair in known_pairs if pair[0] == batch_id and pair[1] != manifest_id]
        if conflicts:
            raise ValueError(f"Shadow batch {batch_id} conflicts with existing manifest_id")

    existing_keys = set(
        existing_batches[["shadow_batch_id", "symbol"]].itertuples(index=False, name=None)
    )
    append_mask = pd.Series(
        [
            (str(row.shadow_batch_id), str(row.symbol)) not in existing_keys
            for row in incoming.reindex(
                columns=["shadow_batch_id", "symbol"],
                fill_value="",
            ).itertuples(index=False)
        ],
        index=incoming.index,
    )
    append_rows = incoming.loc[append_mask]
    schema_changed = columns != original_columns
    if schema_changed or not append_rows.empty or not history_path.exists():
        combined = pd.concat([existing, append_rows], ignore_index=True)
        atomic_write_csv(history_path, combined.reindex(columns=columns))
    return {
        "existing_rows": int(len(existing)),
        "appended_rows": int(len(append_rows)),
        "total_rows": int(len(existing) + len(append_rows)),
    }


def append_manifest_history(
    path: str | Path,
    manifest: dict[str, Any],
    manifest_path: str | Path,
) -> dict[str, int]:
    history_path = Path(path)
    row = pd.DataFrame([manifest_history_row(manifest, manifest_path)]).reindex(
        columns=MANIFEST_HISTORY_COLUMNS
    )
    if history_path.exists():
        history = _read_csv_strings(history_path)
        missing = sorted(set(MANIFEST_HISTORY_COLUMNS).difference(history.columns))
        if missing:
            raise ValueError(f"Manifest History schema is incomplete: {missing}")
        history = history.reindex(columns=MANIFEST_HISTORY_COLUMNS)
    else:
        history = pd.DataFrame(columns=MANIFEST_HISTORY_COLUMNS)
    if history["manifest_id"].duplicated().any():
        raise ValueError("Manifest History contains duplicate manifest_id values")
    if history["shadow_batch_id"].duplicated().any():
        raise ValueError("Manifest History contains duplicate shadow_batch_id values")

    manifest_id = str(manifest["manifest_id"])
    batch_id = str(manifest["shadow_batch_id"])
    same_manifest = history.loc[history["manifest_id"].astype(str).eq(manifest_id)]
    same_batch = history.loc[history["shadow_batch_id"].astype(str).eq(batch_id)]
    if not same_manifest.empty or not same_batch.empty:
        candidate = same_manifest if not same_manifest.empty else same_batch
        existing_values = candidate.iloc[0].fillna("").astype(str).to_dict()
        incoming_values = row.iloc[0].fillna("").astype(str).to_dict()
        if existing_values != incoming_values:
            raise ValueError("Manifest History identity conflicts with existing content")
        return {
            "existing_rows": int(len(history)),
            "appended_rows": 0,
            "total_rows": int(len(history)),
        }

    combined = pd.concat([history, row], ignore_index=True)
    atomic_write_csv(history_path, combined.reindex(columns=MANIFEST_HISTORY_COLUMNS))
    return {
        "existing_rows": int(len(history)),
        "appended_rows": 1,
        "total_rows": int(len(combined)),
    }


def annotate_shadow_manifest_status(frame: pd.DataFrame) -> pd.DataFrame:
    result = union_shadow_history_schema(frame)
    manifest_values = result["manifest_id"].astype("string").str.strip()
    batch_values = result["shadow_batch_id"].astype("string").str.strip()
    legacy = manifest_values.isna() | manifest_values.isin(["", "legacy_unknown"])
    legacy &= batch_values.isna() | batch_values.isin(["", "legacy_unknown"])
    result.loc[legacy, "manifest_id"] = "legacy_unknown"
    result.loc[legacy, "shadow_batch_id"] = "legacy_unknown"
    result.loc[legacy, "manifest_status"] = "legacy_unknown"
    available = ~legacy & _blank(result["manifest_status"])
    result.loc[available, "manifest_status"] = "available"
    return result
