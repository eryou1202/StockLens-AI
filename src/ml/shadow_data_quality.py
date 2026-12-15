"""Research-only quality ledger for managed ML Shadow batches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.ml.shadow_manifest import atomic_write_csv, file_sha256


QUALITY_AUDIT_TYPE = "historical_feature_drift_impact"
LEDGER_COLUMNS = (
    "as_of_date",
    "manifest_id",
    "shadow_batch_id",
    "generation_mode",
    "quality_audit_type",
    "quality_audit_version",
    "quality_audit_path",
    "quality_audit_sha256",
    "impact_status",
    "evaluation_eligible",
    "evaluation_exclusion_reason",
    "research_only",
)
LEDGER_IDENTITY_COLUMNS = (
    "as_of_date",
    "manifest_id",
    "shadow_batch_id",
    "quality_audit_type",
)
BATCH_IDENTITY_COLUMNS = (
    "as_of_date",
    "manifest_id",
    "shadow_batch_id",
    "generation_mode",
)
VALID_IMPACT_STATUSES = {
    "no_material_impact",
    "minor_ranking_impact",
    "material_ranking_impact",
}
MATERIAL_EXCLUSION_REASON = "historical_feature_drift_material_ranking_impact"


class ShadowDataQualityError(RuntimeError):
    """Raised when a quality finding cannot be linked without ambiguity."""


def empty_quality_ledger() -> pd.DataFrame:
    return pd.DataFrame(columns=LEDGER_COLUMNS)


def _text(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").str.strip()


def _bool_value(value: Any, *, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        raise ShadowDataQualityError(f"{field} is missing")
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ShadowDataQualityError(f"{field} has invalid boolean value: {value}")


def validate_quality_ledger(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(LEDGER_COLUMNS).difference(frame.columns))
    if missing:
        raise ShadowDataQualityError(f"quality ledger missing columns: {missing}")
    ledger = frame.reindex(columns=LEDGER_COLUMNS).copy()
    ledger["as_of_date"] = pd.to_datetime(
        ledger["as_of_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    for column in (
        "as_of_date",
        "manifest_id",
        "shadow_batch_id",
        "generation_mode",
        "quality_audit_type",
        "quality_audit_version",
        "quality_audit_path",
        "quality_audit_sha256",
        "impact_status",
    ):
        ledger[column] = _text(ledger[column])
        if ledger[column].eq("").any():
            raise ShadowDataQualityError(
                f"quality ledger contains blank required field: {column}"
            )
    invalid_impact = sorted(set(ledger["impact_status"]) - VALID_IMPACT_STATUSES)
    if invalid_impact:
        raise ShadowDataQualityError(
            f"quality ledger contains unsupported impact_status: {invalid_impact}"
        )
    ledger["evaluation_eligible"] = [
        _bool_value(value, field="evaluation_eligible")
        for value in ledger["evaluation_eligible"]
    ]
    ledger["research_only"] = [
        _bool_value(value, field="research_only")
        for value in ledger["research_only"]
    ]
    if not ledger["research_only"].all():
        raise ShadowDataQualityError("quality ledger must remain research_only")
    ledger["evaluation_exclusion_reason"] = _text(
        ledger["evaluation_exclusion_reason"]
    )
    excluded_without_reason = (
        ~ledger["evaluation_eligible"]
        & ledger["evaluation_exclusion_reason"].eq("")
    )
    if excluded_without_reason.any():
        raise ShadowDataQualityError(
            "excluded quality ledger rows require an exclusion reason"
        )
    if ledger.duplicated(list(LEDGER_IDENTITY_COLUMNS)).any():
        raise ShadowDataQualityError(
            "quality ledger contains duplicate batch/audit identity rows"
        )
    return ledger.sort_values(
        ["as_of_date", "manifest_id", "shadow_batch_id", "quality_audit_type"],
        kind="stable",
    ).reset_index(drop=True)


def read_quality_ledger(path: str | Path) -> pd.DataFrame:
    ledger_path = Path(path)
    if not ledger_path.exists():
        return empty_quality_ledger()
    frame = pd.read_csv(
        ledger_path,
        encoding="utf-8-sig",
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )
    return validate_quality_ledger(frame)


def quality_records_from_feature_drift_audit(
    audit_summary_path: str | Path,
) -> pd.DataFrame:
    path = Path(audit_summary_path)
    if not path.exists():
        raise ShadowDataQualityError(f"quality audit summary not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ShadowDataQualityError(
            f"quality audit summary is unreadable: {path}"
        ) from exc
    if payload.get("audit_completed") is not True:
        raise ShadowDataQualityError("quality audit is not completed")
    if payload.get("protected_artifacts_unchanged") is not True:
        raise ShadowDataQualityError("quality audit did not preserve protected artifacts")
    audit_version = str(payload.get("audit_version") or "").strip()
    if not audit_version:
        raise ShadowDataQualityError("quality audit version is missing")
    source_hash = file_sha256(path)
    rows: list[dict[str, Any]] = []
    for result in payload.get("date_results") or []:
        identity = result.get("original_batch_identity") or {}
        impact_status = str(result.get("impact_status") or "").strip()
        if impact_status not in VALID_IMPACT_STATUSES:
            raise ShadowDataQualityError(
                f"unsupported quality impact_status: {impact_status or 'missing'}"
            )
        as_of_date = identity.get("prediction_date") or identity.get("as_of_date")
        required_identity = {
            "as_of_date": as_of_date,
            "manifest_id": identity.get("manifest_id"),
            "shadow_batch_id": identity.get("shadow_batch_id"),
            "generation_mode": identity.get("generation_mode"),
        }
        if any(not str(value or "").strip() for value in required_identity.values()):
            raise ShadowDataQualityError(
                "quality audit result has incomplete original_batch_identity"
            )
        eligible = impact_status != "material_ranking_impact"
        rows.append({
            **required_identity,
            "quality_audit_type": QUALITY_AUDIT_TYPE,
            "quality_audit_version": audit_version,
            "quality_audit_path": str(path),
            "quality_audit_sha256": source_hash,
            "impact_status": impact_status,
            "evaluation_eligible": eligible,
            "evaluation_exclusion_reason": (
                "" if eligible else MATERIAL_EXCLUSION_REASON
            ),
            "research_only": True,
        })
    if not rows:
        raise ShadowDataQualityError("quality audit contains no date results")
    return validate_quality_ledger(pd.DataFrame(rows))


def import_quality_audit(
    audit_summary_path: str | Path,
    ledger_path: str | Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Append deterministic findings; conflicting conclusions require review."""

    existing = read_quality_ledger(ledger_path)
    incoming = quality_records_from_feature_drift_audit(audit_summary_path)
    existing_by_key = {
        tuple(str(row[column]) for column in LEDGER_IDENTITY_COLUMNS): row
        for _, row in existing.iterrows()
    }
    appended: list[pd.Series] = []
    idempotent_count = 0
    for _, row in incoming.iterrows():
        key = tuple(str(row[column]) for column in LEDGER_IDENTITY_COLUMNS)
        known = existing_by_key.get(key)
        if known is None:
            appended.append(row)
            continue
        known_values = known.reindex(LEDGER_COLUMNS).to_dict()
        incoming_values = row.reindex(LEDGER_COLUMNS).to_dict()
        if known_values != incoming_values:
            raise ShadowDataQualityError(
                "conflicting quality audit conclusion for batch identity; "
                "manual review is required"
            )
        idempotent_count += 1
    combined = existing.copy()
    if appended:
        combined = pd.concat(
            [combined, pd.DataFrame(appended).reindex(columns=LEDGER_COLUMNS)],
            ignore_index=True,
        )
    combined = validate_quality_ledger(combined)
    ledger_path = Path(ledger_path)
    if appended or not ledger_path.exists():
        atomic_write_csv(ledger_path, combined)
    return combined, {
        "incoming_record_count": int(len(incoming)),
        "appended_record_count": int(len(appended)),
        "idempotent_record_count": int(idempotent_count),
        "ledger_row_count": int(len(combined)),
        "conflicting_audit_policy": "reject_manual_review_required",
    }


def _effective_batch_quality(ledger: pd.DataFrame) -> pd.DataFrame:
    if ledger.empty:
        return pd.DataFrame(columns=[
            *BATCH_IDENTITY_COLUMNS,
            "quality_audited",
            "evaluation_eligible",
            "evaluation_exclusion_reason",
            "impact_status",
        ])
    validated = validate_quality_ledger(ledger)
    rows: list[dict[str, Any]] = []
    for identity, group in validated.groupby(
        list(BATCH_IDENTITY_COLUMNS), sort=True, dropna=False
    ):
        excluded = group.loc[~group["evaluation_eligible"]]
        eligible = excluded.empty
        impacts = set(group["impact_status"])
        if "material_ranking_impact" in impacts:
            impact = "material_ranking_impact"
        elif "minor_ranking_impact" in impacts:
            impact = "minor_ranking_impact"
        else:
            impact = "no_material_impact"
        reasons = sorted(
            set(excluded["evaluation_exclusion_reason"].astype(str)) - {""}
        )
        rows.append({
            **dict(zip(BATCH_IDENTITY_COLUMNS, identity)),
            "quality_audited": True,
            "evaluation_eligible": eligible,
            "evaluation_exclusion_reason": ";".join(reasons),
            "impact_status": impact,
        })
    return pd.DataFrame(rows)


def apply_evaluation_eligibility(
    outcomes: pd.DataFrame,
    ledger: pd.DataFrame | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach effective quality without removing any historical outcome row."""

    result = outcomes.copy()
    result["quality_audited"] = False
    result["evaluation_eligible"] = True
    result["evaluation_exclusion_reason"] = ""
    result["quality_impact_status"] = "un_audited"
    validated = (
        empty_quality_ledger()
        if ledger is None or ledger.empty
        else validate_quality_ledger(ledger)
    )
    effective = _effective_batch_quality(validated)
    if not effective.empty:
        missing = sorted(set(BATCH_IDENTITY_COLUMNS).difference(result.columns))
        if missing:
            raise ShadowDataQualityError(
                "outcomes cannot apply quality ledger without batch identity columns: "
                f"{missing}"
            )
        for column in BATCH_IDENTITY_COLUMNS:
            result[column] = _text(result[column])
            effective[column] = _text(effective[column])
        result = result.drop(columns=[
            "quality_audited",
            "evaluation_eligible",
            "evaluation_exclusion_reason",
            "quality_impact_status",
        ]).merge(
            effective.rename(columns={"impact_status": "quality_impact_status"}),
            on=list(BATCH_IDENTITY_COLUMNS),
            how="left",
            validate="many_to_one",
        )
        result["quality_audited"] = result["quality_audited"].fillna(False).astype(bool)
        result["evaluation_eligible"] = result["evaluation_eligible"].fillna(True).astype(bool)
        result["evaluation_exclusion_reason"] = result[
            "evaluation_exclusion_reason"
        ].fillna("")
        result["quality_impact_status"] = result["quality_impact_status"].fillna(
            "un_audited"
        )
    excluded = result.loc[~result["evaluation_eligible"]]
    excluded_batches = (
        excluded.loc[:, list(BATCH_IDENTITY_COLUMNS)].drop_duplicates()
        if all(column in excluded.columns for column in BATCH_IDENTITY_COLUMNS)
        else pd.DataFrame()
    )
    reason_counts = {
        str(reason): int(count)
        for reason, count in excluded["evaluation_exclusion_reason"]
        .value_counts(dropna=False)
        .sort_index()
        .items()
    }
    audited_effective = _effective_batch_quality(validated)
    return result, {
        "total_rows": int(len(result)),
        "evaluation_eligible_rows": int(result["evaluation_eligible"].sum()),
        "evaluation_excluded_rows": int((~result["evaluation_eligible"]).sum()),
        "excluded_batch_count": int(len(excluded_batches)),
        "exclusion_reason_counts": reason_counts,
        "audited_batch_count": int(len(audited_effective)),
        "audited_evaluation_eligible_batch_count": int(
            audited_effective.get(
                "evaluation_eligible", pd.Series(dtype=bool)
            ).sum()
        ),
        "audited_evaluation_excluded_batch_count": int(
            (~audited_effective.get(
                "evaluation_eligible", pd.Series(dtype=bool)
            )).sum()
        ) if not audited_effective.empty else 0,
        "un_audited_default_eligible_rows": int((~result["quality_audited"]).sum()),
        "evaluation_eligibility_policy": (
            "default_eligible_unless_quality_ledger_explicitly_false"
        ),
    }


def quality_dashboard_state(ledger: pd.DataFrame | None) -> dict[str, Any]:
    validated = (
        empty_quality_ledger()
        if ledger is None or ledger.empty
        else validate_quality_ledger(ledger)
    )
    effective = _effective_batch_quality(validated)
    if effective.empty:
        return {
            "research_only": True,
            "audited_batch_count": 0,
            "evaluation_eligible_batch_count": 0,
            "evaluation_excluded_batch_count": 0,
            "recent_audits": [],
            "recent_exclusions": [],
        }
    display = effective.sort_values(
        ["as_of_date", "manifest_id", "shadow_batch_id"],
        ascending=[False, True, True],
        kind="stable",
    ).copy()
    display["evaluation_status"] = display["evaluation_eligible"].map({
        True: "evaluation eligible",
        False: "excluded from evaluation statistics",
    })
    records = display.to_dict(orient="records")
    return {
        "research_only": True,
        "audited_batch_count": int(len(display)),
        "evaluation_eligible_batch_count": int(display["evaluation_eligible"].sum()),
        "evaluation_excluded_batch_count": int((~display["evaluation_eligible"]).sum()),
        "recent_audits": records,
        "recent_exclusions": [
            item for item in records if not item["evaluation_eligible"]
        ],
    }
