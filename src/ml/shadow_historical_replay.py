from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.ml.shadow_manifest import (
    atomic_write_csv,
    atomic_write_json,
    feature_columns_sha256,
    file_sha256,
)
from src.ml.portfolio_cost import (
    PortfolioCostConfig,
    portfolio_rebalance_cost,
)


REPLAY_VERSION = "shadow_historical_replay_v1"
HORIZONS = (1, 3, 5, 10)
REQUIRED_MANIFEST_FIELDS = (
    "shadow_batch_id",
    "run_type",
    "model_name",
    "model_version",
    "model_config_hash",
    "dataset_hash",
    "feature_hash",
    "prediction_timing",
    "training_start",
    "training_end",
    "prediction_start",
    "prediction_end",
    "target",
    "universe_mode",
    "top_k",
    "cost_config_hash",
    "created_at",
    "source_oof_path",
    "source_oof_hash",
)


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        + "\n"
        for record in records
    ).encode("utf-8")
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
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


def manifest_comparability(manifest: dict[str, Any]) -> dict[str, Any]:
    missing = [
        field
        for field in REQUIRED_MANIFEST_FIELDS
        if manifest.get(field) in (None, "")
    ]
    run_type = manifest.get("run_type") or "legacy_unknown"
    contract_complete = not missing
    hyperparameter_comparable = bool(
        run_type in {"historical_replay", "live_shadow"}
        and contract_complete
    )
    instance_comparable = bool(
        hyperparameter_comparable
        and manifest.get("model_instance_strict_comparable") is True
    )
    return {
        "run_type": run_type,
        "contract_complete": contract_complete,
        "model_hyperparameter_comparable": hyperparameter_comparable,
        "model_instance_strict_comparable": instance_comparable,
        "strict_comparable": instance_comparable,
        "missing_contract_fields": missing,
        "legacy_configuration_inferred": False,
    }


@dataclass(frozen=True)
class ReplayCostConfig:
    round_trip_cost_rate: float = 0.004
    transaction_cost_bps: float = 10.0
    slippage_bps: float = 10.0
    definition: str = "2 * (transaction_cost_bps + slippage_bps) / 10000"

    def as_dict(self) -> dict[str, Any]:
        return {
            "round_trip_cost_rate": self.round_trip_cost_rate,
            "transaction_cost_bps": self.transaction_cost_bps,
            "slippage_bps": self.slippage_bps,
            "definition": self.definition,
        }

    def portfolio_config(self) -> PortfolioCostConfig:
        one_side = self.transaction_cost_bps / 10000.0
        slippage = 2.0 * self.slippage_bps / 10000.0
        return PortfolioCostConfig(
            buy_commission_rate=one_side,
            sell_commission_rate=one_side,
            slippage_rate=slippage,
        )


class ShadowHistoricalReplayRunner:
    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        cost_config: ReplayCostConfig | None = None,
    ) -> None:
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.cost_config = cost_config or ReplayCostConfig()

    def run(
        self,
        *,
        oof_path: str | Path,
        metadata_path: str | Path,
        model_name: str,
        model_version: str,
        output_dir: str | Path,
        start_date: str | None = None,
        end_date: str | None = None,
        top_k: int = 20,
        mode: str = "smoke",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        if mode not in {"smoke", "full"}:
            raise ValueError("mode must be smoke or full")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        output = self._validate_output_dir(Path(output_dir))
        oof_file = Path(oof_path)
        metadata_file = Path(metadata_path)
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        oof = pd.read_csv(oof_file, low_memory=False)
        self._validate_oof(oof)
        oof = self._scope(oof, start_date, end_date, mode)
        if oof.empty:
            raise ValueError("historical replay scope contains no OOF rows")

        prediction_dates = sorted(oof["prediction_date"].astype(str).unique())
        model_config = {
            "model_type": metadata.get("model_type"),
            "model_parameters": (
                metadata.get("model_parameters")
                or metadata.get("logistic_parameters")
            ),
            "feature_columns": metadata.get("feature_columns") or [],
            "target": metadata.get("target")
            or metadata.get("oof_config", {}).get("target"),
            "prediction_timing": metadata.get("prediction_timing")
            or str(oof["prediction_timing"].iloc[0]),
        }
        feature_hash = (
            metadata.get("feature_columns_hash")
            or feature_columns_sha256(model_config["feature_columns"])
        )
        model_config_hash = _canonical_hash({
            **model_config,
            "feature_hash": feature_hash,
        })
        cost_payload = self.cost_config.as_dict()
        cost_hash = _canonical_hash(cost_payload)
        contract = {
            "model_config_hash": model_config_hash,
            "dataset_hash": metadata.get("dataset_hash"),
            "prediction_start": prediction_dates[0],
            "prediction_end": prediction_dates[-1],
            "top_k": int(top_k),
            "cost_config_hash": cost_hash,
        }
        batch_id = f"replay-{_canonical_hash(contract)[:24]}"
        manifest = {
            "replay_version": REPLAY_VERSION,
            "shadow_batch_id": batch_id,
            "run_type": "historical_replay",
            "model_name": model_name,
            "model_version": model_version,
            "model_config_hash": model_config_hash,
            "dataset_hash": metadata.get("dataset_hash"),
            "feature_hash": feature_hash,
            "prediction_timing": model_config["prediction_timing"],
            "training_start": self._date_bound(oof, "train_start_date", "min"),
            "training_end": self._date_bound(oof, "train_end_date", "max"),
            "prediction_start": prediction_dates[0],
            "prediction_end": prediction_dates[-1],
            "target": model_config["target"],
            "universe_mode": metadata.get("universe_mode"),
            "top_k": int(top_k),
            "cost_config_hash": cost_hash,
            "cost_config": cost_payload,
            "created_at": self.clock().astimezone(timezone.utc).isoformat(),
            "source_oof_path": str(oof_file),
            "source_oof_hash": file_sha256(oof_file),
            "source_metadata_path": str(metadata_file),
            "source_metadata_hash": file_sha256(metadata_file),
            "research_only": True,
            "live_shadow_written": False,
        }
        window_manifests = self._window_manifests(oof, batch_id)
        strict_instance = bool(
            len(window_manifests) == 1
            and window_manifests[0].get("fitted_model_hash")
            and window_manifests[0].get("coefficient_hash")
        )
        manifest.update({
            "contract_complete": True,
            "model_hyperparameter_comparable": True,
            "model_instance_strict_comparable": strict_instance,
            "strict_comparable": strict_instance,
            "training_window_count": len(window_manifests),
        })
        self._validate_manifest(manifest)
        manifest_path = output / "historical_replay_manifest.json"
        self._guard_idempotency(manifest_path, manifest, overwrite)

        predictions = oof.copy()
        predictions.insert(0, "shadow_batch_id", batch_id)
        duplicate_count = int(
            predictions.duplicated(
                ["shadow_batch_id", "symbol", "prediction_date"],
                keep=False,
            ).sum()
        )
        if duplicate_count:
            raise ValueError(
                f"historical replay duplicate key count is {duplicate_count}"
            )
        predictions["run_type"] = "historical_replay"
        outcomes = self._build_outcomes(predictions)
        portfolio = self._build_portfolio(predictions, top_k)
        summary = self._build_summary(
            manifest,
            predictions,
            outcomes,
            portfolio,
            duplicate_count,
        )
        paths = {
            "manifest": manifest_path,
            "predictions": output / "historical_replay_predictions.csv",
            "portfolio": output / "historical_replay_portfolio_by_date.csv",
            "outcomes": output / "historical_replay_outcomes.csv",
            "summary": output / "historical_replay_summary.json",
            "history": output / "historical_replay_history.jsonl",
            "window_manifests": (
                output / "historical_replay_window_manifests.jsonl"
            ),
        }
        atomic_write_json(paths["manifest"], manifest)
        atomic_write_csv(paths["predictions"], predictions)
        atomic_write_csv(paths["portfolio"], portfolio)
        atomic_write_csv(paths["outcomes"], outcomes)
        atomic_write_json(paths["summary"], summary)
        _atomic_write_jsonl(paths["window_manifests"], window_manifests)
        self._update_history(paths["history"], summary)
        return {
            **summary,
            "outputs": {name: str(path) for name, path in paths.items()},
        }

    @staticmethod
    def _validate_output_dir(path: Path) -> Path:
        normalized = path.resolve()
        parts = {part.lower() for part in normalized.parts}
        if "live" in parts or normalized.name.lower() == "shadow_mode":
            raise ValueError("historical replay output must be isolated from live Shadow")
        normalized.mkdir(parents=True, exist_ok=True)
        return normalized

    @staticmethod
    def _validate_oof(frame: pd.DataFrame) -> None:
        required = {
            "prediction_date",
            "symbol",
            "prediction_timing",
            "model_score",
            "rank",
            *(f"future_return_{horizon}d" for horizon in HORIZONS),
        }
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"OOF missing replay columns: {missing}")

    @staticmethod
    def _scope(
        frame: pd.DataFrame,
        start_date: str | None,
        end_date: str | None,
        mode: str,
    ) -> pd.DataFrame:
        result = frame.copy()
        dates = result["prediction_date"].astype(str)
        if start_date:
            result = result.loc[dates.ge(start_date)].copy()
            dates = result["prediction_date"].astype(str)
        if end_date:
            result = result.loc[dates.le(end_date)].copy()
        if mode == "smoke":
            selected = sorted(result["prediction_date"].astype(str).unique())[:3]
            result = result.loc[result["prediction_date"].astype(str).isin(selected)]
        return result.sort_values(
            ["prediction_date", "rank", "symbol"], kind="stable"
        ).reset_index(drop=True)

    @staticmethod
    def _date_bound(frame: pd.DataFrame, column: str, method: str) -> str | None:
        if column not in frame:
            return None
        values = frame[column].dropna().astype(str)
        if values.empty:
            return None
        return str(getattr(values, method)())

    @staticmethod
    def _validate_manifest(manifest: dict[str, Any]) -> None:
        missing = [
            field
            for field in REQUIRED_MANIFEST_FIELDS
            if manifest.get(field) in (None, "")
        ]
        if missing:
            raise ValueError(f"replay manifest missing fields: {missing}")

    @staticmethod
    def _guard_idempotency(
        manifest_path: Path,
        manifest: dict[str, Any],
        overwrite: bool,
    ) -> None:
        if not manifest_path.exists():
            return
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        same_contract = existing.get("shadow_batch_id") == manifest["shadow_batch_id"]
        if not overwrite:
            raise FileExistsError(
                "historical replay contract already exists; use --overwrite "
                "only to replace that same replay"
            )
        if not same_contract:
            raise ValueError(
                "--overwrite cannot replace a different historical replay contract"
            )

    @staticmethod
    def _build_outcomes(predictions: pd.DataFrame) -> pd.DataFrame:
        base = [
            "shadow_batch_id",
            "run_type",
            "prediction_date",
            "prediction_timing",
            "symbol",
            "model_score",
            "rank",
        ]
        parts: list[pd.DataFrame] = []
        for horizon in HORIZONS:
            part = predictions.loc[:, base].copy()
            part["horizon"] = horizon
            part["future_return"] = pd.to_numeric(
                predictions[f"future_return_{horizon}d"], errors="coerce"
            )
            part["outcome_available"] = part["future_return"].notna()
            available_dates = part.loc[
                part["outcome_available"], "prediction_date"
            ].astype(str)
            latest_available = (
                available_dates.max() if not available_dates.empty else None
            )
            part["outcome_status"] = np.where(
                part["outcome_available"],
                "completed",
                np.where(
                    latest_available is not None
                    and part["prediction_date"].astype(str).gt(latest_available),
                    "pending",
                    "missing_market_data",
                ),
            )
            parts.append(part)
        return pd.concat(parts, ignore_index=True)

    def _build_portfolio(
        self,
        predictions: pd.DataFrame,
        top_k: int,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        previous: dict[int, set[str]] = {}
        cost_config = self.cost_config.portfolio_config()
        for prediction_date, group in predictions.groupby(
            "prediction_date", sort=True
        ):
            current = set(
                group.loc[pd.to_numeric(group["rank"], errors="coerce").le(top_k), "symbol"]
                .astype(str)
            )
            for horizon in HORIZONS:
                returns = pd.to_numeric(
                    group[f"future_return_{horizon}d"], errors="coerce"
                )
                ranks = pd.to_numeric(group["rank"], errors="coerce")
                top = returns.loc[ranks.le(top_k)]
                outside = returns.loc[ranks.gt(50)]
                completed = bool(len(top) == top_k and top.notna().all())
                gross = self._mean(top) if completed else None
                outside_return = self._mean(outside)
                costs = (
                    portfolio_rebalance_cost(
                        previous.get(horizon),
                        current,
                        top_k,
                        cost_config,
                    )
                    if completed
                    else {
                        "buy_turnover": None,
                        "sell_turnover": None,
                        "total_turnover": None,
                        "buy_cost": None,
                        "sell_cost": None,
                        "slippage_cost": None,
                        "total_transaction_cost": None,
                    }
                )
                if completed:
                    previous[horizon] = current
                net = (
                    None if gross is None
                    else gross - float(costs["total_transaction_cost"])
                )
                rows.append({
                    "shadow_batch_id": predictions["shadow_batch_id"].iloc[0],
                    "run_type": "historical_replay",
                    "prediction_date": str(prediction_date),
                    "horizon": horizon,
                    "top_k": top_k,
                    "gross_return": gross,
                    "top_k_return": gross,
                    "outside_top50_return": outside_return,
                    "top_k_excess_vs_outside": self._difference(
                        gross, outside_return
                    ),
                    "turnover": costs["total_turnover"],
                    "transaction_cost": costs["total_transaction_cost"],
                    "net_return": net,
                    "completed_symbol_count": int(top.notna().sum()),
                    "outcome_status": (
                        "completed"
                        if completed
                        else "pending"
                        if top.isna().any()
                        and str(prediction_date)
                        > str(
                            predictions.loc[
                                pd.to_numeric(
                                    predictions[
                                        f"future_return_{horizon}d"
                                    ],
                                    errors="coerce",
                                ).notna(),
                                "prediction_date",
                            ].max()
                        )
                        else "missing_market_data"
                    ),
                    **costs,
                })
        result = pd.DataFrame(rows)
        result["non_overlapping_equity"] = np.nan
        result["non_overlapping_drawdown"] = np.nan
        for horizon in HORIZONS:
            eligible = result.loc[
                result["horizon"].eq(horizon)
                & result["outcome_status"].eq("completed")
            ].sort_values("prediction_date", kind="stable")
            selected = eligible.iloc[::horizon]
            equity = 1.0
            peak = 1.0
            for index, record in selected.iterrows():
                equity *= 1.0 + float(record["net_return"])
                peak = max(peak, equity)
                result.loc[index, "non_overlapping_equity"] = equity
                result.loc[index, "non_overlapping_drawdown"] = (
                    equity / peak - 1.0
                )
        result["overlapping_forward_return_drawdown_invalid"] = True
        return result

    @staticmethod
    def _build_summary(
        manifest: dict[str, Any],
        predictions: pd.DataFrame,
        outcomes: pd.DataFrame,
        portfolio: pd.DataFrame,
        duplicate_count: int,
    ) -> dict[str, Any]:
        five = portfolio.loc[portfolio["horizon"].eq(5)]
        completed_by_horizon = {
            str(horizon): int(
                portfolio.loc[
                    portfolio["horizon"].eq(horizon)
                    & portfolio["outcome_status"].eq("completed"),
                    "prediction_date",
                ].nunique()
            )
            for horizon in HORIZONS
        }
        pending_by_horizon = {
            str(horizon): int(
                portfolio.loc[
                    portfolio["horizon"].eq(horizon)
                    & portfolio["outcome_status"].eq("pending"),
                    "prediction_date",
                ].nunique()
            )
            for horizon in HORIZONS
        }
        return {
            "replay_version": REPLAY_VERSION,
            "shadow_batch_id": manifest["shadow_batch_id"],
            "run_type": "historical_replay",
            "contract_complete": manifest["contract_complete"],
            "model_hyperparameter_comparable": manifest[
                "model_hyperparameter_comparable"
            ],
            "model_instance_strict_comparable": manifest[
                "model_instance_strict_comparable"
            ],
            "strict_comparable": manifest[
                "model_instance_strict_comparable"
            ],
            "prediction_date_count": int(
                predictions["prediction_date"].nunique()
            ),
            "prediction_row_count": int(len(predictions)),
            "outcome_row_count": int(len(outcomes)),
            "duplicate_key_count": duplicate_count,
            "top_k": manifest["top_k"],
            "avg_top_k_5d_return": ShadowHistoricalReplayRunner._mean(
                five["top_k_return"]
            ),
            "avg_top_k_5d_excess_vs_outside": (
                ShadowHistoricalReplayRunner._mean(
                    five["top_k_excess_vs_outside"]
                )
            ),
            "avg_net_5d_return": ShadowHistoricalReplayRunner._mean(
                five["net_return"]
            ),
            "completed_date_count_by_horizon": completed_by_horizon,
            "pending_date_count_by_horizon": pending_by_horizon,
            "outcome_available_rate_by_horizon": {
                str(horizon): (
                    completed_by_horizon[str(horizon)]
                    / max(
                        1,
                        int(
                            portfolio.loc[
                                portfolio["horizon"].eq(horizon),
                                "prediction_date",
                            ].nunique()
                        ),
                    )
                )
                for horizon in HORIZONS
            },
            "overlapping_forward_return_drawdown_invalid": True,
            "live_shadow_written": False,
            "research_only": True,
            "created_at": manifest["created_at"],
        }

    @staticmethod
    def _window_manifests(
        oof: pd.DataFrame,
        batch_id: str,
    ) -> list[dict[str, Any]]:
        work = oof.copy()
        if "walk_forward_window_id" in work:
            work["_window_id"] = work["walk_forward_window_id"].astype(str)
        else:
            work["_window_id"] = (
                work.get("train_start_date", pd.Series("", index=work.index))
                .astype(str)
                + "|"
                + work.get("train_end_date", pd.Series("", index=work.index))
                .astype(str)
            )
        records: list[dict[str, Any]] = []
        for window_id, group in work.groupby("_window_id", sort=True):
            fitted_hashes = (
                sorted(group["fitted_model_hash"].dropna().astype(str).unique())
                if "fitted_model_hash" in group else []
            )
            coefficient_hashes = (
                sorted(group["coefficient_hash"].dropna().astype(str).unique())
                if "coefficient_hash" in group else []
            )
            record = {
                "shadow_batch_id": batch_id,
                "training_window_id": str(window_id),
                "training_start": ShadowHistoricalReplayRunner._date_bound(
                    group, "train_start_date", "min"
                ),
                "training_end": ShadowHistoricalReplayRunner._date_bound(
                    group, "train_end_date", "max"
                ),
                "prediction_start": str(group["prediction_date"].astype(str).min()),
                "prediction_end": str(group["prediction_date"].astype(str).max()),
                "prediction_row_count": int(len(group)),
                "fitted_model_hash": (
                    fitted_hashes[0] if len(fitted_hashes) == 1 else None
                ),
                "coefficient_hash": (
                    coefficient_hashes[0]
                    if len(coefficient_hashes) == 1 else None
                ),
            }
            record["window_manifest_id"] = _canonical_hash(record)
            record["model_instance_strict_comparable"] = bool(
                record["fitted_model_hash"] and record["coefficient_hash"]
            )
            records.append(record)
        return records

    @staticmethod
    def _update_history(path: Path, summary: dict[str, Any]) -> None:
        records: list[dict[str, Any]] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
        records = [
            record
            for record in records
            if record.get("shadow_batch_id") != summary["shadow_batch_id"]
        ]
        records.append(summary)
        records.sort(key=lambda item: str(item.get("shadow_batch_id")))
        _atomic_write_jsonl(path, records)

    @staticmethod
    def _mean(values: pd.Series) -> float | None:
        value = pd.to_numeric(values, errors="coerce").mean()
        return None if pd.isna(value) else float(value)

    @staticmethod
    def _difference(left: float | None, right: float | None) -> float | None:
        if left is None or right is None:
            return None
        value = float(left) - float(right)
        return None if not np.isfinite(value) else value
