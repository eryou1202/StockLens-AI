from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd

from src.data.market_data_provider import MarketDataProvider
from src.ml.shadow_manifest import atomic_write_csv, atomic_write_json
from src.portfolio.position_schema import Position
from src.recommendation.recommendation_schema import Recommendation
from src.storage.sqlite_store import SQLiteSignalStore


HORIZONS = (1, 3, 5, 10)
SELL_ACTIONS = frozenset({"stop_loss", "take_profit", "reduce", "sell_alert"})
HORIZON_STATES = frozenset({
    "pending",
    "completed",
    "missing_anchor",
    "insufficient_future_bars",
    "provider_error",
})


@dataclass(frozen=True)
class SellSignalOutcomeConfig:
    horizons: tuple[int, ...] = HORIZONS
    effective_threshold_5d: float = -0.03
    harmful_threshold_5d: float = 0.03
    adjust_type: str = "qfq"
    rule_version: str = "sell_signal_engine_v1"

    def validate(self) -> None:
        if not self.horizons:
            raise ValueError("at least one horizon is required")
        if any(horizon not in HORIZONS for horizon in self.horizons):
            raise ValueError(f"horizons must be a subset of {HORIZONS}")
        if self.effective_threshold_5d >= self.harmful_threshold_5d:
            raise ValueError("effective threshold must be below harmful threshold")


class SellSignalOutcomeTracker:
    """Research-only counterfactual tracker for existing sell recommendations."""

    OUTPUT_NAMES = {
        "outcomes": "sell_signal_outcomes.csv",
        "summary": "sell_signal_outcome_summary.json",
        "by_reason": "sell_signal_outcome_by_reason.csv",
        "by_risk": "sell_signal_outcome_by_risk.csv",
        "by_date": "sell_signal_outcome_by_date.csv",
    }

    def __init__(
        self,
        database_path: str | Path,
        market_data_provider: MarketDataProvider | None = None,
        config: SellSignalOutcomeConfig | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.database_path = Path(database_path)
        self.store = SQLiteSignalStore(str(self.database_path))
        self.market_data_provider = market_data_provider
        self.config = config or SellSignalOutcomeConfig()
        self.config.validate()
        self.clock = clock or datetime.now

    @classmethod
    def stable_signal_id(
        cls,
        recommendation: Recommendation,
        position: Position | None = None,
        rule_version: str = "sell_signal_engine_v1",
    ) -> str:
        metadata = recommendation.metadata
        for field in ("sell_signal_id", "signal_id"):
            value = cls._text(metadata.get(field))
            if value:
                return value

        symbol = str(recommendation.symbol).strip().upper()
        for field in ("snapshot_id", "run_id", "signal_snapshot_id"):
            value = cls._text(metadata.get(field))
            if value:
                return cls._identity_hash({
                    "source_id_type": field,
                    "source_id": value,
                    "symbol": symbol,
                })

        position_id = (
            position.id if position is not None and position.id is not None
            else metadata.get("position_id")
        )
        codes = cls.canonical_reason_codes(metadata.get("triggered_rules"))
        payload = {
            "position_id": None if position_id is None else str(position_id),
            "symbol": symbol,
            "signal_date": recommendation.as_of_time.date().isoformat(),
            "sell_action": recommendation.action.value,
            "canonical_reason_codes": codes,
            "rule_version": cls._text(metadata.get("rule_version")) or rule_version,
        }
        return cls._identity_hash(payload)

    @staticmethod
    def canonical_reason_codes(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            values = [value]
        else:
            try:
                values = list(value)
            except TypeError:
                values = [value]
        return sorted({
            str(item).strip()
            for item in values
            if str(item).strip()
        })

    def collect_signals(
        self,
        recommendations: Iterable[Recommendation],
        positions: Iterable[Position] = (),
        dry_run: bool = False,
    ) -> dict[str, int]:
        position_by_id = {
            str(position.id): position
            for position in positions
            if position.id is not None
        }
        position_by_symbol = {
            str(position.symbol).strip().upper(): position
            for position in positions
        }
        snapshots: list[dict[str, Any]] = []
        for recommendation in recommendations:
            if recommendation.action.value not in SELL_ACTIONS:
                continue
            metadata = recommendation.metadata
            position = position_by_id.get(str(metadata.get("position_id")))
            if position is None:
                position = position_by_symbol.get(
                    str(recommendation.symbol).strip().upper()
                )
            snapshots.append(self._snapshot(recommendation, position))

        summary = self.empty_update_summary()
        existing_before = self.store.list_sell_signal_outcomes()
        summary["signals_existing_before_collection_count"] = len(existing_before)
        summary["signals_found"] = len(snapshots)
        summary["processed_count"] = len(snapshots)
        summary["signals_scanned_count"] = len(snapshots)
        for snapshot in snapshots:
            existing = self.store.get_sell_signal_outcome(snapshot["signal_id"])
            if existing is not None:
                if not self._snapshot_matches(existing, snapshot):
                    raise ValueError(
                        f"sell signal snapshot conflict: {snapshot['signal_id']}"
                    )
                summary["unchanged_count"] += 1
                summary["signals_existing_count"] += 1
                summary["outcome_rows_unchanged_count"] += 1
                continue
            summary["new_signals_inserted"] += 1
            summary["signals_new_count"] += 1
            if dry_run:
                summary["unchanged_count"] += 1
                summary["outcome_rows_unchanged_count"] += 1
                summary["would_change_database_rows_count"] += 1
                summary["_would_change_signal_ids"].append(snapshot["signal_id"])
                continue
            inserted = self.store.insert_sell_signal_outcome(
                snapshot, self._now_text()
            )
            if inserted:
                summary["rows_changed"] += 1
                summary["signal_snapshots_inserted_count"] += 1
                summary["outcome_rows_inserted_count"] += 1
                summary["database_rows_changed_count"] += 1
                summary["_changed_signal_ids"].append(snapshot["signal_id"])
            else:
                summary["unchanged_count"] += 1
                summary["outcome_rows_unchanged_count"] += 1
        summary["logical_signals_changed_count"] = len(
            set(summary["_changed_signal_ids"])
        )
        current = self.store.list_sell_signal_outcomes()
        summary["signals_present_after_collection_count"] = len(current)
        summary["would_change_logical_signals_count"] = len(
            set(summary["_would_change_signal_ids"])
        )
        self._add_pending_counts(summary, current)
        self._add_outcome_row_counts(summary, current)
        return summary

    def update_outcomes(
        self,
        as_of_date: date | str | None = None,
        horizons: Iterable[int] | None = None,
        refresh: bool = False,
        dry_run: bool = False,
    ) -> dict[str, int]:
        if self.market_data_provider is None:
            raise ValueError("market_data_provider is required for outcome updates")
        evaluation_date = self._date(as_of_date or self.clock().date())
        requested = tuple(sorted(set(horizons or self.config.horizons)))
        if not requested or any(horizon not in HORIZONS for horizon in requested):
            raise ValueError(f"horizons must be a non-empty subset of {HORIZONS}")

        all_records = self.store.list_sell_signal_outcomes()
        eligible = [
            record
            for record in all_records
            if self._date(record["signal_date"]) <= evaluation_date
            and (
                refresh
                or any(not bool(record.get(f"completed_{horizon}d")) for horizon in requested)
            )
        ]
        summary = self.empty_update_summary()
        summary["signals_found"] = len(all_records)
        summary["processed_count"] = len(eligible)
        summary["signals_scanned_count"] = len(all_records)
        summary["signals_existing_count"] = len(all_records)
        summary["signals_existing_before_collection_count"] = len(all_records)
        summary["signals_present_after_collection_count"] = len(all_records)
        summary["eligible_outcome_rows_evaluated_count"] = len(eligible)
        if not eligible:
            self._add_pending_counts(summary, all_records)
            self._add_outcome_row_counts(summary, all_records)
            return summary

        grouped: dict[str, list[dict[str, Any]]] = {}
        for record in eligible:
            has_saved_anchor = (
                self._positive_number(record.get("evaluation_anchor_price")) is not None
                or self._positive_number(
                    record.get("resolved_evaluation_anchor_price")
                ) is not None
            )
            if not has_saved_anchor and not self._is_after_close_record(record):
                updates = {
                    **self._status_updates(
                        record, requested, "missing_anchor", refresh
                    ),
                    "resolved_evaluation_anchor_price": None,
                    "resolved_evaluation_anchor_date": None,
                    "anchor_resolution_source": None,
                    "anchor_resolution_status": "unsupported_intraday_anchor",
                }
                would_change = self._updates_would_change(record, updates)
                changed = self._apply_updates(record, updates, dry_run)
                summary["unsupported_intraday_anchor_count"] += 1
                summary["rows_changed"] += int(changed)
                if changed:
                    summary["outcome_rows_updated_count"] += 1
                    summary["database_rows_changed_count"] += 1
                    summary["_changed_signal_ids"].append(record["signal_id"])
                else:
                    summary["outcome_rows_unchanged_count"] += 1
                if dry_run and would_change:
                    summary["would_change_database_rows_count"] += 1
                    summary["_would_change_signal_ids"].append(
                        record["signal_id"]
                    )
                continue
            grouped.setdefault(str(record["symbol"]), []).append(record)

        if grouped:
            records_with_anchor = [
                record for records in grouped.values() for record in records
            ]
            calendar_start = min(
                self._date(record["signal_date"]) for record in records_with_anchor
            )
            latest_signal = max(
                self._date(record["signal_date"]) for record in records_with_anchor
            )
            calendar_end = max(evaluation_date, latest_signal + timedelta(days=45))
            with self.market_data_provider.session():
                try:
                    calendar = self.market_data_provider.get_trade_calendar(
                        datetime.combine(calendar_start, time.min),
                        datetime.combine(calendar_end, time.max),
                    )
                    trading_dates = sorted({
                        item.date() if isinstance(item, datetime) else self._date(item)
                        for item in calendar
                    })
                except Exception:
                    trading_dates = []
                    for records in grouped.values():
                        self._mark_provider_error(
                            records, requested, refresh, dry_run, summary
                        )
                    grouped = {}

                for symbol, records in grouped.items():
                    start = min(self._date(record["signal_date"]) for record in records)
                    try:
                        bundle = self.market_data_provider.get_bars(
                            symbol=symbol,
                            start_time=datetime.combine(start, time.min),
                            end_time=datetime.combine(evaluation_date, time.max),
                            frequency="1d",
                            adjust_type=self.config.adjust_type,
                        )
                    except Exception:
                        self._mark_provider_error(
                            records, requested, refresh, dry_run, summary
                        )
                        continue
                    bars_by_date = {
                        bar.trade_time.date(): bar
                        for bar in sorted(bundle.bars, key=lambda item: item.trade_time)
                    }
                    for record in records:
                        updates, filled, states = self._evaluate_record(
                            record,
                            bars_by_date,
                            trading_dates,
                            evaluation_date,
                            requested,
                            refresh,
                        )
                        would_change = self._updates_would_change(record, updates)
                        changed = self._apply_updates(record, updates, dry_run)
                        summary["rows_changed"] += int(changed)
                        if changed:
                            summary["outcome_rows_updated_count"] += 1
                            summary["database_rows_changed_count"] += 1
                            summary["_changed_signal_ids"].append(
                                record["signal_id"]
                            )
                        else:
                            summary["outcome_rows_unchanged_count"] += 1
                        if dry_run and would_change:
                            summary["would_change_database_rows_count"] += 1
                            summary["_would_change_signal_ids"].append(
                                record["signal_id"]
                            )
                        for horizon in filled:
                            summary[f"filled_{horizon}d_count"] += 1
                        if "anchor_resolved" in states:
                            summary["anchor_resolved_count"] += 1
                        if "missing_anchor" in states:
                            summary["missing_anchor_count"] += 1
                        if "unsupported_intraday_anchor" in states:
                            summary["unsupported_intraday_anchor_count"] += 1
                        if "insufficient_future_bars" in states:
                            summary["insufficient_future_bars_count"] += 1

        summary["unchanged_count"] = (
            summary["processed_count"] - summary["rows_changed"]
        )
        summary["logical_signals_changed_count"] = len(
            set(summary["_changed_signal_ids"])
        )
        summary["would_change_logical_signals_count"] = len(
            set(summary["_would_change_signal_ids"])
        )
        current = (
            all_records if dry_run else self.store.list_sell_signal_outcomes()
        )
        self._add_pending_counts(summary, current)
        self._add_outcome_row_counts(summary, current)
        return summary

    def export_reports(self, output_dir: str | Path) -> dict[str, Any]:
        directory = Path(output_dir)
        records = self.store.list_sell_signal_outcomes()
        frame = pd.DataFrame(records)
        if frame.empty:
            frame = pd.DataFrame(columns=["signal_id"])
        analytics = self._analytics_frame(frame)
        by_reason = self._reason_summary(analytics)
        by_risk = self._group_summary(analytics, "risk_level")
        by_date = self._group_summary(analytics, "signal_date")
        summary = self.build_summary(analytics)

        paths = {
            key: directory / name for key, name in self.OUTPUT_NAMES.items()
        }
        atomic_write_csv(paths["outcomes"], frame)
        atomic_write_json(paths["summary"], summary)
        atomic_write_csv(paths["by_reason"], by_reason)
        atomic_write_csv(paths["by_risk"], by_risk)
        atomic_write_csv(paths["by_date"], by_date)
        return {
            "files": {key: str(path) for key, path in paths.items()},
            "summary": summary,
        }

    def build_summary(self, frame: pd.DataFrame | None = None) -> dict[str, Any]:
        if frame is None:
            frame = self._analytics_frame(
                pd.DataFrame(self.store.list_sell_signal_outcomes())
            )
        total = int(len(frame))
        summary: dict[str, Any] = {
            "raw_signal_count": total,
            "unique_signal_count": (
                int(frame["signal_id"].astype(str).nunique())
                if "signal_id" in frame.columns else 0
            ),
            "evaluation_anchor_type": "signal_date_close",
            "return_definition": (
                "signal-date close to the Nth subsequent market trading-day close"
            ),
            "anchor_semantics": {
                "signal_price": (
                    "signal_price is an immutable signal-time snapshot"
                ),
                "after_close_evaluation": (
                    "official signal-date close is used for after-close "
                    "research evaluation"
                ),
            },
            "anchor_resolution_counts": self._anchor_resolution_counts(frame),
            "intraday_signal_policy": (
                "intraday signals are not evaluated using future-known "
                "closing prices"
            ),
            "count_semantic_version": "sell_outcome_counts_v2",
            "count_semantics": {
                "raw_signal_count": "stored sell_signal_outcomes rows",
                "unique_signal_count": "distinct stored signal_id values",
                "database_rows_changed_count": (
                    "actual inserted or updated database rows in one run"
                ),
                "logical_signals_changed_count": (
                    "distinct signal_id values changed in one run"
                ),
            },
            "research_counterfactual": True,
            "formal_trade_executed_default": False,
            "threshold_metadata": {
                "primary_horizon": "5D",
                "effective_threshold_5d": self.config.effective_threshold_5d,
                "harmful_threshold_5d": self.config.harmful_threshold_5d,
                "label_scope": "research_only",
            },
        }
        for horizon in HORIZONS:
            completed = self._numeric(frame, f"completed_{horizon}d").fillna(0).eq(1)
            returns = self._numeric(frame.loc[completed], f"future_return_{horizon}d")
            summary[f"completed_{horizon}d"] = int(completed.sum())
            summary[f"pending_{horizon}d"] = int(total - completed.sum())
            summary[f"avg_future_return_{horizon}d"] = self._mean(returns)
            summary[f"median_future_return_{horizon}d"] = self._median(returns)

        outcomes = (
            frame["outcome_5d"].astype("string")
            if "outcome_5d" in frame.columns
            else pd.Series(dtype="string")
        )
        classified = outcomes.isin(["effective", "neutral", "harmful"])
        denominator = int(classified.sum())
        for label in ("effective", "neutral", "harmful"):
            summary[f"{label}_rate_5d"] = (
                None if denominator == 0
                else float(outcomes.eq(label).sum() / denominator)
            )
        for output_name, column in (
            ("avg_avoided_loss_5d", "avoided_loss_5d"),
            ("avg_missed_upside_5d", "missed_upside_5d"),
            ("avg_mae_5d", "max_adverse_excursion_5d"),
            ("avg_mfe_5d", "max_favorable_excursion_5d"),
            ("avg_mae_10d", "max_adverse_excursion_10d"),
            ("avg_mfe_10d", "max_favorable_excursion_10d"),
        ):
            summary[output_name] = self._mean(self._numeric(frame, column))
        summary["aggregations"] = {
            "by_sell_action": self._records(
                self._group_summary(frame, "sell_action")
            ),
            "by_sell_reason_code": self._records(self._reason_summary(frame)),
            "by_risk_level": self._records(
                self._group_summary(frame, "risk_level")
            ),
            "by_unrealized_return_bucket": self._records(
                self._group_summary(frame, "unrealized_return_bucket")
            ),
            "by_holding_days_bucket": self._records(
                self._group_summary(frame, "holding_days_bucket")
            ),
            "by_signal_date": self._records(
                self._group_summary(frame, "signal_date")
            ),
        }
        return summary

    def _snapshot(
        self,
        recommendation: Recommendation,
        position: Position | None,
    ) -> dict[str, Any]:
        metadata = recommendation.metadata
        signal_date = recommendation.as_of_time.date()
        entry_date_value = (
            position.entry_date if position is not None else metadata.get("entry_date")
        )
        entry_date = self._optional_date(entry_date_value)
        entry_price = self._positive_number(
            position.entry_price if position is not None else metadata.get("entry_price")
        )
        position_metadata = position.metadata if position is not None else {}
        peak_price = self._positive_number(
            metadata.get("peak_price", position_metadata.get("peak_price"))
        )
        signal_price = self._positive_number(
            metadata.get("current_price", metadata.get("latest_close"))
        )
        anchor_price = self._positive_number(metadata.get("evaluation_anchor_price"))
        if anchor_price is None and self._is_reliable_close_anchor(
            recommendation, signal_price
        ):
            anchor_price = signal_price
        holding_days = self._integer(metadata.get("holding_days"))
        if holding_days is None and entry_date is not None:
            holding_days = max(0, (signal_date - entry_date).days)
        drawdown = self._number(metadata.get("drawdown_from_peak"))
        if drawdown is None and peak_price is not None and signal_price is not None:
            drawdown = signal_price / peak_price - 1.0
        codes = self.canonical_reason_codes(metadata.get("triggered_rules"))
        rule_version = (
            self._text(metadata.get("rule_version")) or self.config.rule_version
        )
        signal_id = self.stable_signal_id(
            recommendation, position, rule_version=rule_version
        )
        return {
            "signal_id": signal_id,
            "position_id": (
                str(position.id) if position is not None and position.id is not None
                else self._text(metadata.get("position_id"))
            ),
            "symbol": str(recommendation.symbol).strip().upper(),
            "signal_date": signal_date.isoformat(),
            "signal_generated_at": recommendation.as_of_time.isoformat(),
            "sell_action": recommendation.action.value,
            "sell_reason": " | ".join(str(value) for value in recommendation.reason),
            "sell_reason_codes_json": json.dumps(
                codes, ensure_ascii=False, separators=(",", ":")
            ),
            "rule_version": rule_version,
            "signal_source": (
                self._text(metadata.get("signal_source"))
                or recommendation.source_type
                or "SellSignalEngine"
            ),
            "signal_price": signal_price,
            "evaluation_anchor_price": anchor_price,
            "evaluation_anchor_type": "signal_date_close",
            "entry_date": entry_date.isoformat() if entry_date is not None else None,
            "entry_price": entry_price,
            "peak_price": peak_price,
            "holding_days": holding_days,
            "unrealized_return": self._number(metadata.get("unrealized_return")),
            "drawdown_from_peak": drawdown,
            "risk_score": self._number(metadata.get("risk_score")),
            "quant_score": self._number(metadata.get("quant_score")),
            "risk_level": (
                self._text(metadata.get("risk_level"))
                or recommendation.final_level
                or recommendation.action_level.value
            ),
            "research_only": 1,
            "formal_trade_executed": int(
                bool(metadata.get("formal_trade_executed", False))
            ),
        }

    @staticmethod
    def _is_reliable_close_anchor(
        recommendation: Recommendation,
        signal_price: float | None,
    ) -> bool:
        signal_clock = recommendation.as_of_time.time().replace(tzinfo=None)
        if signal_price is None or signal_clock < time(15, 0):
            return False
        metadata = recommendation.metadata
        if bool(metadata.get("is_realtime")):
            return False
        price_time = metadata.get("price_time")
        if price_time is None:
            return False
        try:
            observed = datetime.fromisoformat(str(price_time).replace("Z", "+00:00"))
        except ValueError:
            return False
        return observed.date() == recommendation.as_of_time.date()

    def _evaluate_record(
        self,
        record: dict[str, Any],
        bars_by_date: dict[date, Any],
        trading_dates: list[date],
        as_of_date: date,
        horizons: tuple[int, ...],
        refresh: bool,
    ) -> tuple[dict[str, Any], set[int], set[str]]:
        signal_date = self._date(record["signal_date"])
        snapshot_anchor = self._positive_number(
            record.get("evaluation_anchor_price")
        )
        resolved_anchor = self._positive_number(
            record.get("resolved_evaluation_anchor_price")
        )
        updates: dict[str, Any] = {}
        states: set[str] = set()
        if snapshot_anchor is not None:
            anchor = snapshot_anchor
            updates.update({
                "anchor_resolution_source": "snapshot_evaluation_anchor",
                "anchor_resolution_status": "resolved",
            })
        elif resolved_anchor is not None:
            anchor = resolved_anchor
        elif not self._is_after_close_record(record):
            updates.update({
                "resolved_evaluation_anchor_price": None,
                "resolved_evaluation_anchor_date": None,
                "anchor_resolution_source": None,
                "anchor_resolution_status": "unsupported_intraday_anchor",
            })
            updates.update(
                self._status_updates(
                    record, horizons, "missing_anchor", refresh
                )
            )
            return updates, set(), {"unsupported_intraday_anchor"}
        else:
            signal_bar = bars_by_date.get(signal_date)
            anchor = self._positive_number(
                signal_bar.close if signal_bar is not None else None
            )
            if anchor is None:
                updates.update({
                    "resolved_evaluation_anchor_price": None,
                    "resolved_evaluation_anchor_date": None,
                    "anchor_resolution_source": "market_daily_close",
                    "anchor_resolution_status": "missing_signal_date_bar",
                })
                updates.update(
                    self._status_updates(
                        record, horizons, "missing_anchor", refresh
                    )
                )
                return updates, set(), {"missing_anchor"}
            updates.update({
                "resolved_evaluation_anchor_price": anchor,
                "resolved_evaluation_anchor_date": signal_date.isoformat(),
                "anchor_resolution_source": "market_daily_close",
                "anchor_resolution_status": "resolved",
            })
            states.add("anchor_resolved")

        future_dates = [value for value in trading_dates if value > signal_date]
        filled: set[int] = set()
        for horizon in horizons:
            was_completed = bool(record.get(f"completed_{horizon}d"))
            if was_completed and not refresh:
                continue
            if len(future_dates) < horizon:
                if was_completed:
                    continue
                updates.update(
                    self._horizon_values(horizon, None, None, None, "pending")
                )
                states.add("pending")
                continue
            maturity = future_dates[horizon - 1]
            if maturity > as_of_date:
                if was_completed:
                    continue
                updates.update(
                    self._horizon_values(
                        horizon, maturity, None, None, "pending"
                    )
                )
                states.add("pending")
                continue
            future_bar = bars_by_date.get(maturity)
            close = self._positive_number(
                future_bar.close if future_bar is not None else None
            )
            if close is None:
                if was_completed:
                    continue
                updates.update(
                    self._horizon_values(
                        horizon,
                        maturity,
                        None,
                        None,
                        "insufficient_future_bars",
                    )
                )
                states.add("insufficient_future_bars")
                continue
            future_return = close / anchor - 1.0
            updates.update(
                self._horizon_values(
                    horizon, maturity, close, future_return, "completed"
                )
            )
            if not bool(record.get(f"completed_{horizon}d")):
                filled.add(horizon)
            if horizon in (5, 10):
                mfe, mae = self._excursions(
                    bars_by_date,
                    [value for value in future_dates[:horizon] if value <= maturity],
                    anchor,
                )
                updates[f"max_favorable_excursion_{horizon}d"] = mfe
                updates[f"max_adverse_excursion_{horizon}d"] = mae
            if horizon == 5:
                updates.update(self._five_day_label(future_return))
        return updates, filled, states

    @classmethod
    def _is_after_close_record(cls, record: dict[str, Any]) -> bool:
        value = record.get("signal_generated_at")
        if value in (None, ""):
            return False
        try:
            generated_at = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )
        except (TypeError, ValueError):
            return False
        return generated_at.time().replace(tzinfo=None) >= time(15, 0)

    def _mark_provider_error(
        self,
        records: list[dict[str, Any]],
        horizons: tuple[int, ...],
        refresh: bool,
        dry_run: bool,
        summary: dict[str, int],
    ) -> None:
        for record in records:
            updates = self._status_updates(
                record, horizons, "provider_error", refresh
            )
            would_change = self._updates_would_change(record, updates)
            changed = self._apply_updates(record, updates, dry_run)
            summary["provider_error_count"] += 1
            summary["rows_changed"] += int(changed)
            if changed:
                summary["outcome_rows_updated_count"] += 1
                summary["database_rows_changed_count"] += 1
                summary["_changed_signal_ids"].append(record["signal_id"])
            else:
                summary["outcome_rows_unchanged_count"] += 1
            if dry_run and would_change:
                summary["would_change_database_rows_count"] += 1
                summary["_would_change_signal_ids"].append(record["signal_id"])

    def _status_updates(
        self,
        record: dict[str, Any],
        horizons: Iterable[int],
        status: str,
        refresh: bool,
    ) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        for horizon in horizons:
            if bool(record.get(f"completed_{horizon}d")):
                continue
            updates.update(
                self._horizon_values(horizon, None, None, None, status)
            )
        return updates

    @staticmethod
    def _horizon_values(
        horizon: int,
        maturity: date | None,
        close: float | None,
        future_return: float | None,
        status: str,
    ) -> dict[str, Any]:
        if status not in HORIZON_STATES:
            raise ValueError(f"invalid horizon status: {status}")
        completed = status == "completed"
        return {
            f"maturity_date_{horizon}d": (
                maturity.isoformat() if maturity is not None else None
            ),
            f"future_close_{horizon}d": close,
            f"future_return_{horizon}d": future_return,
            f"status_{horizon}d": status,
            f"pending_{horizon}d": int(not completed),
            f"completed_{horizon}d": int(completed),
        }

    def _five_day_label(self, future_return: float) -> dict[str, Any]:
        if future_return <= self.config.effective_threshold_5d:
            label = "effective"
        elif future_return >= self.config.harmful_threshold_5d:
            label = "harmful"
        else:
            label = "neutral"
        return {
            "outcome_5d": label,
            "avoided_loss_5d": max(0.0, -future_return),
            "missed_upside_5d": max(0.0, future_return),
        }

    @classmethod
    def _excursions(
        cls,
        bars_by_date: dict[date, Any],
        dates: list[date],
        anchor: float,
    ) -> tuple[float | None, float | None]:
        highs: list[float] = []
        lows: list[float] = []
        for value in dates:
            bar = bars_by_date.get(value)
            if bar is None:
                continue
            close = cls._positive_number(bar.close)
            high = cls._positive_number(bar.high) or close
            low = cls._positive_number(bar.low) or close
            if high is not None:
                highs.append(high)
            if low is not None:
                lows.append(low)
        if not highs or not lows:
            return None, None
        mfe = max(0.0, max(highs) / anchor - 1.0)
        mae = min(0.0, min(lows) / anchor - 1.0)
        return mfe, mae

    def _apply_updates(
        self,
        record: dict[str, Any],
        updates: dict[str, Any],
        dry_run: bool,
    ) -> bool:
        changed = any(
            not SQLiteSignalStore._stored_value_equal(
                record.get(column), value
            )
            for column, value in updates.items()
        )
        if changed and not dry_run:
            self.store.update_sell_signal_outcome(
                str(record["signal_id"]), updates, self._now_text()
            )
        return changed and not dry_run

    @staticmethod
    def _updates_would_change(
        record: dict[str, Any],
        updates: dict[str, Any],
    ) -> bool:
        return any(
            not SQLiteSignalStore._stored_value_equal(
                record.get(column), value
            )
            for column, value in updates.items()
        )

    @staticmethod
    def _snapshot_matches(
        existing: dict[str, Any],
        incoming: dict[str, Any],
    ) -> bool:
        return all(
            SQLiteSignalStore._stored_value_equal(existing.get(column), value)
            for column, value in incoming.items()
        )

    @staticmethod
    def _analytics_frame(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        if result.empty:
            for column in (
                "unrealized_return_bucket",
                "holding_days_bucket",
                "sell_reason_codes_json",
            ):
                if column not in result.columns:
                    result[column] = pd.Series(dtype="string")
            return result
        unrealized = pd.to_numeric(
            result.get("unrealized_return"), errors="coerce"
        )
        result["unrealized_return_bucket"] = pd.cut(
            unrealized,
            bins=[-math.inf, -0.10, -0.05, 0.0, 0.05, 0.10, math.inf],
            labels=["<=-10%", "-10%~-5%", "-5%~0%", "0%~5%", "5%~10%", ">=10%"],
            include_lowest=True,
        ).astype("string").fillna("unknown")
        holding = pd.to_numeric(result.get("holding_days"), errors="coerce")
        result["holding_days_bucket"] = pd.cut(
            holding,
            bins=[-math.inf, 5, 20, 60, math.inf],
            labels=["0-5", "6-20", "21-60", "61+"],
            include_lowest=True,
        ).astype("string").fillna("unknown")
        return result

    def _reason_summary(self, frame: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for record in frame.to_dict(orient="records"):
            try:
                codes = json.loads(record.get("sell_reason_codes_json") or "[]")
            except (TypeError, json.JSONDecodeError):
                codes = []
            for code in sorted(set(str(value) for value in codes)) or ["unknown"]:
                rows.append({**record, "sell_reason_code": code})
        return self._group_summary(pd.DataFrame(rows), "sell_reason_code")

    def _group_summary(self, frame: pd.DataFrame, dimension: str) -> pd.DataFrame:
        columns = [
            dimension,
            "unique_signal_count",
            "completed_5d",
            "avg_future_return_5d",
            "effective_rate_5d",
            "neutral_rate_5d",
            "harmful_rate_5d",
        ]
        if frame.empty or dimension not in frame.columns:
            return pd.DataFrame(columns=columns)
        rows: list[dict[str, Any]] = []
        for value, group in frame.groupby(dimension, dropna=False, sort=True):
            outcomes = group.get(
                "outcome_5d", pd.Series(index=group.index, dtype="string")
            ).astype("string")
            valid = outcomes.isin(["effective", "neutral", "harmful"])
            count = int(valid.sum())
            rows.append({
                dimension: "unknown" if pd.isna(value) else str(value),
                "unique_signal_count": int(group["signal_id"].astype(str).nunique()),
                "completed_5d": int(
                    self._numeric(group, "completed_5d").fillna(0).eq(1).sum()
                ),
                "avg_future_return_5d": self._mean(
                    self._numeric(group, "future_return_5d")
                ),
                "effective_rate_5d": (
                    None if count == 0 else float(outcomes.eq("effective").sum() / count)
                ),
                "neutral_rate_5d": (
                    None if count == 0 else float(outcomes.eq("neutral").sum() / count)
                ),
                "harmful_rate_5d": (
                    None if count == 0 else float(outcomes.eq("harmful").sum() / count)
                ),
            })
        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return json.loads(frame.to_json(orient="records", force_ascii=False))

    @staticmethod
    def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
        if column not in frame.columns:
            return pd.Series(dtype=float)
        return pd.to_numeric(frame[column], errors="coerce")

    @staticmethod
    def _mean(values: pd.Series) -> float | None:
        value = values.dropna().mean()
        return None if pd.isna(value) else float(value)

    @staticmethod
    def _median(values: pd.Series) -> float | None:
        value = values.dropna().median()
        return None if pd.isna(value) else float(value)

    @staticmethod
    def _anchor_resolution_counts(frame: pd.DataFrame) -> dict[str, int]:
        expected = (
            "resolved",
            "missing_signal_date_bar",
            "unsupported_intraday_anchor",
        )
        if "anchor_resolution_status" not in frame.columns:
            return {status: 0 for status in expected}
        statuses = frame["anchor_resolution_status"].astype("string")
        return {
            status: int(statuses.eq(status).sum())
            for status in expected
        }

    @staticmethod
    def _identity_hash(payload: dict[str, Any]) -> str:
        canonical = json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"sell_{digest[:24]}"

    @staticmethod
    def empty_update_summary() -> dict[str, Any]:
        summary = {
            "signals_found": 0,
            "new_signals_inserted": 0,
            "processed_count": 0,
            "rows_changed": 0,
            "unchanged_count": 0,
            "anchor_resolved_count": 0,
            "missing_anchor_count": 0,
            "unsupported_intraday_anchor_count": 0,
            "insufficient_future_bars_count": 0,
            "provider_error_count": 0,
            "signals_scanned_count": 0,
            "signals_new_count": 0,
            "signals_existing_count": 0,
            "signal_snapshots_inserted_count": 0,
            "outcome_rows_inserted_count": 0,
            "outcome_rows_updated_count": 0,
            "outcome_rows_unchanged_count": 0,
            "completed_outcomes_count": 0,
            "pending_outcomes_count": 0,
            "database_rows_changed_count": 0,
            "logical_signals_changed_count": 0,
            "signals_existing_before_collection_count": 0,
            "signals_present_after_collection_count": 0,
            "eligible_outcome_rows_evaluated_count": 0,
            "would_change_database_rows_count": 0,
            "would_change_logical_signals_count": 0,
            "_changed_signal_ids": [],
            "_would_change_signal_ids": [],
        }
        for horizon in HORIZONS:
            summary[f"filled_{horizon}d_count"] = 0
            summary[f"pending_{horizon}d_count"] = 0
        return summary

    @staticmethod
    def _add_pending_counts(
        summary: dict[str, Any],
        records: list[dict[str, Any]],
    ) -> None:
        for horizon in HORIZONS:
            summary[f"pending_{horizon}d_count"] = sum(
                not bool(record.get(f"completed_{horizon}d"))
                for record in records
            )

    @staticmethod
    def _add_outcome_row_counts(
        summary: dict[str, Any],
        records: list[dict[str, Any]],
    ) -> None:
        completed = sum(
            all(bool(record.get(f"completed_{horizon}d")) for horizon in HORIZONS)
            for record in records
        )
        summary["completed_outcomes_count"] = int(completed)
        summary["pending_outcomes_count"] = int(len(records) - completed)

    def _now_text(self) -> str:
        return self.clock().isoformat()

    @staticmethod
    def _date(value: Any) -> date:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        return date.fromisoformat(str(value)[:10])

    @classmethod
    def _optional_date(cls, value: Any) -> date | None:
        if value in (None, ""):
            return None
        try:
            return cls._date(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _text(value: Any) -> str | None:
        if value is None:
            return None
        result = str(value).strip()
        return result or None

    @staticmethod
    def _number(value: Any) -> float | None:
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return result if math.isfinite(result) else None

    @classmethod
    def _positive_number(cls, value: Any) -> float | None:
        result = cls._number(value)
        return result if result is not None and result > 0 else None

    @staticmethod
    def _integer(value: Any) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return None
