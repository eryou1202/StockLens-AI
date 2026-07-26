from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.ml.ml_preprocess import MLPreprocessor
from src.ml.shadow_manifest import (
    atomic_write_csv,
    atomic_write_json,
    pipeline_model_parameters,
)
from src.ml.walk_forward import (
    label_maturity_dates,
    mature_training_mask,
    normalized_trading_dates,
    target_horizon,
)


HORIZONS = (1, 3, 5, 10)
REQUIRED_TOP_K = (10, 20, 50)
EVALUATION_SOURCE = "historical_oof"
PURGE_VERSION = "trading_calendar_label_maturity_v1"
PURGE_METHOD = "trading-calendar label maturity <= window label_maturity_cutoff"
UNIVERSE_WARNINGS = [
    "universe_mode=fixed_liquid500; evaluation has survivorship bias risk",
    "point_in_time_universe=false; fixed universe may contain universe look-ahead",
    "results are fixed-universe research evaluation only",
]
PRE_OPEN_NO_OPEN_WARNINGS = [
    "input dataset has no open price; pre_open executable return is unavailable; "
    "reported horizon returns begin at prediction-date close",
]


@dataclass(frozen=True)
class UnifiedEvaluationConfig:
    target: str = "future_top30_5d"
    mode: str = "full"
    prediction_timing: str = "after_close"
    start_date: str | None = None
    end_date: str | None = None
    case_date: str | None = None
    top_k: tuple[int, ...] = REQUIRED_TOP_K
    minimum_symbols: int = 60
    random_seed: int = 42
    initial_train_end: str = "2025-09-30"
    min_train_samples: int = 5000
    transaction_cost_bps: float = 10.0
    slippage_bps: float = 10.0

    def validate(self) -> None:
        if self.mode not in {"smoke", "full"}:
            raise ValueError("mode must be smoke or full")
        if self.prediction_timing not in {"after_close", "pre_open"}:
            raise ValueError("prediction_timing must be after_close or pre_open")
        if tuple(sorted(set(self.top_k))) != REQUIRED_TOP_K:
            raise ValueError("top_k must contain cumulative thresholds 10, 20, and 50")
        if self.minimum_symbols <= max(self.top_k):
            raise ValueError("minimum_symbols must be greater than Top50")
        if self.min_train_samples <= 0:
            raise ValueError("min_train_samples must be positive")
        if self.transaction_cost_bps < 0 or self.slippage_bps < 0:
            raise ValueError("transaction costs must not be negative")
        if not self.target.startswith(("future_top30_", "future_bottom30_", "hit_")):
            raise ValueError("unified v1.0 requires an existing classification target")
        if target_horizon(self.target) <= 0:
            raise ValueError("target horizon must be positive")


class UnifiedModelEvaluator:
    def __init__(self, config: UnifiedEvaluationConfig | None = None) -> None:
        self.config = config or UnifiedEvaluationConfig()
        self.config.validate()
        self.preprocessor = MLPreprocessor()

    @staticmethod
    def read_research_csv(path: str | Path) -> pd.DataFrame:
        return pd.read_csv(
            path,
            encoding="utf-8-sig",
            low_memory=False,
            dtype={"label_error": "string"},
        )

    def build_oof_predictions(
        self,
        frame: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        work, source_columns, source_duplicate_count = self._prepare_frame(frame)
        calendar = normalized_trading_dates(work["_as_of_date"])
        schedule = self._prediction_schedule(calendar)
        if schedule.empty:
            raise ValueError("no eligible OOF prediction dates")

        target_values = pd.to_numeric(work[self.config.target], errors="coerce")
        scored_windows: list[pd.DataFrame] = []
        window_audit: list[dict[str, Any]] = []
        all_features: set[str] = set()

        for period, window_schedule in schedule.groupby("window_period", sort=True):
            first_prediction = pd.Timestamp(window_schedule["prediction_date"].min())
            prior_dates = calendar[calendar < first_prediction]
            if prior_dates.empty:
                continue
            label_cutoff = pd.Timestamp(prior_dates.max())
            train_mask = mature_training_mask(
                work["_as_of_date"],
                target_values,
                self.config.target,
                label_cutoff,
                max_sample_date=label_cutoff,
                trading_dates=calendar,
            )
            train = work.loc[train_mask].copy()
            maturity = label_maturity_dates(
                train["_as_of_date"], self.config.target, calendar
            )
            train_dates = pd.to_datetime(train["_as_of_date"], errors="coerce")
            audit = {
                "walk_forward_window_id": f"wf_{period}",
                "prediction_start_date": first_prediction.date().isoformat(),
                "prediction_end_date": pd.Timestamp(
                    window_schedule["prediction_date"].max()
                ).date().isoformat(),
                "label_maturity_cutoff": label_cutoff.date().isoformat(),
                "training_rows": int(len(train)),
                "training_row_after_cutoff_count": int(train_dates.gt(label_cutoff).sum()),
                "immature_training_label_count": int(maturity.gt(label_cutoff).sum()),
                "status": "skipped",
            }
            if len(train) < self.config.min_train_samples:
                audit["reason"] = "insufficient_training_rows"
                window_audit.append(audit)
                continue

            model_train = train[source_columns]
            features = self.preprocessor.select_features(model_train, self.config.target)
            y_train = pd.to_numeric(train[self.config.target], errors="coerce").astype(int)
            if not features or y_train.nunique() < 2:
                audit["reason"] = "missing_features_or_train_classes"
                window_audit.append(audit)
                continue

            prediction_frame = work.merge(
                window_schedule[[
                    "feature_cutoff_date", "prediction_date", "evaluation_anchor_date"
                ]],
                left_on="_as_of_date",
                right_on="feature_cutoff_date",
                how="inner",
                validate="many_to_one",
            )
            if prediction_frame.empty:
                audit["reason"] = "empty_prediction_window"
                window_audit.append(audit)
                continue
            label_columns = [
                column
                for horizon in HORIZONS
                for column in (
                    f"future_return_{horizon}d",
                    f"future_excess_return_{horizon}d",
                )
                if column in work.columns
            ]
            evaluation_labels = work[["_as_of_date", "symbol", *label_columns]].rename(
                columns={"_as_of_date": "_evaluation_label_date"}
            )
            prediction_frame = prediction_frame.drop(columns=label_columns, errors="ignore").merge(
                evaluation_labels,
                left_on=["evaluation_anchor_date", "symbol"],
                right_on=["_evaluation_label_date", "symbol"],
                how="left",
                validate="many_to_one",
            )
            try:
                pipeline = self.preprocessor.build_pipeline("logistic")
                pipeline.fit(self.preprocessor.numeric_frame(train, features), y_train)
                prediction_frame["model_score"] = pipeline.predict_proba(
                    self.preprocessor.numeric_frame(prediction_frame, features)
                )[:, 1]
            except Exception as exc:
                audit["reason"] = f"model_failed: {type(exc).__name__}: {exc}"
                window_audit.append(audit)
                continue
            prediction_frame["walk_forward_window_id"] = f"wf_{period}"
            prediction_frame["train_start_date"] = train_dates.min().date().isoformat()
            prediction_frame["train_end_date"] = train_dates.max().date().isoformat()
            prediction_frame["label_maturity_cutoff"] = label_cutoff.date().isoformat()
            prediction_frame["feature_count"] = len(features)
            scored_windows.append(prediction_frame)
            all_features.update(features)
            audit.update({
                "status": "trained",
                "model_type": "logistic",
                "model_parameters": pipeline_model_parameters(pipeline),
                "train_start_date": train_dates.min().date().isoformat(),
                "train_end_date": train_dates.max().date().isoformat(),
                "feature_count": len(features),
                "feature_columns": features,
                "prediction_rows": int(len(prediction_frame)),
            })
            window_audit.append(audit)

        if not scored_windows:
            raise ValueError("no walk-forward window had enough mature training data")
        scored = pd.concat(scored_windows, ignore_index=True)
        oof = self._format_oof(scored)
        duplicate_count = int(oof.duplicated(
            ["prediction_date", "symbol", "prediction_timing"]
        ).sum())
        if duplicate_count:
            raise ValueError(f"OOF prediction keys are not unique: {duplicate_count}")
        audit = {
            "walk_forward_method": "monthly expanding window; one Logistic model per prediction month",
            "purge_method": PURGE_METHOD,
            "purge_version": PURGE_VERSION,
            "source_duplicate_count": source_duplicate_count,
            "duplicate_prediction_key_count": duplicate_count,
            "feature_columns": sorted(all_features),
            "feature_count": len(all_features),
            "prediction_dates": sorted(oof["prediction_date"].dropna().unique().tolist()),
            "prediction_rows": int(len(oof)),
            "walk_forward_windows": window_audit,
            "leakage_check_summary": {
                "training_row_after_cutoff_count": sum(
                    item["training_row_after_cutoff_count"] for item in window_audit
                ),
                "immature_training_label_count": sum(
                    item["immature_training_label_count"] for item in window_audit
                ),
                "duplicate_prediction_key_count": duplicate_count,
            },
        }
        return oof, audit

    def daily_evaluation(self, oof: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        grouped = oof.groupby(["prediction_date", "prediction_timing"], sort=True)
        for (prediction_date, timing), raw_group in grouped:
            group = raw_group.sort_values("rank", kind="stable")
            if len(group) < self.config.minimum_symbols:
                continue
            row: dict[str, Any] = {
                "as_of_date": str(group["feature_cutoff_date"].iloc[0]),
                "feature_cutoff_date": str(group["feature_cutoff_date"].iloc[0]),
                "prediction_date": str(prediction_date),
                "evaluation_anchor_date": str(group["evaluation_anchor_date"].iloc[0]),
                "prediction_timing": str(timing),
                "symbol_count": int(len(group)),
                "market_regime": self._mode(group.get("market_regime")),
                "risk_regime": self._mode(group.get("risk_regime")),
                "market_return": self._mean(group.get("market_return")),
                "market_breadth": self._mean(group.get("market_breadth")),
            }
            bottom = group.tail(10)
            outside = group.loc[group["rank"].gt(50)]
            for horizon in HORIZONS:
                return_column = f"future_return_{horizon}d"
                returns = self._numeric(group, return_column)
                row[f"daily_spearman_{horizon}d"] = self._correlation(
                    group["model_score"], returns
                )
                all_return = self._mean(returns)
                outside_return = self._mean(self._numeric(outside, return_column))
                row[f"market_all_avg_return_{horizon}d"] = all_return
                row[f"positive_stock_ratio_{horizon}d"] = self._positive_rate(returns)
                row[f"outside_top50_avg_return_{horizon}d"] = outside_return
                bottom_return = self._mean(self._numeric(bottom, return_column))
                for top_k in self.config.top_k:
                    top_return = self._mean(self._numeric(group.head(top_k), return_column))
                    prefix = f"top{top_k}"
                    row[f"{prefix}_avg_return_{horizon}d"] = top_return
                    row[f"{prefix}_excess_vs_all_{horizon}d"] = self._difference(
                        top_return, all_return
                    )
                    row[f"{prefix}_excess_vs_outside_{horizon}d"] = self._difference(
                        top_return, outside_return
                    )
                row[f"top_bottom_spread_{horizon}d"] = self._difference(
                    row[f"top10_avg_return_{horizon}d"], bottom_return
                )
            rows.append(row)
        return pd.DataFrame(rows).sort_values(
            ["prediction_date", "prediction_timing"], kind="stable"
        ).reset_index(drop=True) if rows else pd.DataFrame()

    def daily_summary(self, daily: pd.DataFrame) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        for horizon in HORIZONS:
            suffix = f"{horizon}d"
            spearman = self._numeric(daily, f"daily_spearman_{suffix}")
            spread = self._numeric(daily, f"top_bottom_spread_{suffix}")
            excess_column = f"top10_excess_vs_outside_{suffix}"
            excess = self._numeric(daily, excess_column)
            valid_excess = daily.loc[excess.notna()].copy() if not daily.empty else daily
            best = None
            worst = None
            if not valid_excess.empty:
                numeric_excess = pd.to_numeric(valid_excess[excess_column], errors="coerce")
                best = valid_excess.loc[numeric_excess.idxmax()]
                worst = valid_excess.loc[numeric_excess.idxmin()]
            item: dict[str, Any] = {
                "valid_date_count": int(spearman.notna().sum()),
                "avg_daily_spearman": self._mean(spearman),
                "median_daily_spearman": self._median(spearman),
                "positive_spearman_date_rate": self._positive_rate(spearman),
                "outside_top50_avg_return": self._mean(
                    self._numeric(daily, f"outside_top50_avg_return_{suffix}")
                ),
                "avg_top_bottom_spread": self._mean(spread),
                "median_top_bottom_spread": self._median(spread),
                "positive_spread_date_rate": self._positive_rate(spread),
                "best_date": None if best is None else str(best["prediction_date"]),
                "worst_date": None if worst is None else str(worst["prediction_date"]),
                "best_date_excess": None if best is None else self._number(best[excess_column]),
                "worst_date_excess": None if worst is None else self._number(worst[excess_column]),
            }
            for top_k in self.config.top_k:
                prefix = f"top{top_k}"
                item[f"{prefix}_avg_return"] = self._mean(
                    self._numeric(daily, f"{prefix}_avg_return_{suffix}")
                )
                item[f"{prefix}_avg_excess_vs_outside"] = self._mean(
                    self._numeric(daily, f"{prefix}_excess_vs_outside_{suffix}")
                )
                item[f"{prefix}_positive_excess_date_rate"] = self._positive_rate(
                    self._numeric(daily, f"{prefix}_excess_vs_outside_{suffix}")
                )
            summary[f"{horizon}D"] = item
        return summary

    def weekly_evaluation(
        self,
        oof: pd.DataFrame,
        source_frame: pd.DataFrame,
    ) -> tuple[pd.DataFrame, list[str]]:
        source, _, _ = self._prepare_frame(source_frame)
        calendar = normalized_trading_dates(source["_as_of_date"])
        weeks = [
            pd.DatetimeIndex(group).sort_values()
            for _, group in pd.Series(calendar).groupby(calendar.to_period("W-SUN"), sort=True)
        ]
        close_column = self._first_column(source, ("current_price", "close", "close_price"))
        open_column = self._first_column(source, ("open", "open_price"))
        skipped: list[str] = []
        if close_column is None:
            skipped.append("weekly_close_to_close: no close/current_price column")
        if open_column is None:
            skipped.append("weekly_open_to_close: input dataset has no open column")
        if close_column is None:
            return pd.DataFrame(), skipped

        source_prices = source[["_as_of_date", "symbol", close_column] + (
            [open_column] if open_column else []
        )].copy()
        source_prices[close_column] = pd.to_numeric(source_prices[close_column], errors="coerce")
        if open_column:
            source_prices[open_column] = pd.to_numeric(source_prices[open_column], errors="coerce")
        oof_dates = pd.to_datetime(oof["as_of_date"], errors="coerce").dt.normalize()
        previous: dict[int, set[str]] = {}
        rows: list[dict[str, Any]] = []
        cost_rate = self._round_trip_cost_rate()

        for index in range(len(weeks) - 1):
            current_dates = weeks[index]
            next_dates = weeks[index + 1]
            week_end = pd.Timestamp(current_dates.max())
            next_first = pd.Timestamp(next_dates.min())
            next_last = pd.Timestamp(next_dates.max())
            ranking = oof.loc[oof_dates.eq(week_end)].sort_values("rank", kind="stable")
            if len(ranking) < self.config.minimum_symbols:
                continue
            base = source_prices.loc[source_prices["_as_of_date"].eq(week_end), [
                "symbol", close_column
            ]].rename(columns={close_column: "_base_close"})
            last = source_prices.loc[source_prices["_as_of_date"].eq(next_last), [
                "symbol", close_column
            ]].rename(columns={close_column: "_last_close"})
            merged = ranking.merge(base, on="symbol", how="left").merge(
                last, on="symbol", how="left"
            )
            merged["_close_return"] = merged["_last_close"] / merged["_base_close"] - 1.0
            if open_column:
                first_open = source_prices.loc[
                    source_prices["_as_of_date"].eq(next_first), ["symbol", open_column]
                ].rename(columns={open_column: "_first_open"})
                merged = merged.merge(first_open, on="symbol", how="left")
                merged["_open_return"] = merged["_last_close"] / merged["_first_open"] - 1.0
            else:
                merged["_open_return"] = np.nan

            row: dict[str, Any] = {
                "week_end_date": week_end.date().isoformat(),
                "next_week_first_date": next_first.date().isoformat(),
                "next_week_last_date": next_last.date().isoformat(),
                "next_week_trade_day_count": int(len(next_dates)),
                "week_type": "full_week" if len(next_dates) == 5 else "short_week",
                "symbol_count": int(len(merged)),
                "market_week_return": self._mean(merged["_close_return"]),
                "positive_stock_ratio": self._positive_rate(merged["_close_return"]),
                "market_regime": self._mode(merged.get("market_regime")),
                "risk_regime": self._mode(merged.get("risk_regime")),
                "return_basis": "open_to_close" if open_column else "close_to_close",
            }
            outside = merged.loc[merged["rank"].gt(50)]
            bottom = merged.tail(10)
            outside_close = self._mean(outside["_close_return"])
            outside_open = self._mean(outside["_open_return"])
            row["outside_top50_close_to_close_return"] = outside_close
            row["outside_top50_open_to_close_return"] = outside_open
            for top_k in self.config.top_k:
                prefix = f"top{top_k}"
                selected = merged.head(top_k)
                close_return = self._mean(selected["_close_return"])
                open_return = self._mean(selected["_open_return"])
                row[f"{prefix}_close_to_close_return"] = close_return
                row[f"{prefix}_open_to_close_return"] = open_return
                basis_return = open_return if open_column else close_return
                outside_basis = outside_open if open_column else outside_close
                row[f"{prefix}_excess_vs_outside"] = self._difference(
                    basis_return, outside_basis
                )
                symbols = set(selected["symbol"].astype(str))
                prior = previous.get(top_k)
                turnover = 1.0 if prior is None else 1.0 - len(prior & symbols) / top_k
                previous[top_k] = symbols
                row[f"{prefix}_turnover"] = float(turnover)
                row[f"{prefix}_gross_return"] = basis_return
                row[f"{prefix}_transaction_cost"] = cost_rate
                row[f"{prefix}_net_return"] = (
                    None if basis_return is None else basis_return - cost_rate
                )
            bottom_basis = self._mean(
                bottom["_open_return"] if open_column else bottom["_close_return"]
            )
            row["top_bottom_spread"] = self._difference(
                row["top10_gross_return"], bottom_basis
            )
            row["weekly_turnover"] = row["top20_turnover"]
            row["gross_return"] = row["top20_gross_return"]
            row["transaction_cost"] = row["top20_transaction_cost"]
            row["net_return"] = row["top20_net_return"]
            rows.append(row)
        return pd.DataFrame(rows), skipped

    def weekly_summary(self, weekly: pd.DataFrame) -> dict[str, Any]:
        result: dict[str, Any] = {"primary_scope": "full_week"}
        scopes = {
            "all_weeks": weekly,
            "full_week": weekly.loc[weekly.get("week_type", pd.Series(dtype=str)).eq("full_week")],
            "short_week": weekly.loc[weekly.get("week_type", pd.Series(dtype=str)).eq("short_week")],
        } if not weekly.empty else {
            "all_weeks": weekly, "full_week": weekly, "short_week": weekly
        }
        for scope, frame in scopes.items():
            result[scope] = {}
            for top_k in self.config.top_k:
                prefix = f"top{top_k}"
                returns = self._numeric(frame, f"{prefix}_gross_return")
                excess = self._numeric(frame, f"{prefix}_excess_vs_outside")
                valid = frame.loc[excess.notna()].copy() if not frame.empty else frame
                best = worst = None
                if not valid.empty:
                    values = pd.to_numeric(valid[f"{prefix}_excess_vs_outside"], errors="coerce")
                    best = valid.loc[values.idxmax()]
                    worst = valid.loc[values.idxmin()]
                result[scope][prefix] = {
                    "week_count": int(len(frame)),
                    "avg_return": self._mean(returns),
                    "median_return": self._median(returns),
                    "avg_excess_vs_outside": self._mean(excess),
                    "median_excess_vs_outside": self._median(excess),
                    "positive_excess_week_rate": self._positive_rate(excess),
                    "avg_top_bottom_spread": self._mean(
                        self._numeric(frame, "top_bottom_spread")
                    ),
                    "positive_spread_week_rate": self._positive_rate(
                        self._numeric(frame, "top_bottom_spread")
                    ),
                    "best_week": None if best is None else str(best["week_end_date"]),
                    "worst_week": None if worst is None else str(worst["week_end_date"]),
                    "max_consecutive_negative_excess_weeks": self._max_negative_run(excess),
                    "avg_turnover": self._mean(
                        self._numeric(frame, f"{prefix}_turnover")
                    ),
                    "avg_transaction_cost": self._mean(
                        self._numeric(frame, f"{prefix}_transaction_cost")
                    ),
                    "avg_net_return": self._mean(
                        self._numeric(frame, f"{prefix}_net_return")
                    ),
                    "portfolio_max_drawdown": self._max_drawdown_like(
                        self._numeric(frame, f"{prefix}_net_return")
                    ),
                }
        return result

    def horizon_comparison(
        self,
        daily: pd.DataFrame,
        weekly: pd.DataFrame,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for horizon in HORIZONS:
            suffix = f"{horizon}d"
            for top_k in self.config.top_k:
                prefix = f"top{top_k}"
                valid = (
                    self._numeric(daily, f"daily_spearman_{suffix}").notna()
                    | self._numeric(daily, f"{prefix}_avg_return_{suffix}").notna()
                )
                date_column = (
                    "prediction_date" if "prediction_date" in daily.columns else "as_of_date"
                )
                if date_column in daily.columns:
                    valid_date_count = int(
                        pd.to_datetime(
                            daily.loc[valid, date_column], errors="coerce"
                        ).dt.normalize().nunique()
                    )
                else:
                    valid_date_count = int(valid.sum())
                rows.append({
                    "evaluation_mode": "daily_historical",
                    "horizon": f"{horizon}D",
                    "top_bucket": prefix,
                    "date_or_week_count": valid_date_count,
                    "avg_spearman": self._mean(
                        self._numeric(daily, f"daily_spearman_{suffix}")
                    ),
                    "median_spearman": self._median(
                        self._numeric(daily, f"daily_spearman_{suffix}")
                    ),
                    "avg_return": self._mean(
                        self._numeric(daily, f"{prefix}_avg_return_{suffix}")
                    ),
                    "avg_excess_vs_outside": self._mean(
                        self._numeric(daily, f"{prefix}_excess_vs_outside_{suffix}")
                    ),
                    "positive_excess_rate": self._positive_rate(
                        self._numeric(daily, f"{prefix}_excess_vs_outside_{suffix}")
                    ),
                    "avg_top_bottom_spread": self._mean(
                        self._numeric(daily, f"top_bottom_spread_{suffix}")
                    ),
                    "positive_spread_rate": self._positive_rate(
                        self._numeric(daily, f"top_bottom_spread_{suffix}")
                    ),
                })
        full_weeks = weekly.loc[weekly.get("week_type", pd.Series(dtype=str)).eq("full_week")]
        for top_k in self.config.top_k:
            prefix = f"top{top_k}"
            rows.append({
                "evaluation_mode": "weekly_non_overlapping",
                "horizon": "5D",
                "top_bucket": prefix,
                "date_or_week_count": int(len(full_weeks)),
                "avg_spearman": None,
                "median_spearman": None,
                "avg_return": self._mean(self._numeric(full_weeks, f"{prefix}_gross_return")),
                "avg_excess_vs_outside": self._mean(
                    self._numeric(full_weeks, f"{prefix}_excess_vs_outside")
                ),
                "positive_excess_rate": self._positive_rate(
                    self._numeric(full_weeks, f"{prefix}_excess_vs_outside")
                ),
                "avg_top_bottom_spread": self._mean(
                    self._numeric(full_weeks, "top_bottom_spread")
                ),
                "positive_spread_rate": self._positive_rate(
                    self._numeric(full_weeks, "top_bottom_spread")
                ),
            })
        return pd.DataFrame(rows)

    def regime_comparison(
        self,
        daily: pd.DataFrame,
    ) -> tuple[pd.DataFrame, list[str]]:
        if daily.empty:
            return pd.DataFrame(), ["regime_comparison: no daily evaluation rows"]
        definitions: list[tuple[str, pd.Series]] = []
        skipped: list[str] = []
        for column in ("market_regime", "risk_regime"):
            if column in daily.columns and daily[column].notna().any():
                definitions.append((column, daily[column].astype("string")))
            else:
                skipped.append(f"regime_comparison: {column} unavailable")
        for column, name in (("market_return", "market_return_quantile"), (
            "market_breadth", "market_breadth_quantile"
        )):
            values = self._numeric(daily, column)
            if values.notna().sum() >= 4 and values.nunique(dropna=True) >= 4:
                definitions.append((name, pd.qcut(
                    values, q=4, labels=["q1", "q2", "q3", "q4"], duplicates="drop"
                ).astype("string")))
            else:
                skipped.append(f"regime_comparison: {name} unavailable")

        rows: list[dict[str, Any]] = []
        for regime_type, labels in definitions:
            for regime_value in labels.dropna().unique():
                group = daily.loc[labels.eq(regime_value)]
                rows.append({
                    "regime_type": regime_type,
                    "regime_value": str(regime_value),
                    "date_count": int(len(group)),
                    "top10_excess": self._mean(
                        self._numeric(group, "top10_excess_vs_outside_5d")
                    ),
                    "top20_excess": self._mean(
                        self._numeric(group, "top20_excess_vs_outside_5d")
                    ),
                    "top50_excess": self._mean(
                        self._numeric(group, "top50_excess_vs_outside_5d")
                    ),
                    "positive_excess_rate": self._positive_rate(
                        self._numeric(group, "top10_excess_vs_outside_5d")
                    ),
                    "avg_spearman": self._mean(
                        self._numeric(group, "daily_spearman_5d")
                    ),
                    "avg_top_bottom_spread": self._mean(
                        self._numeric(group, "top_bottom_spread_5d")
                    ),
                })
        return pd.DataFrame(rows), skipped

    def case_inspection(
        self,
        oof: pd.DataFrame,
        audit: dict[str, Any],
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        if not self.config.case_date:
            raise ValueError("case_date is required for case inspection")
        requested = pd.Timestamp(self.config.case_date).normalize()
        prediction_dates = pd.to_datetime(oof["prediction_date"], errors="coerce").dt.normalize()
        candidates = sorted(prediction_dates.loc[prediction_dates.ge(requested)].dropna().unique())
        if not candidates:
            raise ValueError(f"no OOF case available on or after {requested.date()}")
        actual = pd.Timestamp(candidates[0])
        case = oof.loc[prediction_dates.eq(actual)].sort_values("rank", kind="stable").copy()
        if case.empty:
            raise ValueError("case prediction set is empty")
        window_id = str(case["walk_forward_window_id"].iloc[0])
        window = next(
            (item for item in audit.get("walk_forward_windows", [])
             if item.get("walk_forward_window_id") == window_id),
            {},
        )
        duplicate_count = int(case.duplicated(
            ["prediction_date", "symbol", "prediction_timing"]
        ).sum())
        feature_cutoff = pd.Timestamp(case["feature_cutoff_date"].iloc[0]).normalize()
        evaluation_anchor = pd.Timestamp(case["evaluation_anchor_date"].iloc[0]).normalize()
        executable_open = bool(case["executable_open_return_available"].iloc[0])
        warnings = list(UNIVERSE_WARNINGS)
        if self.config.prediction_timing == "pre_open" and not executable_open:
            warnings.extend(PRE_OPEN_NO_OPEN_WARNINGS)
        payload: dict[str, Any] = {
            "requested_prediction_date": requested.date().isoformat(),
            "actual_prediction_date": actual.date().isoformat(),
            "feature_anchor_date": feature_cutoff.date().isoformat(),
            "prediction_date": actual.date().isoformat(),
            "evaluation_anchor_date": evaluation_anchor.date().isoformat(),
            "evaluation_anchor_type": "prediction_date_close",
            "executable_open_return_available": executable_open,
            "horizon_return_semantics": "prediction_date_close_to_future",
            "prediction_timing": self.config.prediction_timing,
            "feature_cutoff_date": feature_cutoff.date().isoformat(),
            "train_start_date": str(case["train_start_date"].iloc[0]),
            "train_end_date": str(case["train_end_date"].iloc[0]),
            "label_maturity_cutoff": str(case["label_maturity_cutoff"].iloc[0]),
            "target": self.config.target,
            "model_type": "logistic",
            "feature_count": int(case["feature_count"].iloc[0]),
            "universe_size": int(len(case)),
            "top10_symbols": case.head(10)["symbol"].astype(str).tolist(),
            "top20_symbols": case.head(20)["symbol"].astype(str).tolist(),
            "top50_symbols": case.head(50)["symbol"].astype(str).tolist(),
            "leakage_checks": {
                "feature_after_cutoff_count": int(
                    pd.to_datetime(case["as_of_date"], errors="coerce").gt(feature_cutoff).sum()
                ),
                "training_row_after_cutoff_count": int(
                    window.get("training_row_after_cutoff_count", 0)
                ),
                "immature_training_label_count": int(
                    window.get("immature_training_label_count", 0)
                ),
                "duplicate_prediction_key_count": duplicate_count,
            },
            "warnings": warnings,
            "evaluation_source": "historical_replay",
        }
        for horizon in HORIZONS:
            payload[f"actual_return_{horizon}d"] = {
                f"top{top_k}": self._mean(
                    self._numeric(case.head(top_k), f"future_return_{horizon}d")
                )
                for top_k in self.config.top_k
            }
        case["case_source"] = "historical_replay"
        return payload, case

    def run(
        self,
        dataset_path: str | Path,
        output_dir: str | Path,
        *,
        reuse_oof: bool = False,
        overwrite: bool = False,
        shadow_history_path: str | Path | None = None,
    ) -> dict[str, Any]:
        dataset = Path(dataset_path)
        output = Path(output_dir)
        if not dataset.exists():
            raise FileNotFoundError(f"dataset not found: {dataset}")
        summary_path = output / "unified_model_evaluation_summary.json"
        if self.config.mode == "full" and summary_path.exists() and not overwrite:
            raise FileExistsError("full evaluation output exists; pass --overwrite to replace it")
        frame = self.read_research_csv(dataset)
        self._validate_dataset(frame)
        dataset_signature = self._dataset_signature(dataset, frame)
        output.mkdir(parents=True, exist_ok=True)
        oof_path = output / "unified_oof_predictions.csv"
        metadata_path = output / "unified_model_evaluation_metadata.json"

        if reuse_oof:
            if not oof_path.exists() or not metadata_path.exists():
                raise ValueError(
                    "OOF reuse requested but OOF or metadata is missing; "
                    "re-run without --reuse-oof to generate it"
                )
            oof = pd.read_csv(oof_path, encoding="utf-8-sig", low_memory=False)
            prior_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            current_features = self._expected_feature_columns(frame)
            oof_config = self._oof_config(current_features)
            self._validate_oof_reuse(prior_metadata, dataset_signature, oof_config)
            duplicate_count = int(oof.duplicated(
                ["prediction_date", "symbol", "prediction_timing"]
            ).sum())
            if duplicate_count:
                raise ValueError(
                    f"reused OOF contains {duplicate_count} duplicate prediction keys; "
                    "re-run without --reuse-oof to generate it"
                )
            audit = {
                key: prior_metadata.get(key)
                for key in (
                    "walk_forward_method", "purge_method", "purge_version",
                    "source_duplicate_count",
                    "duplicate_prediction_key_count", "feature_columns", "feature_count",
                    "prediction_dates", "prediction_rows", "walk_forward_windows",
                    "leakage_check_summary",
                )
            }
        else:
            oof, audit = self.build_oof_predictions(frame)
            oof_config = self._oof_config(audit.get("feature_columns", []))

        daily = self.daily_evaluation(oof)
        weekly, weekly_skipped = self.weekly_evaluation(oof, frame)
        horizon = self.horizon_comparison(daily, weekly)
        regime, regime_skipped = self.regime_comparison(daily)
        daily_summary = self.daily_summary(daily)
        weekly_summary = self.weekly_summary(weekly)
        skipped_metrics = weekly_skipped + regime_skipped
        semantic_warnings = self._semantic_warnings(frame)

        case_payload: dict[str, Any] | None = None
        case_frame: pd.DataFrame | None = None
        output_files = {
            "summary": str(summary_path),
            "metadata": str(metadata_path),
            "oof_predictions": str(oof_path),
            "daily_evaluation": str(output / "daily_evaluation_by_date.csv"),
            "weekly_evaluation": str(output / "weekly_evaluation_by_week.csv"),
            "horizon_comparison": str(output / "horizon_comparison.csv"),
            "regime_comparison": str(output / "regime_comparison.csv"),
        }
        if self.config.case_date:
            case_payload, case_frame = self.case_inspection(oof, audit)
            requested_case = pd.Timestamp(self.config.case_date).date().isoformat()
            case_stem = f"{requested_case}_{self.config.prediction_timing}"
            cases = output / "cases"
            cases.mkdir(parents=True, exist_ok=True)
            output_files["case_json"] = str(cases / f"{case_stem}.json")
            output_files["case_csv"] = str(cases / f"{case_stem}.csv")

        atomic_write_csv(oof_path, oof)
        atomic_write_csv(output_files["daily_evaluation"], daily)
        atomic_write_csv(output_files["weekly_evaluation"], weekly)
        atomic_write_csv(output_files["horizon_comparison"], horizon)
        atomic_write_csv(output_files["regime_comparison"], regime)
        if case_payload is not None and case_frame is not None:
            self._write_json(Path(output_files["case_json"]), case_payload)
            atomic_write_csv(output_files["case_csv"], case_frame)

        generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
        summary = {
            "dataset_path": str(dataset),
            "dataset_hash": dataset_signature["dataset_hash"],
            "dataset_rows": dataset_signature["dataset_rows"],
            "dataset_min_date": dataset_signature["dataset_min_date"],
            "dataset_max_date": dataset_signature["dataset_max_date"],
            "feature_count": int(audit.get("feature_count") or 0),
            "target": self.config.target,
            "model_type": "logistic",
            "evaluation_generated_at": generated_at,
            "walk_forward_method": audit.get("walk_forward_method"),
            "purge_method": audit.get("purge_method"),
            "universe_mode": "fixed_liquid500",
            "point_in_time_universe": False,
            "daily_summary": daily_summary,
            "weekly_summary": weekly_summary,
            "horizon_summary": self._records(horizon),
            "regime_summary": self._records(regime),
            "case_summary": case_payload,
            "warnings": list(UNIVERSE_WARNINGS) + semantic_warnings + skipped_metrics,
            "research_only": True,
            "formal_recommendation_enabled": False,
        }
        metadata = {
            **audit,
            "dataset_path": str(dataset),
            "dataset_hash": summary["dataset_hash"],
            "dataset_signature": dataset_signature,
            "oof_config": oof_config,
            "purge_version": PURGE_VERSION,
            "target": self.config.target,
            "model_type": "logistic",
            "feature_columns": audit.get("feature_columns", []),
            "excluded_columns": sorted(self.preprocessor.EXCLUDED_COLUMNS),
            "excluded_prefixes": list(self.preprocessor.EXCLUDED_PREFIXES),
            "top_k": list(self.config.top_k),
            "top_k_semantics": "cumulative ranks 1..K; outside_top50 is rank > 50",
            "transaction_cost_config": {
                "transaction_cost_bps": self.config.transaction_cost_bps,
                "slippage_bps": self.config.slippage_bps,
                "round_trip_cost_rate": self._round_trip_cost_rate(),
                "definition": "2 * (transaction_cost_bps + slippage_bps) / 10000",
            },
            "turnover_definition": "1 - intersection(previous_top_k,current_top_k) / top_k",
            "top_bottom_spread_definition": "Top10 average return - Bottom10 average return",
            "transaction_cost_application": "full round-trip cost deducted from each non-overlapping portfolio return",
            "minimum_symbols_per_date": self.config.minimum_symbols,
            "random_seed": self.config.random_seed,
            "logistic_random_seed": 42,
            "logistic_parameters": {
                "max_iter": 2000,
                "class_weight": "balanced",
                "random_state": 42,
            },
            "code_version": self._code_version(),
            "prediction_timing": self.config.prediction_timing,
            "evaluation_anchor_type": "prediction_date_close",
            "horizon_return_semantics": "prediction_date_close_to_future",
            "executable_open_return_available": bool(
                self.config.prediction_timing == "pre_open"
                and self._first_column(frame, ("open", "open_price")) is not None
            ),
            "evaluation_source": EVALUATION_SOURCE,
            "universe_mode": "fixed_liquid500",
            "point_in_time_universe": False,
            "output_files": output_files,
            "skipped_metrics": skipped_metrics,
            "warnings": list(UNIVERSE_WARNINGS) + semantic_warnings,
            "research_only": True,
            "formal_recommendation_enabled": False,
        }
        from src.ml.unified_evaluation_analysis import UnifiedEvaluationAnalyzer

        analyzer = UnifiedEvaluationAnalyzer()
        shadow = None
        manifest_history = None
        manifest_dir = None
        if shadow_history_path is not None and Path(shadow_history_path).exists():
            shadow_path = Path(shadow_history_path)
            shadow = analyzer.read_csv(shadow_path)
            manifest_history_path = shadow_path.parent / "ml_shadow_manifest_history.csv"
            if manifest_history_path.exists():
                manifest_history = analyzer.read_csv(manifest_history_path)
            candidate_manifest_dir = shadow_path.parent / "manifests"
            if candidate_manifest_dir.exists():
                manifest_dir = candidate_manifest_dir
        analysis = analyzer.analyze(
            oof,
            daily,
            weekly,
            metadata,
            shadow,
            manifest_history,
            manifest_dir,
        )
        analysis_paths = analyzer.write_outputs(output, analysis)
        output_files.update(analysis_paths)
        summary.update(analysis["summary_fields"])
        metadata["temporal_stability_windows"] = [20, 40, 60]
        metadata["live_shadow_history_path"] = (
            None if shadow_history_path is None else str(shadow_history_path)
        )
        self._write_json(summary_path, summary)
        self._write_json(metadata_path, metadata)
        return {
            "summary": summary,
            "metadata": metadata,
            "oof_rows": int(len(oof)),
            "oof_date_count": int(oof["prediction_date"].nunique()),
            "daily_rows": int(len(daily)),
            "weekly_rows": int(len(weekly)),
            "output_files": output_files,
        }

    def _dataset_signature(self, dataset: Path, frame: pd.DataFrame) -> dict[str, Any]:
        dates = pd.to_datetime(frame["as_of_date"], errors="coerce")
        return {
            "dataset_hash": self._file_hash(dataset),
            "dataset_rows": int(len(frame)),
            "dataset_min_date": dates.min().date().isoformat(),
            "dataset_max_date": dates.max().date().isoformat(),
        }

    def _oof_config(self, feature_columns: Iterable[str]) -> dict[str, Any]:
        features = sorted(str(column) for column in feature_columns)
        return {
            "target": self.config.target,
            "prediction_timing": self.config.prediction_timing,
            "start_date": self._normalized_config_date(self.config.start_date),
            "end_date": self._normalized_config_date(self.config.end_date),
            "initial_train_end": self._normalized_config_date(
                self.config.initial_train_end
            ),
            "min_train_samples": int(self.config.min_train_samples),
            "minimum_symbols": int(self.config.minimum_symbols),
            "top_k": list(self.config.top_k),
            "purge_method": PURGE_METHOD,
            "purge_version": PURGE_VERSION,
            "feature_columns": features,
            "feature_count": len(features),
            "mode": self.config.mode,
            "case_date": self._normalized_config_date(self.config.case_date),
            "random_seed": int(self.config.random_seed),
            "evaluation_anchor_type": "prediction_date_close",
            "horizon_return_semantics": "prediction_date_close_to_future",
        }

    def _expected_feature_columns(self, frame: pd.DataFrame) -> list[str]:
        work, source_columns, _ = self._prepare_frame(frame)
        calendar = normalized_trading_dates(work["_as_of_date"])
        schedule = self._prediction_schedule(calendar)
        target_values = pd.to_numeric(work[self.config.target], errors="coerce")
        features: set[str] = set()
        for _, window_schedule in schedule.groupby("window_period", sort=True):
            first_prediction = pd.Timestamp(window_schedule["prediction_date"].min())
            prior_dates = calendar[calendar < first_prediction]
            if prior_dates.empty:
                continue
            label_cutoff = pd.Timestamp(prior_dates.max())
            train_mask = mature_training_mask(
                work["_as_of_date"],
                target_values,
                self.config.target,
                label_cutoff,
                max_sample_date=label_cutoff,
                trading_dates=calendar,
            )
            train = work.loc[train_mask]
            if len(train) < self.config.min_train_samples:
                continue
            y_train = pd.to_numeric(train[self.config.target], errors="coerce").astype(int)
            if y_train.nunique() < 2:
                continue
            features.update(
                self.preprocessor.select_features(train[source_columns], self.config.target)
            )
        return sorted(features)

    @staticmethod
    def _validate_oof_reuse(
        prior_metadata: dict[str, Any],
        dataset_signature: dict[str, Any],
        oof_config: dict[str, Any],
    ) -> None:
        mismatches: list[str] = []
        prior_signature = prior_metadata.get("dataset_signature") or {}
        prior_config = prior_metadata.get("oof_config") or {}
        for field, expected in dataset_signature.items():
            if prior_signature.get(field) != expected:
                mismatches.append(f"dataset_signature.{field}")
        for field, expected in oof_config.items():
            if prior_config.get(field) != expected:
                mismatches.append(f"oof_config.{field}")
        if mismatches:
            fields = ", ".join(mismatches)
            raise ValueError(
                f"OOF reuse rejected because metadata does not match: {fields}; "
                "re-run without --reuse-oof to generate compatible OOF predictions"
            )

    def _semantic_warnings(self, frame: pd.DataFrame) -> list[str]:
        has_open = self._first_column(frame, ("open", "open_price")) is not None
        if self.config.prediction_timing == "pre_open" and not has_open:
            return list(PRE_OPEN_NO_OPEN_WARNINGS)
        return []

    @staticmethod
    def _normalized_config_date(value: str | None) -> str | None:
        return None if value is None else pd.Timestamp(value).date().isoformat()

    def _prepare_frame(
        self, frame: pd.DataFrame
    ) -> tuple[pd.DataFrame, list[str], int]:
        self._validate_dataset(frame)
        source_columns = list(frame.columns)
        work = frame.copy()
        work["_as_of_date"] = pd.to_datetime(work["as_of_date"], errors="coerce").dt.normalize()
        work["symbol"] = work["symbol"].astype(str)
        work = work.loc[work["_as_of_date"].notna() & work["symbol"].ne("")].copy()
        duplicate_mask = work.duplicated(["_as_of_date", "symbol"], keep="last")
        duplicate_count = int(duplicate_mask.sum())
        if duplicate_count:
            work = work.loc[~duplicate_mask].copy()
        return work, source_columns, duplicate_count

    def _validate_dataset(self, frame: pd.DataFrame) -> None:
        required = {"as_of_date", "symbol", self.config.target}
        required.update(f"future_return_{horizon}d" for horizon in HORIZONS)
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"dataset missing required columns: {missing}")

    def _prediction_schedule(self, calendar: pd.DatetimeIndex) -> pd.DataFrame:
        if self.config.prediction_timing == "after_close":
            schedule = pd.DataFrame({
                "feature_cutoff_date": calendar,
                "prediction_date": calendar,
                "evaluation_anchor_date": calendar,
            })
        else:
            schedule = pd.DataFrame({
                "feature_cutoff_date": calendar[:-1],
                "prediction_date": calendar[1:],
                "evaluation_anchor_date": calendar[1:],
            })
        initial = pd.Timestamp(self.config.initial_train_end).normalize()
        schedule = schedule.loc[schedule["prediction_date"].gt(initial)].copy()
        if self.config.start_date:
            schedule = schedule.loc[
                schedule["prediction_date"].ge(pd.Timestamp(self.config.start_date).normalize())
            ]
        if self.config.end_date:
            schedule = schedule.loc[
                schedule["prediction_date"].le(pd.Timestamp(self.config.end_date).normalize())
            ]
        if self.config.mode == "smoke" and not schedule.empty:
            if self.config.case_date:
                requested = pd.Timestamp(self.config.case_date).normalize()
                positions = schedule.index[schedule["prediction_date"].ge(requested)]
                anchor = positions[0] if len(positions) else schedule.index[-1]
                anchor_position = schedule.index.get_loc(anchor)
                start = max(0, anchor_position - 2)
                schedule = schedule.iloc[start: anchor_position + 1].copy()
            else:
                schedule = schedule.tail(3).copy()
        schedule["window_period"] = schedule["prediction_date"].dt.strftime("%Y-%m")
        return schedule.reset_index(drop=True)

    def _format_oof(self, scored: pd.DataFrame) -> pd.DataFrame:
        scored = scored.sort_values(
            ["prediction_date", "model_score", "symbol"],
            ascending=[True, False, True],
            kind="stable",
        ).reset_index(drop=True)
        grouped = scored.groupby("prediction_date", sort=False)
        scored["rank"] = grouped.cumcount() + 1
        counts = grouped["symbol"].transform("size")
        scored["percentile_rank"] = np.where(
            counts.gt(1), 1.0 - (scored["rank"] - 1) / (counts - 1), 1.0
        )
        for top_k in self.config.top_k:
            scored[f"top{top_k}_flag"] = scored["rank"].le(top_k).astype(int)
        scored["outside_top50_flag"] = scored["rank"].gt(50).astype(int)
        scored["risk_level"] = self._optional_column(
            scored, ("risk_level", "shadow_risk_level")
        )
        scored["quant_score"] = self._optional_column(scored, ("quant_score",))
        scored["market_return"] = self._optional_column(
            scored, ("market_return", "market_hs300_return_1d")
        )
        scored["market_breadth"] = self._optional_column(
            scored, ("market_breadth", "breadth_up_ratio_1d", "breadth_up_ratio_5d")
        )
        scored["market_regime"] = self._optional_column(scored, ("market_regime",))
        scored["risk_regime"] = self._optional_column(scored, ("risk_regime",))
        scored["close_price"] = self._optional_column(
            scored, ("current_price", "close", "close_price")
        )
        scored["open_price"] = self._optional_column(scored, ("open", "open_price"))
        scored["as_of_date"] = pd.to_datetime(
            scored["feature_cutoff_date"], errors="coerce"
        ).dt.date.astype(str)
        scored["feature_anchor_date"] = scored["as_of_date"]
        scored["prediction_date"] = pd.to_datetime(
            scored["prediction_date"], errors="coerce"
        ).dt.date.astype(str)
        scored["feature_cutoff_date"] = scored["as_of_date"]
        scored["evaluation_anchor_date"] = pd.to_datetime(
            scored["evaluation_anchor_date"], errors="coerce"
        ).dt.date.astype(str)
        scored["evaluation_anchor_type"] = "prediction_date_close"
        scored["horizon_return_semantics"] = "prediction_date_close_to_future"
        scored["executable_open_return_available"] = bool(
            self.config.prediction_timing == "pre_open"
            and scored["open_price"].notna().any()
        )
        scored["prediction_timing"] = self.config.prediction_timing
        scored["evaluation_source"] = EVALUATION_SOURCE
        scored["target"] = self.config.target
        scored["model_type"] = "logistic"
        columns = [
            "as_of_date", "feature_anchor_date", "prediction_date",
            "feature_cutoff_date", "evaluation_anchor_date", "evaluation_anchor_type",
            "horizon_return_semantics", "executable_open_return_available", "symbol",
            "model_score", "rank", "percentile_rank", "top10_flag", "top20_flag",
            "top50_flag", "outside_top50_flag", "risk_level", "quant_score",
            "market_return", "market_breadth", "market_regime", "risk_regime",
            "close_price", "open_price",
        ]
        columns.extend(f"future_return_{horizon}d" for horizon in HORIZONS)
        columns.extend(f"future_excess_return_{horizon}d" for horizon in HORIZONS)
        columns.extend([
            "walk_forward_window_id", "train_start_date", "train_end_date",
            "label_maturity_cutoff", "feature_count", "target", "model_type",
            "prediction_timing", "evaluation_source",
        ])
        for column in columns:
            if column not in scored.columns:
                scored[column] = np.nan
        return scored[columns].copy()

    @staticmethod
    def _first_column(frame: pd.DataFrame, candidates: Iterable[str]) -> str | None:
        return next((column for column in candidates if column in frame.columns), None)

    @classmethod
    def _optional_column(
        cls, frame: pd.DataFrame, candidates: Iterable[str]
    ) -> pd.Series:
        column = cls._first_column(frame, candidates)
        return frame[column] if column else pd.Series(np.nan, index=frame.index)

    @staticmethod
    def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
        if column not in frame.columns:
            return pd.Series(np.nan, index=frame.index, dtype="float64")
        return pd.to_numeric(frame[column], errors="coerce")

    @staticmethod
    def _number(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if np.isfinite(number) else None

    @classmethod
    def _mean(cls, values: pd.Series | None) -> float | None:
        if values is None:
            return None
        numeric = pd.to_numeric(values, errors="coerce")
        value = numeric.mean()
        return None if pd.isna(value) else float(value)

    @classmethod
    def _median(cls, values: pd.Series | None) -> float | None:
        if values is None:
            return None
        numeric = pd.to_numeric(values, errors="coerce")
        value = numeric.median()
        return None if pd.isna(value) else float(value)

    @staticmethod
    def _positive_rate(values: pd.Series) -> float | None:
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.gt(0).mean())

    @staticmethod
    def _difference(left: float | None, right: float | None) -> float | None:
        return None if left is None or right is None else float(left - right)

    @staticmethod
    def _correlation(left: pd.Series, right: pd.Series) -> float | None:
        x = pd.to_numeric(left, errors="coerce")
        y = pd.to_numeric(right, errors="coerce")
        valid = x.notna() & y.notna()
        if int(valid.sum()) < 2 or x.loc[valid].nunique() < 2 or y.loc[valid].nunique() < 2:
            return None
        value = x.loc[valid].corr(y.loc[valid], method="spearman")
        return None if pd.isna(value) else float(value)

    @staticmethod
    def _mode(values: pd.Series | None) -> str | None:
        if values is None:
            return None
        valid = values.dropna().astype(str)
        if valid.empty:
            return None
        modes = valid.mode()
        return None if modes.empty else str(modes.iloc[0])

    @staticmethod
    def _max_negative_run(values: pd.Series) -> int:
        longest = current = 0
        for value in pd.to_numeric(values, errors="coerce"):
            if pd.notna(value) and value < 0:
                current += 1
                longest = max(longest, current)
            else:
                current = 0
        return longest

    @staticmethod
    def _max_drawdown_like(values: pd.Series) -> float | None:
        returns = pd.to_numeric(values, errors="coerce").dropna()
        if returns.empty:
            return None
        equity = 1.0 + returns.cumsum().to_numpy(dtype=float)
        running_max = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
        return float(np.min(equity / running_max - 1.0))

    def _round_trip_cost_rate(self) -> float:
        return 2.0 * (
            self.config.transaction_cost_bps + self.config.slippage_bps
        ) / 10000.0

    @staticmethod
    def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return json.loads(frame.to_json(orient="records", date_format="iso"))

    @staticmethod
    def _file_hash(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _code_version() -> str | None:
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

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        atomic_write_json(path, payload)
