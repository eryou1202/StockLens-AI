from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.audit.universe_loader import (
    load_symbols_from_file,
    normalize_symbols,
)
from src.config.settings import load_settings
from src.ml.ml_dataset_builder import MLDatasetBuilder
from src.ml.ml_dataset_store import MLDatasetStore
from src.ml.ml_schema import MLDatasetRequest


TARGET = os.environ["STOCKLENS_TARGET_DATE"]
PREVIOUS = os.environ["STOCKLENS_PREVIOUS_DATE"]

SOURCE = Path(
    os.environ["STOCKLENS_SOURCE_DATASET"]
).resolve()

OUTPUT = Path(
    os.environ["STOCKLENS_OUTPUT_DATASET"]
).resolve()

SHADOW_ROOT = Path(
    os.environ["STOCKLENS_SHADOW_DIR"]
).resolve()


def normalize_dates(series):
    return pd.to_datetime(
        series,
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")


def resolve_date_column(frame):
    for col in (
        "as_of_date",
        "prediction_date",
        "signal_date",
    ):
        if col in frame.columns:
            return col

    raise RuntimeError("没有可识别的日期列")


def build():
    meta_path = Path(str(SOURCE) + ".meta.json")

    if not SOURCE.exists():
        raise RuntimeError(
            f"Source Dataset 不存在：{SOURCE}"
        )

    if not meta_path.exists():
        raise RuntimeError(
            f"Metadata 不存在：{meta_path}"
        )

    existing = pd.read_csv(
        SOURCE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    existing["as_of_date"] = normalize_dates(
        existing["as_of_date"]
    )

    source_max_date = existing["as_of_date"].max()

    if source_max_date != PREVIOUS:
        raise RuntimeError(
            f"上一版 Dataset 最新日期为 "
            f"{source_max_date}，不是 {PREVIOUS}"
        )

    if existing.duplicated(
        ["as_of_date", "symbol"]
    ).any():
        raise RuntimeError(
            "上一版 Dataset 存在重复键"
        )

    meta = json.loads(
        meta_path.read_text(
            encoding="utf-8"
        )
    )

    symbols_file = Path(
        str(meta["symbols_file"])
    )

    if not symbols_file.is_absolute():
        symbols_file = (
            PROJECT_ROOT / symbols_file
        )

    symbols = normalize_symbols(
        load_symbols_from_file(
            str(symbols_file)
        )
    )

    target_dt = datetime.strptime(
        TARGET,
        "%Y-%m-%d",
    )

    request = MLDatasetRequest(
        start_date=target_dt,
        end_date=target_dt,
        symbols=symbols,
        max_symbols=None,
        lookback_days=int(
            meta["lookback_days"]
        ),
        sample_interval_days=int(
            meta["sample_interval_days"]
        ),
        horizons=[
            int(x)
            for x in meta["horizons"]
        ],
        include_context_features=bool(
            meta["include_context_features"]
        ),
        output_path=str(OUTPUT),
    )

    samples = MLDatasetBuilder(
        load_settings(),
        use_cache=True,
    ).build(request)

    new_rows = MLDatasetStore().to_frame(
        samples
    )

    if new_rows.empty:
        raise RuntimeError(
            f"{TARGET} 没有生成任何样本"
        )

    new_rows["as_of_date"] = normalize_dates(
        new_rows["as_of_date"]
    )

    new_rows = new_rows.loc[
        new_rows["as_of_date"].eq(TARGET)
    ].copy()

    new_rows = new_rows.drop_duplicates(
        ["as_of_date", "symbol"],
        keep="last",
    )

    if len(new_rows) != 500:
        raise RuntimeError(
            f"{TARGET} 应有500行，"
            f"实际为 {len(new_rows)}"
        )

    if new_rows["symbol"].nunique() != 500:
        raise RuntimeError(
            f"{TARGET} 股票数量不是500"
        )

    existing = existing.loc[
        ~existing["as_of_date"].eq(TARGET)
    ].copy()

    combined = pd.concat(
        [existing, new_rows],
        ignore_index=True,
        sort=False,
    )

    combined = combined.sort_values(
        ["as_of_date", "symbol"],
        kind="stable",
    ).reset_index(drop=True)

    duplicate_count = int(
        combined.duplicated(
            ["as_of_date", "symbol"]
        ).sum()
    )

    if duplicate_count:
        raise RuntimeError(
            f"最终 Dataset 重复键："
            f"{duplicate_count}"
        )

    combined_dates = normalize_dates(
        combined["as_of_date"]
    )

    final_max_date = combined_dates.max()

    if final_max_date != TARGET:
        raise RuntimeError(
            f"最终 Dataset 日期为 "
            f"{final_max_date}，不是 {TARGET}"
        )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_output = OUTPUT.with_name(
        OUTPUT.name + ".tmp"
    )

    combined.to_csv(
        temp_output,
        index=False,
        encoding="utf-8-sig",
    )

    os.replace(
        temp_output,
        OUTPUT,
    )

    output_meta = Path(
        str(OUTPUT) + ".meta.json"
    )

    temp_meta = Path(
        str(output_meta) + ".tmp"
    )

    daily_meta = dict(meta)

    daily_meta.update({
        "build_mode":
            "daily_cache_backed_isolated_refresh",
        "last_build_time":
            datetime.now(
                timezone.utc
            ).isoformat(),
        "min_as_of_date":
            combined_dates.min(),
        "max_as_of_date":
            final_max_date,
        "daily_new_row_count":
            int(len(new_rows)),
        "daily_new_symbol_count":
            int(new_rows["symbol"].nunique()),
        "source_dataset":
            str(SOURCE),
        "target_date":
            TARGET,
    })

    temp_meta.write_text(
        json.dumps(
            daily_meta,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    os.replace(
        temp_meta,
        output_meta,
    )

    print("source_dataset   =", SOURCE)
    print("source_max_date  =", source_max_date)
    print("output_dataset   =", OUTPUT)
    print("new_rows         =", len(new_rows))
    print(
        "new_symbols      =",
        new_rows["symbol"].nunique(),
    )
    print("final_rows       =", len(combined))
    print("final_max_date   =", final_max_date)
    print("duplicate_keys   =", duplicate_count)

    if "label_status" in new_rows.columns:
        print(
            "new_label_status =",
            new_rows["label_status"]
            .value_counts(
                dropna=False
            )
            .to_dict(),
        )


def shadow_state():
    history_path = (
        SHADOW_ROOT /
        "ml_shadow_history.csv"
    )

    latest_path = (
        SHADOW_ROOT /
        "ml_shadow_latest.csv"
    )

    history_target_rows = 0
    latest_date = None
    history_max_date = None

    if history_path.exists():
        history = pd.read_csv(
            history_path,
            encoding="utf-8-sig",
            low_memory=False,
        )

        col = resolve_date_column(
            history
        )

        dates = normalize_dates(
            history[col]
        )

        history_target_rows = int(
            dates.eq(TARGET).sum()
        )

        if dates.notna().any():
            history_max_date = dates.max()

    if latest_path.exists():
        latest = pd.read_csv(
            latest_path,
            encoding="utf-8-sig",
            low_memory=False,
        )

        col = resolve_date_column(
            latest
        )

        dates = normalize_dates(
            latest[col]
        )

        if dates.notna().any():
            latest_date = dates.max()

    print(json.dumps({
        "history_target_rows":
            history_target_rows,
        "history_max_date":
            history_max_date,
        "latest_date":
            latest_date,
    }))


def validate():
    dataset = pd.read_csv(
        OUTPUT,
        encoding="utf-8-sig",
        low_memory=False,
    )

    dataset_dates = normalize_dates(
        dataset["as_of_date"]
    )

    target_dataset = dataset.loc[
        dataset_dates.eq(TARGET)
    ]

    dataset_duplicates = int(
        dataset.duplicated(
            ["as_of_date", "symbol"]
        ).sum()
    )

    latest = pd.read_csv(
        SHADOW_ROOT /
        "ml_shadow_latest.csv",
        encoding="utf-8-sig",
        low_memory=False,
    )

    history = pd.read_csv(
        SHADOW_ROOT /
        "ml_shadow_history.csv",
        encoding="utf-8-sig",
        low_memory=False,
    )

    latest_col = resolve_date_column(
        latest
    )

    history_col = resolve_date_column(
        history
    )

    latest_dates = normalize_dates(
        latest[latest_col]
    )

    history_dates = normalize_dates(
        history[history_col]
    )

    history_target_rows = int(
        history_dates.eq(TARGET).sum()
    )

    latest_duplicates = int(
        latest.duplicated(
            [latest_col, "symbol"]
        ).sum()
    )

    print(
        "dataset_max_date         =",
        dataset_dates.max(),
    )
    print(
        "dataset_target_rows      =",
        len(target_dataset),
    )
    print(
        "dataset_target_symbols   =",
        target_dataset[
            "symbol"
        ].nunique(),
    )
    print(
        "dataset_duplicates       =",
        dataset_duplicates,
    )

    print(
        "shadow_latest_date       =",
        latest_dates.max(),
    )
    print(
        "shadow_latest_rows       =",
        len(latest),
    )
    print(
        "shadow_latest_symbols    =",
        latest["symbol"].nunique(),
    )
    print(
        "shadow_latest_duplicates =",
        latest_duplicates,
    )

    print(
        "history_max_date         =",
        history_dates.max(),
    )
    print(
        "history_target_rows      =",
        history_target_rows,
    )

    if dataset_dates.max() != TARGET:
        raise RuntimeError(
            "Dataset 最新日期错误"
        )

    if len(target_dataset) != 500:
        raise RuntimeError(
            "Dataset 目标日期不是500行"
        )

    if target_dataset["symbol"].nunique() != 500:
        raise RuntimeError(
            "Dataset 目标股票数不是500"
        )

    if dataset_duplicates:
        raise RuntimeError(
            "Dataset 存在重复键"
        )

    if latest_dates.max() != TARGET:
        raise RuntimeError(
            "Shadow latest 日期错误"
        )

    if history_dates.max() != TARGET:
        raise RuntimeError(
            "Shadow history 日期错误"
        )

    if history_target_rows <= 0:
        raise RuntimeError(
            "Shadow history 没有目标日期"
        )

    if latest_duplicates:
        raise RuntimeError(
            "Shadow latest 存在重复键"
        )

    outcomes_path = (
        SHADOW_ROOT /
        "ml_shadow_outcomes.csv"
    )

    if outcomes_path.exists():
        outcomes = pd.read_csv(
            outcomes_path,
            encoding="utf-8-sig",
            low_memory=False,
        )

        try:
            outcome_col = (
                resolve_date_column(
                    outcomes
                )
            )
        except RuntimeError:
            outcome_col = None

        if outcome_col:
            outcome_dates = (
                normalize_dates(
                    outcomes[outcome_col]
                )
            )

            target_outcomes = (
                outcomes.loc[
                    outcome_dates.eq(
                        TARGET
                    )
                ]
            )

            print(
                "outcome_target_rows      =",
                len(target_outcomes),
            )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=(
            "build",
            "shadow-state",
            "validate",
        ),
    )

    args = parser.parse_args()

    if args.mode == "build":
        build()
    elif args.mode == "shadow-state":
        shadow_state()
    elif args.mode == "validate":
        validate()


if __name__ == "__main__":
    main()
