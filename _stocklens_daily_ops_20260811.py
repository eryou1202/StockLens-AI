from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.audit.universe_loader import (
    load_symbols_from_file,
    normalize_symbols,
)
from src.config.settings import load_settings
from src.data.provider_factory import create_market_data_provider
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

CONTEXT_CACHE = Path(
    os.environ["STOCKLENS_CONTEXT_CACHE"]
).resolve()


def normalize_dates(series):
    return pd.to_datetime(
        series,
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")


def resolve_date_column(frame):
    for name in (
        "as_of_date",
        "prediction_date",
        "signal_date",
    ):
        if name in frame.columns:
            return name

    raise RuntimeError("没有可识别的日期列")


def discover_context_symbols():

    source_file = (
        ROOT / "src/ml/ml_context_features.py"
    )

    if not source_file.exists():
        raise RuntimeError(
            f"找不到 Context feature 文件：{source_file}"
        )

    text = source_file.read_text(
        encoding="utf-8"
    )

    symbols = sorted(set(
        value.upper()
        for value in re.findall(
            r'(?<!\d)(\d{6}\.(?:SH|SZ))(?!\w)',
            text,
            flags=re.IGNORECASE,
        )
    ))

    if not symbols:
        raise RuntimeError(
            "没有发现 Context symbols"
        )

    return symbols


def update_context_cache():

    meta_path = Path(
        str(SOURCE) + ".meta.json"
    )

    meta = json.loads(
        meta_path.read_text(
            encoding="utf-8"
        )
    )

    settings = load_settings()

    target_dt = datetime.strptime(
        TARGET,
        "%Y-%m-%d",
    )

    lookback_days = int(
        meta["lookback_days"]
    )

    start_dt = (
        target_dt -
        timedelta(
            days=lookback_days + 30
        )
    )

    symbols = discover_context_symbols()

    CONTEXT_CACHE.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("========== CONTEXT CACHE UPDATE ==========")
    print("context_symbols =", symbols)
    print("context_count   =", len(symbols))
    print("context_start   =", start_dt.date().isoformat())
    print("context_end     =", TARGET)
    print()

    provider = create_market_data_provider(
        settings.market_provider,
        cache_dir=str(CONTEXT_CACHE),
        use_cache=True,
    )

    failures = []

    with provider.session():

        for index, symbol in enumerate(
            symbols,
            start=1,
        ):

            print(
                f"Context {index}/{len(symbols)} | {symbol}",
                flush=True,
            )

            bundle = provider.get_bars(
                symbol=symbol,
                start_time=start_dt,
                end_time=target_dt,
                frequency=settings.market_frequency,
                adjust_type=settings.market_adjust_type,
            )

            bars = bundle.sorted_bars()

            valid_dates = [
                pd.Timestamp(
                    bar.trade_time
                ).strftime("%Y-%m-%d")
                for bar in bars
                if bar.trade_time is not None
            ]

            latest = (
                max(valid_dates)
                if valid_dates
                else None
            )

            print(
                f"  rows={len(bars)} latest={latest}",
                flush=True,
            )

            if (
                len(bars) <= 0
                or latest != TARGET
            ):
                failures.append({
                    "symbol": symbol,
                    "rows": len(bars),
                    "latest": latest,
                })

    if failures:
        raise RuntimeError(
            f"Context 未完整更新到 {TARGET}: "
            f"{failures}"
        )

    cache_files = list(
        CONTEXT_CACHE.rglob("*.csv")
    )

    print(
        "context_cache_csv_count =",
        len(cache_files),
    )

    if not cache_files:
        raise RuntimeError(
            "Context Cache 为空"
        )


def build_dataset():

    if not SOURCE.exists():
        raise RuntimeError(
            f"Source Dataset 不存在：{SOURCE}"
        )

    meta_path = Path(
        str(SOURCE) + ".meta.json"
    )

    meta = json.loads(
        meta_path.read_text(
            encoding="utf-8"
        )
    )

    existing = pd.read_csv(
        SOURCE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    existing["as_of_date"] = normalize_dates(
        existing["as_of_date"]
    )

    source_max_date = (
        existing["as_of_date"].max()
    )

    if source_max_date != PREVIOUS:
        raise RuntimeError(
            f"Source Dataset latest="
            f"{source_max_date}, "
            f"expected={PREVIOUS}"
        )

    source_duplicates = int(
        existing.duplicated(
            ["as_of_date", "symbol"]
        ).sum()
    )

    if source_duplicates:
        raise RuntimeError(
            f"Source Dataset 重复键="
            f"{source_duplicates}"
        )

    symbols_file = Path(
        str(meta["symbols_file"])
    )

    if not symbols_file.is_absolute():
        symbols_file = (
            ROOT / symbols_file
        )

    if not symbols_file.exists():
        raise RuntimeError(
            f"symbols_file 不存在：{symbols_file}"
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
            int(value)
            for value in meta["horizons"]
        ],
        include_context_features=bool(
            meta["include_context_features"]
        ),
        output_path=str(OUTPUT),
    )

    settings = load_settings()

    builder = MLDatasetBuilder(
        settings,
        use_cache=True,
        cache_dir="data/ml/cache",
    )

    # Context 也强制 cache-first。
    builder.context_provider = (
        create_market_data_provider(
            settings.market_provider,
            cache_dir=str(CONTEXT_CACHE),
            use_cache=True,
        )
    )

    print()
    print("========== BUILD DAILY DATASET ==========")
    print("target_date      =", TARGET)
    print("stock_provider   = canonical cache")
    print("context_provider = context cache")
    print()

    samples = builder.build(
        request
    )

    new_rows = (
        MLDatasetStore()
        .to_frame(samples)
    )

    if new_rows.empty:
        raise RuntimeError(
            f"{TARGET} 没有生成样本"
        )

    new_rows["as_of_date"] = (
        normalize_dates(
            new_rows["as_of_date"]
        )
    )

    new_rows = new_rows.loc[
        new_rows[
            "as_of_date"
        ].eq(TARGET)
    ].copy()

    new_rows = new_rows.drop_duplicates(
        ["as_of_date", "symbol"],
        keep="last",
    )

    print(
        "new_rows_before_merge =",
        len(new_rows),
    )

    print(
        "new_symbols_before_merge =",
        new_rows["symbol"].nunique(),
    )

    if len(new_rows) != 500:
        raise RuntimeError(
            f"{TARGET} 应有500行，"
            f"实际={len(new_rows)}"
        )

    if new_rows["symbol"].nunique() != 500:
        raise RuntimeError(
            f"{TARGET} 股票数量不是500"
        )

    existing = existing.loc[
        ~existing[
            "as_of_date"
        ].eq(TARGET)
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
            f"最终 Dataset 重复键="
            f"{duplicate_count}"
        )

    combined_dates = normalize_dates(
        combined["as_of_date"]
    )

    final_max_date = (
        combined_dates.max()
    )

    if final_max_date != TARGET:
        raise RuntimeError(
            f"最终日期={final_max_date}，"
            f"expected={TARGET}"
        )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_csv = OUTPUT.with_name(
        OUTPUT.name + ".tmp"
    )

    combined.to_csv(
        temporary_csv,
        index=False,
        encoding="utf-8-sig",
    )

    os.replace(
        temporary_csv,
        OUTPUT,
    )

    output_meta = Path(
        str(OUTPUT) + ".meta.json"
    )

    temporary_meta = Path(
        str(output_meta) + ".tmp"
    )

    daily_meta = dict(meta)

    daily_meta.update({
        "build_mode":
            "daily_context_cache_v1",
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
        "context_cache_used":
            True,
    })

    temporary_meta.write_text(
        json.dumps(
            daily_meta,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    os.replace(
        temporary_meta,
        output_meta,
    )

    print()
    print("========== DATASET RESULT ==========")
    print("source_max_date =", source_max_date)
    print("new_rows        =", len(new_rows))
    print(
        "new_symbols     =",
        new_rows["symbol"].nunique(),
    )
    print("final_rows      =", len(combined))
    print("final_max_date  =", final_max_date)
    print("duplicate_keys  =", duplicate_count)

    if "label_status" in new_rows.columns:
        print(
            "label_status    =",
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

    if history_path.exists():

        history = pd.read_csv(
            history_path,
            encoding="utf-8-sig",
            low_memory=False,
        )

        column = resolve_date_column(
            history
        )

        history_dates = normalize_dates(
            history[column]
        )

        history_target_rows = int(
            history_dates.eq(TARGET).sum()
        )

    if latest_path.exists():

        latest = pd.read_csv(
            latest_path,
            encoding="utf-8-sig",
            low_memory=False,
        )

        column = resolve_date_column(
            latest
        )

        latest_dates = normalize_dates(
            latest[column]
        )

        if latest_dates.notna().any():
            latest_date = (
                latest_dates.max()
            )

    print(json.dumps({
        "history_target_rows":
            history_target_rows,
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

    latest_column = (
        resolve_date_column(latest)
    )

    history_column = (
        resolve_date_column(history)
    )

    latest_dates = normalize_dates(
        latest[latest_column]
    )

    history_dates = normalize_dates(
        history[history_column]
    )

    history_target_rows = int(
        history_dates.eq(TARGET).sum()
    )

    latest_duplicates = int(
        latest.duplicated(
            [latest_column, "symbol"]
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
        target_dataset["symbol"].nunique(),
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

    if (
        target_dataset["symbol"].nunique()
        != 500
    ):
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
            "Shadow history 没有目标日期记录"
        )

    if latest_duplicates:
        raise RuntimeError(
            "Shadow latest 存在重复键"
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=(
            "context",
            "build",
            "shadow-state",
            "validate",
        ),
    )

    args = parser.parse_args()

    if args.mode == "context":
        update_context_cache()

    elif args.mode == "build":
        build_dataset()

    elif args.mode == "shadow-state":
        shadow_state()

    elif args.mode == "validate":
        validate()


if __name__ == "__main__":
    main()
