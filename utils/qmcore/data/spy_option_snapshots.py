"""Reduce the 1-minute SPY option files (one parquet per expiry) to two silver products.

1. eod_snapshot/expiry=<YYYYMMDD>.parquet: one quote per (date, strike, right) at the
   snapshot minute, with the daily volume summed over all minutes.
2. underlying_1min.parquet: the SPY price for each minute, merged across all expiry files.
"""

from __future__ import annotations

from datetime import time
from pathlib import Path

import polars as pl

DEFAULT_INPUT = Path("~/FinData/Options data/SPY Data").expanduser()
STRIKE_SCALE = 1000.0

QUOTE_COLUMNS = [
    "bid_quote", "ask_quote", "bid_size", "ask_size",
    "implied_vol", "iv_error", "delta", "theta", "vega", "rho",
    "underlying_price",
]


def _normalized_scan(path: Path) -> pl.LazyFrame:
    """33 source files store volume and count as text, and 2 files have no date column."""
    return pl.scan_parquet(path).with_columns(
        pl.col("timestamp").dt.date().alias("date"),
        pl.col("volume").cast(pl.Float64, strict=False),
        pl.col("count").cast(pl.Float64, strict=False),
    )


def reduce_expiry_file(path: Path, snapshot: time) -> tuple[pl.DataFrame, pl.DataFrame]:
    frame = _normalized_scan(path)
    keys = ["date", "expiration", "strike", "right"]

    quotes = (
        frame.filter(pl.col("timestamp").dt.time() == snapshot)
        .select(keys + ["timestamp"] + QUOTE_COLUMNS)
    )
    daily_volume = frame.group_by(keys).agg(
        pl.col("volume").fill_null(0).sum().cast(pl.Int64).alias("daily_volume"),
        pl.col("count").fill_null(0).sum().cast(pl.Int64).alias("daily_trade_count"),
    )
    eod = (
        quotes.join(daily_volume, on=keys, how="left")
        .with_columns(
            pl.col("expiration").cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d"),
            (pl.col("strike") / STRIKE_SCALE).alias("strike"),
        )
        .sort(["date", "right", "strike"])
        .collect()
    )
    underlying = (
        frame.filter(pl.col("underlying_price") > 0)
        .group_by("timestamp")
        .agg(pl.col("underlying_price").median())
        .collect()
    )
    return eod, underlying


def reduce_spy_options(
    input_dir: Path,
    output_dir: Path,
    snapshot: time = time(15, 45),
    limit: int | None = None,
    force: bool = False,
) -> dict[str, int]:
    eod_dir = output_dir / "eod_snapshot"
    minute_dir = output_dir / "underlying_parts"
    eod_dir.mkdir(parents=True, exist_ok=True)
    minute_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob("SPY_*_data.parquet"))[:limit]
    processed = skipped = 0
    for path in files:
        expiry = path.stem.split("_")[1]
        eod_path = eod_dir / f"expiry={expiry}.parquet"
        minute_path = minute_dir / f"expiry={expiry}.parquet"
        is_current = (
            eod_path.exists()
            and minute_path.exists()
            and eod_path.stat().st_mtime >= path.stat().st_mtime
        )
        if is_current and not force:
            skipped += 1
            continue
        eod, underlying = reduce_expiry_file(path, snapshot)
        eod.write_parquet(eod_path)
        underlying.write_parquet(minute_path)
        processed += 1
        print(f"{path.name}: {eod.height} snapshot rows, {underlying.height} minutes", flush=True)

    minutes = (
        pl.scan_parquet(minute_dir / "*.parquet")
        .group_by("timestamp")
        .agg(pl.col("underlying_price").median())
        .sort("timestamp")
        .collect()
    )
    minutes.write_parquet(output_dir / "underlying_1min.parquet")
    return {"processed": processed, "skipped": skipped, "minutes": minutes.height}
