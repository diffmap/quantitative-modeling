"""Bronze and silver storage layout.

bronze/<source>/retrieved_at=<UTC timestamp>/<raw files>   (append-only raw downloads)
silver/<source>/<table>.parquet                            (rebuilt from the latest bronze snapshot)
"""

from __future__ import annotations

import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DEFAULT_ROOT = "~/FinData/QuantModeling"


def data_root() -> Path:
    return Path(os.environ.get("QM_DATA_ROOT", DEFAULT_ROOT)).expanduser()


def bronze_dir(source: str, root: Path | None = None) -> Path:
    return (root or data_root()) / "bronze" / source


def silver_dir(source: str, root: Path | None = None) -> Path:
    return (root or data_root()) / "silver" / source


def write_bronze_snapshot(source: str, files: dict[str, bytes], root: Path | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    final = bronze_dir(source, root) / f"retrieved_at={stamp}"
    staging = final.with_name(final.name + ".partial")
    staging.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        (staging / name).write_bytes(payload)
    staging.rename(final)
    return final


def latest_bronze_snapshot(source: str, root: Path | None = None) -> Path:
    snapshots = sorted(
        p for p in bronze_dir(source, root).glob("retrieved_at=*") if not p.name.endswith(".partial")
    )
    if not snapshots:
        raise FileNotFoundError(f"No bronze snapshot for source '{source}'. Run ingest first.")
    return snapshots[-1]


def write_silver_tables(
    source: str, tables: dict[str, pd.DataFrame], root: Path | None = None
) -> Path:
    final = silver_dir(source, root)
    staging = final.with_name(final.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for name, frame in tables.items():
        frame.to_parquet(staging / f"{name}.parquet", index=False)
    shutil.rmtree(final, ignore_errors=True)
    staging.rename(final)
    return final
