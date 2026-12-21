"""Command line entry point: python -m qmcore.data <command>."""

from __future__ import annotations

import argparse
from datetime import time
from pathlib import Path

from qmcore.data.source_registry import SOURCES, http_session
from qmcore.data.spy_option_snapshots import DEFAULT_INPUT, reduce_spy_options
from qmcore.data.storage_layers import (
    data_root,
    latest_bronze_snapshot,
    silver_dir,
    write_bronze_snapshot,
    write_silver_tables,
)


def ingest(names: list[str]) -> None:
    session = http_session()
    for name in names:
        print(f"[ingest] {name}: {SOURCES[name].description}", flush=True)
        files = SOURCES[name].fetch(session)
        snapshot = write_bronze_snapshot(name, files)
        print(f"[ingest] {name}: {len(files)} files -> {snapshot}", flush=True)


def transform(names: list[str]) -> None:
    for name in names:
        snapshot = latest_bronze_snapshot(name)
        tables = SOURCES[name].parse(snapshot)
        target = write_silver_tables(name, tables)
        for table, frame in tables.items():
            print(f"[transform] {name}.{table}: {len(frame)} rows x {frame.shape[1]} cols")
        print(f"[transform] {name} -> {target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m qmcore.data")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list", help="List the registered sources and the data root.")
    for command in ("ingest", "transform", "update"):
        sub = commands.add_parser(command)
        sub.add_argument("sources", nargs="*", choices=list(SOURCES), default=list(SOURCES))

    spy = commands.add_parser("spy-options", help="Reduce the SPY 1-minute option files.")
    spy.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    spy.add_argument("--snapshot", default="15:45", help="Snapshot minute as HH:MM.")
    spy.add_argument("--limit", type=int, default=None, help="Process only the first N files.")
    spy.add_argument("--force", action="store_true", help="Rebuild files that are current.")

    args = parser.parse_args()
    if args.command == "list":
        print(f"data root: {data_root()}")
        for source in SOURCES.values():
            print(f"  {source.name:<12} {source.description}")
    elif args.command == "ingest":
        ingest(args.sources)
    elif args.command == "transform":
        transform(args.sources)
    elif args.command == "update":
        ingest(args.sources)
        transform(args.sources)
    elif args.command == "spy-options":
        hour, minute = map(int, args.snapshot.split(":"))
        summary = reduce_spy_options(
            args.input, silver_dir("spy_options"), time(hour, minute), args.limit, args.force
        )
        print(f"[spy-options] {summary}")


if __name__ == "__main__":
    main()
