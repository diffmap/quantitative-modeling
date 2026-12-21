from datetime import datetime, time

import numpy as np
import pandas as pd
import polars as pl
import pytest

from qmcore.data.source_registry import parse_fred, parse_gsw, parse_treasury, split_french_csv
from qmcore.data.spy_option_snapshots import reduce_spy_options
from qmcore.data.storage_layers import latest_bronze_snapshot, write_bronze_snapshot, write_silver_tables

FRENCH_TEXT = """This file was created using the 202609 CRSP database.

,Mkt-RF,SMB,HML,RF
192607,   2.89,  -2.42,  -2.75,   0.22
192608,   2.64, -99.99,   4.13,   0.25

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
1927,  29.47,  -2.04,  -4.54,   3.12

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""


def test_french_csv_splits_sections_and_marks_missing_values():
    sections = split_french_csv(FRENCH_TEXT)

    assert list(sections) == ["main", "annual_factors_january_december"]
    monthly = sections["main"]
    assert list(monthly.columns) == ["period", "date", "Mkt-RF", "SMB", "HML", "RF"]
    assert monthly["date"].tolist() == [pd.Timestamp("1926-07-31"), pd.Timestamp("1926-08-31")]
    assert monthly["Mkt-RF"].tolist() == [2.89, 2.64]
    assert np.isnan(monthly["SMB"].iloc[1])
    annual = sections["annual_factors_january_december"]
    assert annual["date"].tolist() == [pd.Timestamp("1927-12-31")]
    assert annual["RF"].tolist() == [3.12]


def test_gsw_parser_skips_the_preamble(tmp_path):
    (tmp_path / "feds200628.csv").write_text(
        '"Note: staff research product."\n\nSeries,Compounding\nZero,Cont\n\n'
        "Date,BETA0,SVENY01\n1961-06-14,3.9,NA\n1961-06-15,3.8,2.9\n"
    )

    gsw = parse_gsw(tmp_path)["gsw"]

    assert gsw["date"].tolist() == [pd.Timestamp("1961-06-14"), pd.Timestamp("1961-06-15")]
    assert gsw["BETA0"].tolist() == [3.9, 3.8]
    assert np.isnan(gsw["SVENY01"].iloc[0])


def test_fred_parser_drops_dot_values_and_builds_wide_table(tmp_path):
    (tmp_path / "DGS10.csv").write_text("observation_date,DGS10\n2024-01-01,.\n2024-01-02,3.95\n")
    (tmp_path / "VIXCLS.csv").write_text("observation_date,VIXCLS\n2024-01-02,13.2\n")

    tables = parse_fred(tmp_path)

    long = tables["observations"]
    assert sorted(zip(long["series_id"], long["value"])) == [("DGS10", 3.95), ("VIXCLS", 13.2)]
    assert set(long["group"]) == {"treasury_cmt", "volatility"}
    wide = tables["wide"]
    assert wide.loc[0, "date"] == pd.Timestamp("2024-01-02")
    assert (wide.loc[0, "DGS10"], wide.loc[0, "VIXCLS"]) == (3.95, 13.2)


def test_treasury_parser_unions_columns_across_years(tmp_path):
    (tmp_path / "par_2021.csv").write_text('Date,"1 Mo","10 Yr"\n12/31/2021,0.06,1.52\n')
    (tmp_path / "par_2022.csv").write_text(
        'Date,"1 Mo","4 Mo","10 Yr"\n01/03/2022,0.05,0.12,1.63\n'
    )
    (tmp_path / "real_2022.csv").write_text('Date,"5 YR"\n01/03/2022,-1.40\n')

    tables = parse_treasury(tmp_path)

    par = tables["par_yields"]
    assert par["date"].tolist() == [pd.Timestamp("2021-12-31"), pd.Timestamp("2022-01-03")]
    assert par["10 Yr"].tolist() == [1.52, 1.63]
    assert np.isnan(par["4 Mo"].iloc[0])
    assert tables["real_yields"]["5 YR"].tolist() == [-1.40]


def test_latest_bronze_snapshot_ignores_partial_downloads(tmp_path):
    first = write_bronze_snapshot("demo", {"a.csv": b"1"}, root=tmp_path)
    (tmp_path / "bronze" / "demo" / "retrieved_at=9999-12-31T00-00-00Z.partial").mkdir()

    assert latest_bronze_snapshot("demo", root=tmp_path) == first
    assert (first / "a.csv").read_bytes() == b"1"


def test_silver_write_replaces_previous_tables(tmp_path):
    write_silver_tables("demo", {"old": pd.DataFrame({"x": [1]})}, root=tmp_path)
    target = write_silver_tables("demo", {"new": pd.DataFrame({"x": [2]})}, root=tmp_path)

    assert sorted(p.name for p in target.iterdir()) == ["new.parquet"]
    assert pd.read_parquet(target / "new.parquet")["x"].tolist() == [2]


def _minute_rows(ts: datetime, strike: int, right: str, bid: float, volume, underlying: float):
    return {
        "expiration": 20250110, "strike": strike, "right": right, "timestamp": ts,
        "volume": volume, "count": None if volume is None else 1,
        "bid_quote": bid, "ask_quote": bid + 0.1, "bid_size": 1, "ask_size": 1,
        "implied_vol": 0.2, "iv_error": 0.0, "delta": 0.5, "theta": -0.1, "vega": 0.3,
        "rho": 0.01, "underlying_price": underlying, "date": ts.date(),
    }


def test_spy_reduction_keeps_the_snapshot_minute_and_sums_daily_volume(tmp_path):
    day = datetime(2025, 1, 2)
    rows = [
        _minute_rows(day.replace(hour=9, minute=30), 590000, "C", 5.0, 10, 590.0),
        _minute_rows(day.replace(hour=15, minute=45), 590000, "C", 6.0, 3, 591.0),
        _minute_rows(day.replace(hour=15, minute=45), 590000, "P", 4.0, None, 591.0),
    ]
    source = tmp_path / "input"
    source.mkdir()
    pl.DataFrame(rows).write_parquet(source / "SPY_20250110_data.parquet")
    output = tmp_path / "out"

    summary = reduce_spy_options(source, output, snapshot=time(15, 45))
    rerun = reduce_spy_options(source, output, snapshot=time(15, 45))

    assert summary == {"processed": 1, "skipped": 0, "minutes": 2}
    assert rerun["skipped"] == 1
    eod = pl.read_parquet(output / "eod_snapshot" / "expiry=20250110.parquet")
    assert eod.select("right", "strike", "bid_quote", "daily_volume").rows() == [
        ("C", 590.0, 6.0, 13),
        ("P", 590.0, 4.0, 0),
    ]
    assert eod["expiration"].to_list() == [datetime(2025, 1, 10).date()] * 2
    minutes = pl.read_parquet(output / "underlying_1min.parquet")
    assert minutes["underlying_price"].to_list() == [590.0, 591.0]


@pytest.mark.network
def test_gsw_source_downloads_and_parses(tmp_path):
    from qmcore.data.source_registry import SOURCES, http_session

    files = SOURCES["gsw"].fetch(http_session())
    snapshot = write_bronze_snapshot("gsw", files, root=tmp_path)
    gsw = SOURCES["gsw"].parse(snapshot)["gsw"]

    assert gsw["date"].min() == pd.Timestamp("1961-06-14")
    assert {"SVENY01", "SVENY10", "BETA0", "TAU1"} <= set(gsw.columns)
