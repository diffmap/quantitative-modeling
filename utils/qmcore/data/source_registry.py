"""Registry of free data sources.

Each source has a fetch function (HTTP -> raw files for bronze) and a parse function
(bronze snapshot directory -> silver tables).
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) qmcore-data/0.1"
TIMEOUT_SECONDS = 180

Files = dict[str, bytes]
Tables = dict[str, pd.DataFrame]


@dataclass(frozen=True)
class Source:
    name: str
    description: str
    fetch: Callable[[requests.Session], Files]
    parse: Callable[[Path], Tables]


def http_session() -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    retry = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _get(session: requests.Session, url: str) -> bytes:
    response = session.get(url, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.content


# FRED -----------------------------------------------------------------------

FRED_SERIES = {
    "treasury_cmt": [
        "DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3",
        "DGS5", "DGS7", "DGS10", "DGS20", "DGS30",
    ],
    "treasury_real": ["DFII5", "DFII7", "DFII10", "DFII20", "DFII30"],
    "breakeven": ["T5YIE", "T10YIE", "T5YIFR"],
    "policy_money": ["DFF", "SOFR", "DTB3"],
    "credit": ["BAMLC0A0CM", "BAMLC0A4CBBB", "BAMLH0A0HYM2", "DAAA", "DBAA"],
    "volatility": ["VIXCLS"],
    "macro": ["CPIAUCSL", "PCEPILFE", "INDPRO", "UNRATE", "PAYEMS", "USREC"],
    "macro_quarterly": ["GDPC1", "GDPPOT", "GDPCTPI", "FEDFUNDS", "PCEPI", "UNRATE", "NROU"],
}


def fetch_fred(session: requests.Session) -> Files:
    series = [s for group in FRED_SERIES.values() for s in group]
    return {
        f"{sid}.csv": _get(session, f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")
        for sid in series
    }


def parse_fred(snapshot: Path) -> Tables:
    group_of = {sid: group for group, sids in FRED_SERIES.items() for sid in sids}
    frames = []
    for path in sorted(snapshot.glob("*.csv")):
        raw = pd.read_csv(path, na_values=["."])
        sid = raw.columns[1]
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.to_datetime(raw.iloc[:, 0]),
                    "series_id": sid,
                    "group": group_of.get(sid, "other"),
                    "value": pd.to_numeric(raw[sid], errors="coerce"),
                }
            )
        )
    long = pd.concat(frames, ignore_index=True).dropna(subset=["value"])
    wide = long.pivot(index="date", columns="series_id", values="value").reset_index()
    return {"observations": long, "wide": wide}


# Federal Reserve GSW (Gurkaynak-Sack-Wright) yield curve ---------------------


def fetch_gsw(session: requests.Session) -> Files:
    url = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
    return {"feds200628.csv": _get(session, url)}


def parse_gsw(snapshot: Path) -> Tables:
    text = (snapshot / "feds200628.csv").read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("Date,"))
    frame = pd.read_csv(io.StringIO("\n".join(lines[header:])), na_values=["NA", ""])
    frame["Date"] = pd.to_datetime(frame["Date"])
    return {"gsw": frame.rename(columns={"Date": "date"}).sort_values("date")}


# U.S. Treasury par and real yield curves -------------------------------------

TREASURY_CURVES = {
    "par": ("daily_treasury_yield_curve", 1990),
    "real": ("daily_treasury_real_yield_curve", 2003),
}


def fetch_treasury(session: requests.Session) -> Files:
    files: Files = {}
    for label, (curve_type, first_year) in TREASURY_CURVES.items():
        for year in range(first_year, date.today().year + 1):
            url = (
                "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
                f"daily-treasury-rates.csv/{year}/all?type={curve_type}"
                f"&field_tdr_date_value={year}&page&_format=csv"
            )
            files[f"{label}_{year}.csv"] = _get(session, url)
    return files


def parse_treasury(snapshot: Path) -> Tables:
    tables: Tables = {}
    for label in TREASURY_CURVES:
        frames = [
            pd.read_csv(path)
            for path in sorted(snapshot.glob(f"{label}_*.csv"))
            if path.stat().st_size > 0
        ]
        frame = pd.concat([f for f in frames if not f.empty], ignore_index=True)
        frame["Date"] = pd.to_datetime(frame["Date"], format="%m/%d/%Y")
        frame = frame.rename(columns={"Date": "date"}).sort_values("date")
        tables[f"{label}_yields"] = frame.drop_duplicates("date", keep="last")
    return tables


# NY Fed SOFR and ACM term premium --------------------------------------------


def fetch_nyfed(session: requests.Session) -> Files:
    sofr_url = (
        "https://markets.newyorkfed.org/api/rates/secured/sofr/search.json"
        f"?startDate=2018-04-02&endDate={date.today().isoformat()}"
    )
    acm_url = (
        "https://www.newyorkfed.org/medialibrary/media/research/data_indicators/ACMTermPremium.xls"
    )
    return {"sofr.json": _get(session, sofr_url), "ACMTermPremium.xls": _get(session, acm_url)}


def parse_nyfed(snapshot: Path) -> Tables:
    rates = json.loads((snapshot / "sofr.json").read_text())["refRates"]
    sofr = pd.DataFrame(rates)
    numeric = [c for c in sofr.columns if c.startswith("percent") or c == "volumeInBillions"]
    sofr[numeric] = sofr[numeric].apply(pd.to_numeric, errors="coerce")
    sofr["effectiveDate"] = pd.to_datetime(sofr["effectiveDate"])
    sofr = sofr.rename(columns={"effectiveDate": "date"}).sort_values("date")

    sheets = pd.read_excel(snapshot / "ACMTermPremium.xls", sheet_name=None)
    acm = next(frame for frame in sheets.values() if "DATE" in map(str.upper, frame.columns))
    date_col = next(c for c in acm.columns if c.upper() == "DATE")
    acm[date_col] = pd.to_datetime(acm[date_col], format="mixed", dayfirst=True)
    acm = acm.rename(columns={date_col: "date"}).sort_values("date")
    return {"sofr": sofr, "acm_term_premium": acm}


# Ken French data library -----------------------------------------------------

KEN_FRENCH_FILES = [
    "F-F_Research_Data_Factors",
    "F-F_Research_Data_Factors_daily",
    "F-F_Research_Data_5_Factors_2x3",
    "F-F_Research_Data_5_Factors_2x3_daily",
    "F-F_Momentum_Factor",
    "F-F_Momentum_Factor_daily",
    "25_Portfolios_5x5",
    "49_Industry_Portfolios",
    "49_Industry_Portfolios_daily",
]


def fetch_ken_french(session: requests.Session) -> Files:
    base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
    return {f"{stem}.zip": _get(session, f"{base}/{stem}_CSV.zip") for stem in KEN_FRENCH_FILES}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _period_to_date(period: pd.Series) -> pd.Series:
    text = period.astype(str).str.strip()
    width = text.str.len().iloc[0]
    if width == 8:
        return pd.to_datetime(text, format="%Y%m%d")
    if width == 6:
        return pd.to_datetime(text, format="%Y%m") + pd.offsets.MonthEnd(0)
    return pd.to_datetime(text, format="%Y") + pd.offsets.YearEnd(0)


def split_french_csv(text: str) -> dict[str, pd.DataFrame]:
    """Split one Ken French CSV into its sections. A section header row starts with a comma."""
    sections: dict[str, pd.DataFrame] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(","):
            title = lines[i - 1].strip() if i > 0 else ""
            end = i + 1
            while end < len(lines) and re.match(r"^\s*\d", lines[end]):
                end += 1
            frame = pd.read_csv(io.StringIO("\n".join(lines[i:end])), skipinitialspace=True)
            frame = frame.rename(columns={frame.columns[0]: "period"})
            frame.columns = [str(c).strip() for c in frame.columns]
            values = frame.drop(columns="period").apply(pd.to_numeric, errors="coerce")
            values = values.mask(values.isin([-99.99, -999.0]))
            frame = pd.concat([frame[["period"]], values], axis=1)
            frame.insert(1, "date", _period_to_date(frame["period"]))
            name = _slug(title) or "main"
            while name in sections:
                name += "_x"
            sections[name] = frame
            i = end
            continue
        i += 1
    return sections


def parse_ken_french(snapshot: Path) -> Tables:
    tables: Tables = {}
    for path in sorted(snapshot.glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            inner = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
            text = archive.read(inner).decode("latin-1")
        for section, frame in split_french_csv(text).items():
            tables[f"{path.stem}__{section}"] = frame
    return tables


# Daily ETF prices (yfinance) -------------------------------------------------

ETF_TICKERS = [
    "SPY", "QQQ", "IWM", "EFA", "EEM",
    "TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "GLD",
    "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
]


def fetch_yfinance(session: requests.Session) -> Files:
    import yfinance as yf

    files: Files = {}
    for ticker in ETF_TICKERS:
        history = yf.Ticker(ticker).history(period="max", auto_adjust=False, actions=True)
        if history.empty:
            raise RuntimeError(f"yfinance returned no rows for {ticker}")
        files[f"{ticker}.csv"] = history.to_csv().encode()
    return files


def parse_yfinance(snapshot: Path) -> Tables:
    frames = []
    for path in sorted(snapshot.glob("*.csv")):
        frame = pd.read_csv(path)
        frame.columns = [_slug(c) for c in frame.columns]
        frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.tz_convert(None).dt.normalize()
        frame.insert(1, "ticker", path.stem)
        frames.append(frame)
    return {"etf_daily": pd.concat(frames, ignore_index=True)}


SOURCES: dict[str, Source] = {
    s.name: s
    for s in [
        Source("fred", "FRED rates, credit spreads, VIX, and macro series", fetch_fred, parse_fred),
        Source("gsw", "Federal Reserve GSW zero-coupon yield curve", fetch_gsw, parse_gsw),
        Source("treasury", "U.S. Treasury par and real yield curves", fetch_treasury, parse_treasury),
        Source("nyfed", "NY Fed SOFR and ACM term premium", fetch_nyfed, parse_nyfed),
        Source("ken_french", "Ken French factors and portfolios", fetch_ken_french, parse_ken_french),
        Source("yfinance", "Daily ETF prices for the cross-asset panel", fetch_yfinance, parse_yfinance),
    ]
}
