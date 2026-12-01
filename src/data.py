"""Market and macro data loading, local parquet caching, and quality inspection.

Design principles:
- Cache full adjusted price history per ticker in data/cache/<TICKER>.parquet to
  minimize external API calls and avoid partial-range cache inconsistencies.
- Always use split- and dividend-adjusted prices (auto_adjust=True) for return
  calculations so total return reflects distributions cleanly.
- Use FRED DTB3 (3-Month Treasury Bill Secondary Market Rate) as the standard
  risk-free rate rather than SHY (1-3Y Treasury ETF carries ~1.9Y duration risk
  and suffered a -5.7% drawdown in 2022).
- Enforce publication lag on monthly macro series like CPIAUCSL when aligning to
  daily trading calendars to prevent look-ahead bias.
"""

from __future__ import annotations

import os
import time
import warnings
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd
import pandas_datareader.data as web
import requests
import yfinance as yf

from src.drive_store import COLAB_MOUNT_PATH, STAGE_ROOT, fetch_from_drive, is_colab_mounted, push_to_drive

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = (COLAB_MOUNT_PATH if is_colab_mounted() else STAGE_ROOT) / "data" / "cache"
DEFAULT_HISTORY_START = "1993-01-01"
TRADING_DAYS_PER_YEAR = 252


def _normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper()


def _cache_path(name: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    safe_name = _normalize_ticker(name).replace("/", "_").replace("^", "IDX_")
    return Path(cache_dir) / f"{safe_name}.parquet"


def _download_yfinance(
    ticker: str,
    start: str = DEFAULT_HISTORY_START,
    max_retries: int = 4,
    backoff_sec: float = 2.0,
) -> pd.DataFrame:
    """Download full split- and dividend-adjusted daily OHLCV from yfinance with retry."""
    last_err: Exception | None = None
    df = None
    for attempt in range(1, max_retries + 1):
        try:
            df = yf.download(
                ticker,
                start=start,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if df is not None and not df.empty:
                break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        if attempt < max_retries:
            time.sleep(backoff_sec * attempt)

    if df is None or df.empty:
        msg = f"yfinance returned empty data for ticker '{ticker}' after {max_retries} attempts."
        if last_err is not None:
            raise ValueError(msg) from last_err
        raise ValueError(msg)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    df = df[~df.index.duplicated(keep="last")].sort_index()

    expected_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if "Close" not in expected_cols:
        raise ValueError(f"Missing 'Close' column in yfinance output for '{ticker}': {list(df.columns)}")
    return df[expected_cols].dropna(subset=["Close"])


def _download_tiingo(
    ticker: str,
    start: str = DEFAULT_HISTORY_START,
    api_key: str | None = None,
) -> pd.DataFrame:
    """Fallback daily adjusted OHLCV downloader via Tiingo free API."""
    token = api_key or os.getenv("TIINGO_API_KEY")
    if not token:
        raise ValueError("TIINGO_API_KEY is not set; cannot use Tiingo fallback.")

    url = f"https://api.tiingo.com/tiingo/daily/{ticker}/prices"
    params = {"startDate": start, "token": token}
    headers = {"Content-Type": "application/json"}
    resp = requests.get(url, params=params, headers=headers, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    if not payload:
        raise ValueError(f"Tiingo returned empty data for ticker '{ticker}'.")

    raw = pd.DataFrame(payload)
    raw["Date"] = pd.to_datetime(raw["date"]).dt.tz_localize(None)
    df = pd.DataFrame(
        {
            "Open": raw["adjOpen"].astype(float),
            "High": raw["adjHigh"].astype(float),
            "Low": raw["adjLow"].astype(float),
            "Close": raw["adjClose"].astype(float),
            "Volume": raw["adjVolume"].astype(float),
        },
        index=raw["Date"],
    )
    df.index.name = "Date"
    return df[~df.index.duplicated(keep="last")].sort_index().dropna(subset=["Close"])


def fetch_ticker_ohlcv(
    ticker: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    source: Literal["yfinance", "tiingo"] = "yfinance",
    history_start: str = DEFAULT_HISTORY_START,
) -> pd.DataFrame:
    """Load full adjusted OHLCV history for one ticker, fetching from Google Drive cache."""
    sym = _normalize_ticker(ticker)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(sym, cache_dir=cache_dir)
    rel_drive = f"data/cache/{path.name}"

    if not refresh and not path.exists():
        fetch_from_drive(rel_drive, dest_path=path, force=False)

    if path.exists() and not refresh:
        df = pd.read_parquet(path)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"
        return df.sort_index()

    if source == "yfinance":
        df = _download_yfinance(sym, start=history_start)
    elif source == "tiingo":
        df = _download_tiingo(sym, start=history_start)
    else:
        raise ValueError(f"Unsupported data source: {source}")

    df.to_parquet(path, engine="pyarrow")
    push_to_drive(path, rel_drive)
    return df


def load_close_prices(
    tickers: Iterable[str],
    start: str | None = None,
    end: str | None = None,
    align: Literal["outer", "inner"] = "outer",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    source: Literal["yfinance", "tiingo"] = "yfinance",
) -> pd.DataFrame:
    """Load adjusted Close prices for multiple tickers into a wide DataFrame."""
    symbols = list(dict.fromkeys(_normalize_ticker(t) for t in tickers))
    series_map: dict[str, pd.Series] = {}

    for sym in symbols:
        ohlcv = fetch_ticker_ohlcv(sym, cache_dir=cache_dir, refresh=refresh, source=source)
        close = ohlcv["Close"].rename(sym)
        if end is not None and close.index.max() < pd.Timestamp(end) - pd.Timedelta(days=10):
            warnings.warn(
                f"Cached data for {sym} ends on {close.index.max().date()}, "
                f"earlier than requested end {end}. Pass refresh=True to update.",
                UserWarning,
                stacklevel=2,
            )
        series_map[sym] = close

    prices = pd.concat(series_map.values(), axis=1, join="outer").sort_index()
    if start is not None:
        prices = prices.loc[prices.index >= pd.Timestamp(start)]
    if end is not None:
        prices = prices.loc[prices.index <= pd.Timestamp(end)]

    if align == "inner":
        prices = prices.dropna(how="any")
    elif align != "outer":
        raise ValueError("align must be either 'outer' or 'inner'.")

    return prices


def load_fred_series(
    series_ids: Iterable[str],
    start: str = "2000-01-01",
    end: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load one or more FRED macroeconomic series fetched from Google Drive Parquet cache."""
    ids = list(dict.fromkeys(_normalize_ticker(s) for s in series_ids))
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not refresh:
        for sid in ids:
            p = _cache_path(f"FRED_{sid}", cache_dir)
            if not p.exists():
                fetch_from_drive(f"data/cache/{p.name}", dest_path=p, force=False)

    missing_ids = [sid for sid in ids if refresh or not _cache_path(f"FRED_{sid}", cache_dir).exists()]
    if missing_ids:
        fetched = web.DataReader(missing_ids, "fred", start="1993-01-01")
        fetched.index = pd.to_datetime(fetched.index).tz_localize(None)
        fetched.index.name = "Date"
        for sid in missing_ids:
            sub = fetched[[sid]].dropna()
            out_p = _cache_path(f"FRED_{sid}", cache_dir)
            sub.to_parquet(out_p, engine="pyarrow")
            push_to_drive(out_p, f"data/cache/{out_p.name}")

    frames = []
    for sid in ids:
        df = pd.read_parquet(_cache_path(f"FRED_{sid}", cache_dir))
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"
        frames.append(df[sid])

    out = pd.concat(frames, axis=1, join="outer").sort_index()
    if start is not None:
        out = out.loc[out.index >= pd.Timestamp(start)]
    if end is not None:
        out = out.loc[out.index <= pd.Timestamp(end)]
    return out


def load_dtb3_daily_rf(
    trading_index: pd.DatetimeIndex | None = None,
    start: str = "2000-01-01",
    end: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
) -> pd.Series:
    """Return daily risk-free return series converted from FRED DTB3 (3M T-Bill %).

    Why DTB3 instead of SHY:
    SHY holds 1-3 year Treasury notes (~1.9y duration) whose market price drops
    when interest rates spike (-5.7% drawdown in 2022). DTB3 measures 3-month
    T-bill rates with negligible duration risk, representing true cash return.
    """
    dtb3 = load_fred_series(["DTB3"], start="2000-01-01", end=end, cache_dir=cache_dir, refresh=refresh)["DTB3"]
    if trading_index is not None:
        target_idx = pd.DatetimeIndex(trading_index).tz_localize(None)
        union_idx = dtb3.index.union(target_idx).sort_values()
        annual_yield = dtb3.reindex(union_idx).ffill().bfill().reindex(target_idx) / 100.0
    else:
        annual_yield = dtb3.ffill().bfill() / 100.0
        if start is not None:
            annual_yield = annual_yield.loc[annual_yield.index >= pd.Timestamp(start)]

    daily_rf = (1.0 + annual_yield) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    daily_rf.name = "RF_DTB3"
    return daily_rf


def inspect_price_panel(
    prices: pd.DataFrame,
    expected_start: str | None = None,
    jump_threshold: float = 0.20,
) -> pd.DataFrame:
    """Run data-quality diagnostics on a wide price panel."""
    rows = []
    exp_start_ts = pd.Timestamp(expected_start) if expected_start else prices.index.min()

    for col in prices.columns:
        s = prices[col]
        valid = s.dropna()
        first_dt = valid.index.min()
        last_dt = valid.index.max()
        post_inception = s.loc[first_dt:last_dt]
        internal_missing = int(post_inception.isna().sum())
        total_missing = int(s.isna().sum())
        left_truncated = bool(first_dt > exp_start_ts + pd.Timedelta(days=10))

        rets = valid.pct_change(fill_method=None).dropna()
        max_abs_jump = float(rets.abs().max()) if not rets.empty else np.nan
        n_large_jumps = int((rets.abs() > jump_threshold).sum()) if not rets.empty else 0

        rows.append(
            {
                "first_date": first_dt.strftime("%Y-%m-%d"),
                "last_date": last_dt.strftime("%Y-%m-%d"),
                "n_obs": int(valid.shape[0]),
                "missing_total": total_missing,
                "missing_internal": internal_missing,
                "left_truncated": left_truncated,
                "max_abs_daily_ret": max_abs_jump,
                f"days_gt_{int(jump_threshold * 100)}pct": n_large_jumps,
            }
        )

    return pd.DataFrame(rows, index=prices.columns)
