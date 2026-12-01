"""Fama-French factor loading (Ken French Data Library) and HAC regression attribution.

Supports:
- CAPM: Mkt-RF
- Fama-French 3-Factor (FF3): Mkt-RF, SMB, HML
- Fama-French 5-Factor + Momentum (FF5+Mom): Mkt-RF, SMB, HML, RMW, CMA, Mom
All regressions use Newey-West HAC standard errors to account for serial
correlation and heteroskedasticity in financial time series.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pandas_datareader.data as web
import statsmodels.api as sm

from src.data import DEFAULT_CACHE_DIR
from src.drive_store import fetch_from_drive, push_to_drive

FACTOR_MODELS: dict[str, list[str]] = {
    "CAPM": ["Mkt-RF"],
    "FF3": ["Mkt-RF", "SMB", "HML"],
    "FF5_MOM": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"],
}


def load_fama_french_factors(
    freq: Literal["monthly", "daily"] = "monthly",
    start: str = "2000-01-01",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load Ken French 5 factors + Momentum fetched from Google Drive Parquet cache."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"KEN_FRENCH_FF5_MOM_{freq.upper()}.parquet"
    rel_drive = f"data/cache/{cache_file.name}"

    if not refresh and not cache_file.exists():
        fetch_from_drive(rel_drive, dest_path=cache_file, force=False)

    if cache_file.exists() and not refresh:
        df = pd.read_parquet(cache_file)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df.loc[df.index >= pd.Timestamp(start)].sort_index()

    if freq == "monthly":
        ff5_raw = web.DataReader("F-F_Research_Data_5_Factors_2x3", "famafrench", start="1993-01-01")[0]
        mom_raw = web.DataReader("F-F_Momentum_Factor", "famafrench", start="1993-01-01")[0]
        ff5_raw.index = ff5_raw.index.to_timestamp("M") if isinstance(ff5_raw.index, pd.PeriodIndex) else pd.to_datetime(ff5_raw.index)
        mom_raw.index = mom_raw.index.to_timestamp("M") if isinstance(mom_raw.index, pd.PeriodIndex) else pd.to_datetime(mom_raw.index)
    elif freq == "daily":
        ff5_raw = web.DataReader("F-F_Research_Data_5_Factors_2x3_daily", "famafrench", start="1993-01-01")[0]
        mom_raw = web.DataReader("F-F_Momentum_Factor_daily", "famafrench", start="1993-01-01")[0]
        ff5_raw.index = ff5_raw.index.to_timestamp() if isinstance(ff5_raw.index, pd.PeriodIndex) else pd.to_datetime(ff5_raw.index).tz_localize(None)
        mom_raw.index = mom_raw.index.to_timestamp() if isinstance(mom_raw.index, pd.PeriodIndex) else pd.to_datetime(mom_raw.index).tz_localize(None)
    else:
        raise ValueError("freq must be 'monthly' or 'daily'.")

    mom_col = mom_raw.columns[0]
    mom_clean = mom_raw.rename(columns={mom_col: "Mom"})[["Mom"]]
    merged = pd.concat([ff5_raw, mom_clean], axis=1, join="inner").dropna() / 100.0
    merged.index.name = "Date"
    merged.to_parquet(cache_file, engine="pyarrow")
    push_to_drive(cache_file, rel_drive)
    return merged.loc[merged.index >= pd.Timestamp(start)].sort_index()


def run_factor_regression(
    asset_returns: pd.Series,
    factors_df: pd.DataFrame,
    model: Literal["CAPM", "FF3", "FF5_MOM"] = "FF5_MOM",
    periods_per_year: int = 12,
    hac_lags: int | None = None,
) -> dict[str, object]:
    """Run OLS factor attribution with Newey-West HAC robust standard errors.

    Parameters
    ----------
    asset_returns : pd.Series
        Total simple returns at the same frequency as `factors_df` (monthly or daily).
    factors_df : pd.DataFrame
        Ken French factor DataFrame containing `RF` and factor columns in decimals.
    """
    factor_cols = FACTOR_MODELS[model]
    aligned = pd.concat([asset_returns.rename("Asset"), factors_df], axis=1, join="inner").dropna()
    if len(aligned) < len(factor_cols) + 12:
        raise ValueError(f"Insufficient overlapping observations ({len(aligned)}) for {model} regression.")

    y_excess = aligned["Asset"] - aligned["RF"]
    X = sm.add_constant(aligned[factor_cols], has_constant="add")

    if hac_lags is None:
        hac_lags = 3 if periods_per_year == 12 else 10

    fit = sm.OLS(y_excess, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})

    alpha_period = float(fit.params["const"])
    alpha_ann = (1.0 + alpha_period) ** periods_per_year - 1.0 if alpha_period > -0.99 else -1.0

    betas = {col: float(fit.params[col]) for col in factor_cols}
    tstats = {col: float(fit.tvalues[col]) for col in factor_cols}
    pvals = {col: float(fit.pvalues[col]) for col in factor_cols}
    ses = {col: float(fit.bse[col]) for col in factor_cols}

    return {
        "model": model,
        "n_obs": int(len(aligned)),
        "alpha_ann": alpha_ann,
        "alpha_tstat": float(fit.tvalues["const"]),
        "alpha_pvalue": float(fit.pvalues["const"]),
        "r2": float(fit.rsquared),
        "adj_r2": float(fit.rsquared_adj),
        "betas": betas,
        "tstats": tstats,
        "pvalues": pvals,
        "ses": ses,
    }
