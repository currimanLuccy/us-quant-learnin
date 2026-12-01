"""Core performance, risk, distribution, and benchmark-relative metrics.

All annualization assumes 252 trading days per year unless stated otherwise.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS_PER_YEAR = 252


def compute_returns(
    prices: pd.Series | pd.DataFrame,
    method: Literal["simple", "log"] = "simple",
) -> pd.Series | pd.DataFrame:
    """Compute daily simple or log returns from adjusted prices."""
    if method == "simple":
        rets = prices.pct_change(fill_method=None)
    elif method == "log":
        rets = np.log(prices / prices.shift(1))
    else:
        raise ValueError("method must be 'simple' or 'log'.")
    return rets.dropna(how="all")


def wealth_index(returns: pd.Series | pd.DataFrame, initial_value: float = 1.0) -> pd.Series | pd.DataFrame:
    """Compound simple returns into a cumulative wealth series."""
    return initial_value * (1.0 + returns).cumprod()


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Compute daily underwater drawdown series from simple returns."""
    clean = returns.dropna()
    wealth = (1.0 + clean).cumprod()
    # Include initial equity of 1.0 so an immediate loss from day 1 is captured
    running_peak = np.maximum(1.0, wealth.cummax())
    return wealth / running_peak - 1.0


def max_drawdown_stats(returns: pd.Series) -> dict[str, float | int | str | None]:
    """Compute max drawdown depth, key dates, and longest underwater duration (trading days)."""
    dd = drawdown_series(returns)
    if dd.empty:
        return {
            "max_drawdown": np.nan,
            "peak_date": None,
            "trough_date": None,
            "recovery_date": None,
            "max_underwater_days": 0,
        }

    trough_date = dd.idxmin()
    max_dd = float(dd.loc[trough_date])

    wealth = (1.0 + returns.dropna()).cumprod()
    peak_date = wealth.loc[:trough_date].idxmax()

    post_trough = dd.loc[trough_date:]
    recovered = post_trough[post_trough >= 0.0]
    recovery_date = recovered.index[0] if not recovered.empty else None

    # Longest continuous streak strictly below previous high-water mark
    underwater = (dd < 0.0).astype(int)
    max_streak = 0
    current_streak = 0
    for val in underwater.values:
        if val == 1:
            current_streak += 1
            if current_streak > max_streak:
                max_streak = current_streak
        else:
            current_streak = 0

    return {
        "max_drawdown": max_dd,
        "peak_date": peak_date.strftime("%Y-%m-%d"),
        "trough_date": trough_date.strftime("%Y-%m-%d"),
        "recovery_date": recovery_date.strftime("%Y-%m-%d") if recovery_date is not None else "Unrecovered",
        "max_underwater_days": int(max_streak),
    }


def annualized_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Compute geometric compound annual growth rate (CAGR)."""
    clean = returns.dropna()
    n = len(clean)
    if n == 0:
        return np.nan
    total_growth = float((1.0 + clean).prod())
    if total_growth <= 0:
        return -1.0
    return total_growth ** (periods_per_year / n) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Compute annualized sample standard deviation (ddof=1)."""
    clean = returns.dropna()
    if len(clean) < 2:
        return np.nan
    return float(clean.std(ddof=1) * np.sqrt(periods_per_year))


def _excess_returns(
    returns: pd.Series,
    rf: float | pd.Series = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Subtract either a constant annual risk-free rate or a daily risk-free return series."""
    clean = returns.dropna()
    if isinstance(rf, pd.Series):
        aligned = pd.concat([clean.rename("r"), rf.rename("rf")], axis=1).dropna()
        return aligned["r"] - aligned["rf"]
    daily_rf = (1.0 + float(rf)) ** (1.0 / periods_per_year) - 1.0
    return clean - daily_rf


def sharpe_ratio(
    returns: pd.Series,
    rf: float | pd.Series = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute annualized Sharpe ratio using excess daily returns."""
    ex = _excess_returns(returns, rf=rf, periods_per_year=periods_per_year)
    if len(ex) < 2:
        return np.nan
    sd = float(ex.std(ddof=1))
    if sd == 0.0 or np.isnan(sd):
        return np.nan
    return float(ex.mean() / sd * np.sqrt(periods_per_year))


def bootstrap_sharpe_ci(
    returns: pd.Series,
    rf: float | pd.Series = 0.0,
    n_boot: int = 2000,
    block_size: int = 21,
    alpha: float = 0.05,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    seed: int = 42,
) -> dict[str, float]:
    """Estimate Sharpe ratio confidence interval via i.i.d. (block_size=1) or circular block bootstrap."""
    ex = _excess_returns(returns, rf=rf, periods_per_year=periods_per_year).to_numpy()
    n = len(ex)
    if n < max(10, block_size):
        return {"point": np.nan, "ci_low": np.nan, "ci_high": np.nan, "boot_se": np.nan}

    rng = np.random.default_rng(seed)
    point_sr = float(ex.mean() / ex.std(ddof=1) * np.sqrt(periods_per_year))
    boot_srs = np.empty(n_boot, dtype=float)

    if block_size <= 1:
        idx = rng.integers(0, n, size=(n_boot, n))
        samples = ex[idx]
        means = samples.mean(axis=1)
        stds = samples.std(axis=1, ddof=1)
        boot_srs = np.where(stds > 0, means / stds * np.sqrt(periods_per_year), np.nan)
    else:
        n_blocks = int(np.ceil(n / block_size))
        # Circular indexing avoids boundary down-weighting
        extended = np.concatenate([ex, ex[: block_size - 1]])
        offsets = np.arange(block_size)
        for b in range(n_boot):
            starts = rng.integers(0, n, size=n_blocks)
            sample = extended[(starts[:, None] + offsets[None, :]).ravel()[:n]]
            sd = sample.std(ddof=1)
            boot_srs[b] = sample.mean() / sd * np.sqrt(periods_per_year) if sd > 0 else np.nan

    boot_srs = boot_srs[~np.isnan(boot_srs)]
    ci_low, ci_high = np.quantile(boot_srs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "point": point_sr,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "boot_se": float(boot_srs.std(ddof=1)),
    }


def information_ratio(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Compute benchmark-relative active return, tracking error, and Information Ratio."""
    aligned = pd.concat([returns.rename("asset"), benchmark_returns.rename("bench")], axis=1).dropna()
    if len(aligned) < 2:
        return {"ann_excess_cagr": np.nan, "tracking_error": np.nan, "information_ratio": np.nan, "corr_benchmark": np.nan}

    active = aligned["asset"] - aligned["bench"]
    te = float(active.std(ddof=1) * np.sqrt(periods_per_year))
    ir = float(active.mean() / active.std(ddof=1) * np.sqrt(periods_per_year)) if te > 0 else np.nan
    excess_cagr = annualized_return(aligned["asset"], periods_per_year) - annualized_return(aligned["bench"], periods_per_year)
    corr = float(aligned["asset"].corr(aligned["bench"]))
    return {
        "ann_excess_cagr": excess_cagr,
        "tracking_error": te,
        "information_ratio": ir,
        "corr_benchmark": corr,
    }


def distribution_stats(returns: pd.Series) -> dict[str, float]:
    """Compute higher moments, Jarque-Bera normality test, and tail-risk summaries."""
    clean = returns.dropna().to_numpy()
    if len(clean) < 10:
        return {}
    jb_stat, jb_pval = stats.jarque_bera(clean)
    var_95 = float(np.quantile(clean, 0.05))
    cvar_95 = float(clean[clean <= var_95].mean())
    return {
        "skewness": float(stats.skew(clean, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(clean, fisher=True, bias=False)),
        "jb_stat": float(jb_stat),
        "jb_pvalue": float(jb_pval),
        "worst_day": float(clean.min()),
        "best_day": float(clean.max()),
        "var_95_daily": var_95,
        "cvar_95_daily": cvar_95,
    }


def summarize_performance(
    prices: pd.DataFrame,
    benchmark: str = "SPY",
    rf: float | pd.Series = 0.0,
) -> pd.DataFrame:
    """Build a comprehensive performance and risk summary table for a price panel."""
    rets = compute_returns(prices, method="simple")
    bench_rets = rets[benchmark] if benchmark in rets.columns else None

    rows = []
    for col in prices.columns:
        r = rets[col].dropna()
        dd_info = max_drawdown_stats(r)
        dist = distribution_stats(r)
        row = {
            "CAGR": annualized_return(r),
            "Ann_Vol": annualized_volatility(r),
            "Sharpe": sharpe_ratio(r, rf=rf),
            "Max_DD": dd_info["max_drawdown"],
            "Max_UW_Days": dd_info["max_underwater_days"],
            "Skew": dist.get("skewness", np.nan),
            "Excess_Kurt": dist.get("excess_kurtosis", np.nan),
            "JB_pvalue": dist.get("jb_pvalue", np.nan),
            "Worst_Day": dist.get("worst_day", np.nan),
        }
        if bench_rets is not None:
            if col == benchmark:
                row.update(
                    {
                        "Excess_CAGR": 0.0,
                        "Track_Err": 0.0,
                        "Info_Ratio": np.nan,
                        "Corr_Bench": 1.0,
                    }
                )
            else:
                ir_info = information_ratio(r, bench_rets)
                row.update(
                    {
                        "Excess_CAGR": ir_info["ann_excess_cagr"],
                        "Track_Err": ir_info["tracking_error"],
                        "Info_Ratio": ir_info["information_ratio"],
                        "Corr_Bench": ir_info["corr_benchmark"],
                    }
                )
        rows.append(row)

    return pd.DataFrame(rows, index=prices.columns)


def regime_performance_table(
    prices: pd.DataFrame,
    regimes: dict[str, tuple[str, str]],
    benchmark: str = "SPY",
    rf: float | pd.Series = 0.0,
) -> pd.DataFrame:
    """Compute core metrics for each asset across named market regimes."""
    rets = compute_returns(prices, method="simple")
    records = []

    for regime_name, (start_dt, end_dt) in regimes.items():
        sub = rets.loc[start_dt:end_dt]
        bench_sub = sub[benchmark] if benchmark in sub.columns else None
        for col in prices.columns:
            r = sub[col].dropna()
            if len(r) < 20:
                continue
            dd = max_drawdown_stats(r)["max_drawdown"]
            corr = float(r.corr(bench_sub.reindex(r.index))) if bench_sub is not None else np.nan
            records.append(
                {
                    "Regime": regime_name,
                    "Ticker": col,
                    "N_Days": len(r),
                    "CAGR": annualized_return(r),
                    "Ann_Vol": annualized_volatility(r),
                    "Sharpe": sharpe_ratio(r, rf=rf),
                    "Max_DD": dd,
                    "Corr_SPY": corr,
                }
            )

    return pd.DataFrame(records).set_index(["Regime", "Ticker"])
