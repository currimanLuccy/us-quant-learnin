"""Hand-written, drift-aware, zero-look-ahead portfolio backtesting engine.

Methodological guarantees:
1. No look-ahead bias: signals or rebalance decisions formed at the close of day `t`
   determine portfolio weights applied to day `t+1` asset returns.
2. True weight drift: between rebalance dates, weights drift naturally with realized
   asset returns rather than silently assuming daily costless rebalancing.
3. Explicit transaction costs: one-way cost `cost_bps` (default 5.0 bps = 0.05%)
   is charged on every dollar bought or sold:
       cost_t = (cost_bps / 10_000) * sum_i |w_target_{i,t} - w_drifted_{i,t}|
   (Equivalently, one-way turnover = 0.5 * sum_i |Delta w_i| charged at 2 * cost_bps
   round-trip).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.metrics import (
    annualized_return,
    annualized_volatility,
    compute_returns,
    drawdown_series,
    information_ratio,
    max_drawdown_stats,
    sharpe_ratio,
    wealth_index,
)

RebalanceFreq = Literal["none", "monthly", "quarterly", "annual", "threshold_5pct"]


@dataclass
class BacktestResult:
    """Container for portfolio simulation outputs."""

    name: str
    net_returns: pd.Series
    gross_returns: pd.Series
    wealth: pd.Series
    drawdown: pd.Series
    weights_history: pd.DataFrame
    one_way_turnover: pd.Series
    cost_drag: pd.Series


def _rebalance_dates(index: pd.DatetimeIndex, freq: RebalanceFreq) -> set[pd.Timestamp]:
    """Identify end-of-period trading dates where target weights are reset."""
    if freq in ("none", "threshold_5pct"):
        return set()
    s = pd.Series(index, index=index)
    if freq == "monthly":
        dates = s.groupby([index.year, index.month]).last().values
    elif freq == "quarterly":
        dates = s.groupby([index.year, index.quarter]).last().values
    elif freq == "annual":
        dates = s.groupby(index.year).last().values
    else:
        raise ValueError(f"Unsupported rebalance frequency: {freq}")
    return set(pd.to_datetime(dates))


def run_static_backtest(
    prices: pd.DataFrame,
    target_weights: dict[str, float] | pd.Series,
    rebalance: RebalanceFreq = "annual",
    cost_bps: float = 5.0,
    name: str = "Portfolio",
    extra_returns: pd.DataFrame | None = None,
) -> BacktestResult:
    """Simulate a fixed-target-weight portfolio with true inter-rebalance drift.

    `extra_returns` allows including synthetic cash series such as `RF_DTB3`
    alongside ETF price columns.
    """
    rets = compute_returns(prices, method="simple")
    if extra_returns is not None:
        rets = pd.concat([rets, extra_returns.reindex(rets.index)], axis=1)

    w_series = pd.Series(target_weights, dtype=float)
    missing = [k for k in w_series.index if k not in rets.columns]
    if missing:
        raise ValueError(f"Target assets missing from returns panel: {missing}")

    assets = list(w_series.index)
    rets = rets[assets].dropna(how="any")
    if rets.empty:
        raise ValueError("No valid overlapping return observations for backtest.")

    w_target = (w_series / w_series.sum()).to_numpy(dtype=float)
    cost_rate = float(cost_bps) / 10_000.0
    reb_dates = _rebalance_dates(rets.index, rebalance)

    n_days, n_assets = rets.shape
    ret_mat = rets.to_numpy(dtype=float)

    gross_arr = np.zeros(n_days, dtype=float)
    net_arr = np.zeros(n_days, dtype=float)
    cost_arr = np.zeros(n_days, dtype=float)
    to_arr = np.zeros(n_days, dtype=float)
    w_hist = np.zeros((n_days, n_assets), dtype=float)

    # Initial entry on day 0 open/prior close: pay entry one-way cost on initial deployment
    w_curr = w_target.copy()
    init_cost = cost_rate * np.abs(w_curr).sum()

    for t in range(n_days):
        w_hist[t] = w_curr
        r_day = ret_mat[t]
        port_gross = float(np.dot(w_curr, r_day))
        gross_arr[t] = port_gross

        # End-of-day drifted weights after day `t` market move
        denom = 1.0 + port_gross
        if denom > 0:
            w_drifted = w_curr * (1.0 + r_day) / denom
        else:
            w_drifted = w_target.copy()

        day_cost = init_cost if t == 0 else 0.0
        day_to = 0.5 * np.abs(w_curr).sum() if t == 0 else 0.0

        # Check at close of day `t` whether to rebalance for day `t+1`
        dt = rets.index[t]
        need_rebalance = False
        if t < n_days - 1:
            if rebalance == "threshold_5pct":
                need_rebalance = bool(np.max(np.abs(w_drifted - w_target)) > 0.05)
            elif dt in reb_dates:
                need_rebalance = True

        if need_rebalance:
            trades = np.abs(w_target - w_drifted).sum()
            reb_cost = cost_rate * trades
            day_cost += reb_cost
            day_to += 0.5 * trades
            w_curr = w_target.copy()
        else:
            w_curr = w_drifted

        cost_arr[t] = day_cost
        to_arr[t] = day_to
        net_arr[t] = port_gross - day_cost

    idx = rets.index
    net_s = pd.Series(net_arr, index=idx, name=name)
    gross_s = pd.Series(gross_arr, index=idx, name=f"{name}_Gross")
    return BacktestResult(
        name=name,
        net_returns=net_s,
        gross_returns=gross_s,
        wealth=wealth_index(net_s, initial_value=1.0),
        drawdown=drawdown_series(net_s),
        weights_history=pd.DataFrame(w_hist, index=idx, columns=assets),
        one_way_turnover=pd.Series(to_arr, index=idx, name="OneWay_Turnover"),
        cost_drag=pd.Series(cost_arr, index=idx, name="Cost_Drag"),
    )


def run_dynamic_backtest(
    prices: pd.DataFrame,
    signal_weights_on_rebalance: pd.DataFrame,
    cost_bps: float = 5.0,
    name: str = "DynamicStrategy",
) -> BacktestResult:
    """Simulate a dynamic strategy whose target weights are computed at close of day `t`
    and executed for day `t+1` onwards (strictly zero look-ahead).

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted daily Close prices.
    signal_weights_on_rebalance : pd.DataFrame
        Target weights indexed by rebalance decision dates `t` (must be subset of
        `prices.index`), using only information available on or before `t`.
        These weights take effect starting on trading day `t+1`.
    """
    assets = list(signal_weights_on_rebalance.columns)
    rets = compute_returns(prices[assets], method="simple").dropna(how="any")

    valid_reb = signal_weights_on_rebalance.loc[signal_weights_on_rebalance.index.isin(rets.index)].sort_index()
    if valid_reb.empty:
        raise ValueError("No rebalance dates overlap with return index.")

    # Start backtest on the trading day immediately AFTER the first signal date `t0`
    first_sig_dt = valid_reb.index[0]
    pos_start = rets.index.get_loc(first_sig_dt)
    if isinstance(pos_start, slice) or pos_start >= len(rets) - 1:
        raise ValueError("Insufficient return history after first signal date.")

    sim_rets = rets.iloc[pos_start + 1 :]
    reb_lookup = {dt: valid_reb.loc[dt].to_numpy(dtype=float) for dt in valid_reb.index}

    cost_rate = float(cost_bps) / 10_000.0
    n_days, n_assets = sim_rets.shape
    ret_mat = sim_rets.to_numpy(dtype=float)

    w_curr = reb_lookup[first_sig_dt].copy()
    init_cost = cost_rate * np.abs(w_curr).sum()

    gross_arr = np.zeros(n_days, dtype=float)
    net_arr = np.zeros(n_days, dtype=float)
    cost_arr = np.zeros(n_days, dtype=float)
    to_arr = np.zeros(n_days, dtype=float)
    w_hist = np.zeros((n_days, n_assets), dtype=float)

    for t in range(n_days):
        w_hist[t] = w_curr
        r_day = ret_mat[t]
        port_gross = float(np.dot(w_curr, r_day))
        gross_arr[t] = port_gross

        denom = 1.0 + port_gross
        w_drifted = w_curr * (1.0 + r_day) / denom if denom > 0 else w_curr.copy()

        day_cost = init_cost if t == 0 else 0.0
        day_to = 0.5 * np.abs(w_curr).sum() if t == 0 else 0.0

        dt = sim_rets.index[t]
        if t < n_days - 1 and dt in reb_lookup:
            w_next = reb_lookup[dt]
            trades = np.abs(w_next - w_drifted).sum()
            day_cost += cost_rate * trades
            day_to += 0.5 * trades
            w_curr = w_next.copy()
        else:
            w_curr = w_drifted

        cost_arr[t] = day_cost
        to_arr[t] = day_to
        net_arr[t] = port_gross - day_cost

    idx = sim_rets.index
    net_s = pd.Series(net_arr, index=idx, name=name)
    gross_s = pd.Series(gross_arr, index=idx, name=f"{name}_Gross")
    return BacktestResult(
        name=name,
        net_returns=net_s,
        gross_returns=gross_s,
        wealth=wealth_index(net_s, initial_value=1.0),
        drawdown=drawdown_series(net_s),
        weights_history=pd.DataFrame(w_hist, index=idx, columns=assets),
        one_way_turnover=pd.Series(to_arr, index=idx, name="OneWay_Turnover"),
        cost_drag=pd.Series(cost_arr, index=idx, name="Cost_Drag"),
    )


def build_inverse_vol_weights(
    prices: pd.DataFrame,
    lookback_days: int = 126,
    rebalance: Literal["monthly", "quarterly"] = "monthly",
) -> pd.DataFrame:
    """Compute rolling inverse-volatility (simple risk-parity proxy) weights at period ends."""
    rets = compute_returns(prices, method="simple").dropna(how="any")
    vol = rets.rolling(lookback_days).std(ddof=1).dropna(how="any")
    inv_vol = 1.0 / vol
    weights = inv_vol.div(inv_vol.sum(axis=1), axis=0)
    reb_dates = sorted(_rebalance_dates(weights.index, rebalance))
    return weights.loc[weights.index.isin(reb_dates)]


def build_momentum_top_k_weights(
    prices: pd.DataFrame,
    top_k: int = 3,
    lookback_days: int = 252,
    skip_recent_days: int = 21,
    rebalance: Literal["monthly", "quarterly"] = "monthly",
) -> pd.DataFrame:
    """Compute classic 12-1 cross-sectional momentum equal-weighted top-K weights."""
    clean = prices.dropna(how="any")
    # 12-1 momentum: price(t - 21) / price(t - 252) - 1, computed strictly using <= t data
    mom_score = clean.shift(skip_recent_days) / clean.shift(lookback_days) - 1.0
    mom_score = mom_score.dropna(how="any")

    reb_dates = sorted(_rebalance_dates(mom_score.index, rebalance))
    reb_scores = mom_score.loc[mom_score.index.isin(reb_dates)]

    records = []
    for dt, row in reb_scores.iterrows():
        top_cols = row.nlargest(top_k).index
        w = pd.Series(0.0, index=clean.columns, name=dt)
        w.loc[top_cols] = 1.0 / float(top_k)
        records.append(w)
    return pd.DataFrame(records)


def summarize_backtest(
    result: BacktestResult,
    rf: float | pd.Series = 0.0,
    benchmark_returns: pd.Series | None = None,
) -> dict[str, float | int]:
    """Summarize net return, volatility, Sharpe, drawdown, turnover, and benchmark IR."""
    r = result.net_returns.dropna()
    dd = max_drawdown_stats(r)
    n_years = max(len(r) / 252.0, 1e-6)
    out: dict[str, float | int] = {
        "CAGR": annualized_return(r),
        "Gross_CAGR": annualized_return(result.gross_returns.dropna()),
        "Ann_Vol": annualized_volatility(r),
        "Sharpe": sharpe_ratio(r, rf=rf),
        "Max_DD": float(dd["max_drawdown"]),
        "Max_UW_Days": int(dd["max_underwater_days"]),
        "Ann_Turnover": float(result.one_way_turnover.sum() / n_years),
        "Ann_Cost_Drag": float(result.cost_drag.sum() / n_years),
    }
    if benchmark_returns is not None:
        ir = information_ratio(r, benchmark_returns)
        out["Excess_CAGR"] = ir["ann_excess_cagr"]
        out["Info_Ratio"] = ir["information_ratio"]
        out["Corr_SPY"] = ir["corr_benchmark"]
    return out
