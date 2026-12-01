"""Expanding-window Multinomial Logistic Regression Macro Regime Model (Logit Soft).

Reads FRED macro series and ETF prices from Google Drive (Paper_Portfolio_America),
predicts next-month probability distribution across 4 MECE economic regimes using
strictly <= t observations (zero look-ahead, 1-month publication lag on CPI),
and outputs probability-weighted target weights:
    W_{t+1} = sum_k P(Regime_{t+1} = k | X_t) * W_k
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_close_prices, load_dtb3_daily_rf, load_fred_series
from src.drive_store import load_yaml_from_drive, save_yaml_to_drive

REGIME_NAMES = [
    "Q1_Goldilocks",
    "Q2_Deflation_Stress",
    "Q3_Overheating",
    "Q4_Stagflation_Stress",
]

# 70% Permanent Core + 30% Macro Regime Tilt
REGIME_TILT_WEIGHTS: dict[str, dict[str, float]] = {
    "Q1_Goldilocks": {"QQQ": 0.50, "SPY": 0.15, "IEF": 0.15, "GLD": 0.10, "XLV": 0.10},
    "Q2_Deflation_Stress": {"QQQ": 0.35, "IEF": 0.25, "GLD": 0.15, "XLV": 0.15, "XLP": 0.10},
    "Q3_Overheating": {"QQQ": 0.25, "IEF": 0.10, "GLD": 0.20, "XLV": 0.15, "XLE": 0.15, "DBC": 0.15},
    "Q4_Stagflation_Stress": {"QQQ": 0.30, "IEF": 0.15, "GLD": 0.20, "XLV": 0.20, "XLE": 0.10, "CASH": 0.05},
}

UNIVERSE = ["SPY", "QQQ", "IEF", "GLD", "DBC", "XLV", "XLE", "XLP"]


def build_macro_features_and_regimes(macro: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Construct month-end macro feature matrix X_t and MECE 4-regime labels."""
    cpi = macro["CPIAUCSL"].dropna().resample("ME").last().pct_change(12).shift(1) * 100.0
    vix = macro["VIXCLS"].resample("ME").last()
    dgs10 = macro["DGS10"].resample("ME").last()
    dgs2 = macro["DGS2"].resample("ME").last()
    dtb3 = macro["DTB3"].resample("ME").last()
    spread = dgs10 - dgs2

    idx = vix.loc["2005-01-01":].index
    cpi = cpi.reindex(idx).ffill()
    vix = vix.reindex(idx).ffill()
    dgs10 = dgs10.reindex(idx).ffill()
    dtb3 = dtb3.reindex(idx).ffill()
    spread = spread.reindex(idx).ffill()

    high_inf = cpi >= 3.0
    stress = (vix >= 22.0) | (spread < 0.0)

    regime = pd.Series(index=idx, dtype=object)
    regime[(~high_inf) & (~stress)] = "Q1_Goldilocks"
    regime[(~high_inf) & (stress)] = "Q2_Deflation_Stress"
    regime[(high_inf) & (~stress)] = "Q3_Overheating"
    regime[(high_inf) & (stress)] = "Q4_Stagflation_Stress"

    feat = pd.DataFrame(
        {
            "cpi": cpi,
            "cpi_chg3": cpi.diff(3),
            "vix": vix,
            "vix_chg1": vix.diff(1),
            "spread": spread,
            "spread_chg3": spread.diff(3),
            "dgs10": dgs10,
            "dgs10_chg3": dgs10.diff(3),
            "dtb3": dtb3,
        }
    ).dropna()

    return feat, regime.reindex(feat.index)


def predict_next_month_allocation(refresh: bool = False) -> dict:
    """Fit expanding Logit on all history <= latest month-end and predict next month's weights."""
    macro = load_fred_series(["DTB3", "DGS10", "DGS2", "CPIAUCSL", "VIXCLS"], start="2004-01-01", refresh=refresh).ffill()
    feat, regime = build_macro_features_and_regimes(macro)

    y_next = regime.shift(-1)
    # Train strictly on months where both X_s and Regime_{s+1} are already realized
    valid_train = y_next.dropna().index
    X_tr = feat.loc[valid_train]
    y_tr = y_next.loc[valid_train]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_now_s = scaler.transform(feat.iloc[[-1]])

    clf = LogisticRegression(C=0.5, max_iter=500)
    clf.fit(X_tr_s, y_tr)

    probs_raw = clf.predict_proba(X_now_s)[0]
    probs = {cls: round(float(p), 4) for cls, p in zip(clf.classes_, probs_raw)}

    # Soft probability-weighted target allocation
    blended: dict[str, float] = {}
    for reg_name, prob in probs.items():
        for asset, w in REGIME_TILT_WEIGHTS[reg_name].items():
            blended[asset] = blended.get(asset, 0.0) + prob * w

    # Clean tiny dust weights (< 0.5%) into CASH and normalize to 1.0
    clean_w: dict[str, float] = {}
    dust = 0.0
    for k, v in blended.items():
        if k != "CASH" and v < 0.005:
            dust += v
        else:
            clean_w[k] = v
    clean_w["CASH"] = clean_w.get("CASH", 0.0) + dust
    tot = sum(clean_w.values())
    clean_w = {k: round(v / tot, 4) for k, v in sorted(clean_w.items(), key=lambda kv: -kv[1]) if v > 0}

    return {
        "as_of_month": feat.index[-1].strftime("%Y-%m"),
        "current_regime": str(regime.iloc[-1]),
        "predicted_next_month_probs": probs,
        "target_weights": clean_w,
        "latest_macro": {k: round(float(feat.iloc[-1][k]), 2) for k in ["cpi", "vix", "spread", "dgs10", "dtb3"]},
    }


def deploy_logit_soft_to_drive(initial_capital: float = 100_000.0, cost_bps: float = 5.0) -> dict:
    """Update portfolios.yaml and paper_ledger.yaml on Google Drive with Logit Soft allocation."""
    pred = predict_next_month_allocation(refresh=False)
    etf_tickers = [k for k in pred["target_weights"] if k != "CASH"]
    prices = load_close_prices(sorted(set(etf_tickers + ["SPY", "IEF"])), start="2025-01-01").ffill()
    latest_dt = prices.index.max().strftime("%Y-%m-%d")
    latest_px = prices.iloc[-1]

    # 1. Update portfolios.yaml on Drive
    spec = load_yaml_from_drive("portfolios.yaml", force=True)
    spec["portfolios"]["macro_logit_soft"] = {
        "display_name": "宏观周期软概率倾斜 (Logit Soft 月末再平衡)",
        "type": "macro_logit_soft",
        "rebalance": "monthly",
        "description": "70%稳固核心 + 30%月末宏观周期软概率倾斜（FRED滞后1月CPI + VIX + 10Y-2Y，前向多项Logit平滑配权）。",
        "current_target_weights": pred["target_weights"],
        "predicted_next_month_probs": pred["predicted_next_month_probs"],
    }
    save_yaml_to_drive(spec, "portfolios.yaml")

    # 2. Build prospective $100k whole-share paper ledger for Logit Soft
    cost_rate = cost_bps / 10_000.0
    positions = {}
    spent = 0.0
    comm_tot = 0.0
    for sym, w in pred["target_weights"].items():
        if sym == "CASH":
            continue
        px = float(latest_px[sym])
        target_usd = initial_capital * float(w)
        shares = int(target_usd // (px * (1.0 + cost_rate)))
        notional = shares * px
        comm = notional * cost_rate
        spent += notional + comm
        comm_tot += comm
        positions[sym] = {
            "target_weight": round(float(w), 4),
            "shares": shares,
            "entry_price_usd": round(px, 4),
            "entry_value_usd": round(notional, 2),
            "actual_weight": round(notional / initial_capital, 4),
        }

    cash_usd = round(initial_capital - spent, 2)
    ledger = {
        "ledger_version": "2.0",
        "active_strategy": "macro_logit_soft",
        "mode": "PAPER_TRADING_ONLY",
        "inception_date": latest_dt,
        "initial_capital_usd": initial_capital,
        "rebalance_schedule": "monthly",
        "next_rebalance_date": "2026-12-31",
        "cost_bps_one_way": cost_bps,
        "inception_cost_usd": round(comm_tot, 2),
        "current_regime": pred["current_regime"],
        "predicted_next_month_probs": pred["predicted_next_month_probs"],
        "cash_dtb3_usd": cash_usd,
        "positions": positions,
        "benchmark_entry": {
            "SPY": round(float(latest_px["SPY"]), 4),
            "IEF": round(float(latest_px["IEF"]), 4),
        },
        "notes": "已切换为 Logit Soft 月末宏观周期软概率倾斜策略。每月末最后交易日收盘后运行 src/regime_model.py 更新下月目标权重。",
    }
    save_yaml_to_drive(ledger, "paper_ledger.yaml")
    return {"prediction": pred, "ledger": ledger}


if __name__ == "__main__":
    res = deploy_logit_soft_to_drive()
    pred = res["prediction"]
    led = res["ledger"]
    print(f"=== LOGIT SOFT DEPLOYED TO GOOGLE DRIVE (As of {led['inception_date']}) ===")
    print("Current Regime:", pred["current_regime"])
    print("Predicted Next-Month Regime Probabilities:")
    for k, v in sorted(pred["predicted_next_month_probs"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:22s}: {v:.1%}")
    print("\nProspective $100,000 Paper Ledger (Whole Shares):")
    for sym, info in led["positions"].items():
        print(f"  {sym:4s}: {info['shares']:4d} shares @ ${info['entry_price_usd']:7.2f} = ${info['entry_value_usd']:10,.2f} (target {info['target_weight']:.1%}, actual {info['actual_weight']:.1%})")
    print(f"  CASH (DTB3): ${led['cash_dtb3_usd']:,.2f} ({led['cash_dtb3_usd']/led['initial_capital_usd']:.1%}) | Friction: ${led['inception_cost_usd']:.2f}")
