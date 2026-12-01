"""Weekly Paper Portfolio Review & Prospective Live Ledger Generator (Google Drive backed).

Reads portfolios.yaml and Parquet caches from Google Drive (Paper_Portfolio_America),
optionally refreshes market/macro data to the latest trading day, computes OOS and
weekly attribution across all paper portfolios, initializes/updates a prospective
$100,000 paper-trading ledger (exact share counts, entry prices, cash residual),
and saves the weekly Markdown review to Drive `reviews/`.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest import (
    BacktestResult,
    build_inverse_vol_weights,
    build_momentum_top_k_weights,
    run_dynamic_backtest,
    run_static_backtest,
    summarize_backtest,
)
from src.data import load_close_prices, load_dtb3_daily_rf, load_fred_series
from src.drive_store import (
    load_yaml_from_drive,
    push_to_drive,
    save_text_to_drive,
    save_yaml_to_drive,
)


def run_all_portfolios(
    spec: dict,
    all_prices: pd.DataFrame,
    rf_daily: pd.Series,
    oos_start: str = "2018-01-01",
) -> tuple[dict[str, BacktestResult], pd.DataFrame]:
    """Run all configured portfolios from portfolios.yaml over the OOS period."""
    cost_bps = float(spec["metadata"].get("cost_bps_one_way", 5.0))
    p_oos = all_prices.loc[oos_start:]
    rf_oos = rf_daily.reindex(p_oos.index).ffill().bfill()

    results: dict[str, BacktestResult] = {}
    rows: list[dict] = []

    # Benchmark SPY
    spy_bt = run_static_backtest(p_oos[["SPY"]].dropna(), {"SPY": 1.0}, rebalance="none", cost_bps=cost_bps, name="基准: 100% SPY")
    results["SPY_BENCH"] = spy_bt

    for pid, cfg in spec["portfolios"].items():
        ptype = cfg["type"]
        name = cfg["display_name"]
        if ptype == "static":
            cols = list(cfg["weights"].keys())
            sub = p_oos[cols].dropna()
            bt = run_static_backtest(sub, cfg["weights"], rebalance=cfg.get("rebalance", "annual"), cost_bps=cost_bps, name=name)
        elif ptype == "inverse_vol":
            cols = list(cfg["universe"])
            sub = p_oos[cols].dropna()
            w_df = build_inverse_vol_weights(sub, lookback_days=int(cfg.get("lookback_days", 126)), rebalance=cfg.get("rebalance", "monthly"))
            bt = run_dynamic_backtest(sub, w_df, cost_bps=cost_bps, name=name)
        elif ptype == "momentum_top_k":
            cols = list(cfg["universe"])
            sub = p_oos[cols].dropna()
            w_df = build_momentum_top_k_weights(
                sub,
                top_k=int(cfg.get("top_k", 3)),
                lookback_days=int(cfg.get("lookback_days", 252)),
                skip_recent_days=int(cfg.get("skip_recent_days", 21)),
                rebalance=cfg.get("rebalance", "monthly"),
            )
            bt = run_dynamic_backtest(sub, w_df, cost_bps=cost_bps, name=name)
        else:
            continue

        results[pid] = bt
        s = summarize_backtest(bt, rf=rf_oos.reindex(bt.net_returns.index).ffill().bfill(), benchmark_returns=spy_bt.net_returns)
        r_5d = ((1.0 + bt.net_returns.iloc[-5:]).prod() - 1.0) * 100.0
        r_21d = ((1.0 + bt.net_returns.iloc[-21:]).prod() - 1.0) * 100.0
        rows.append(
            {
                "Portfolio_ID": pid,
                "组合名称": name,
                "近5日(%)": round(r_5d, 2),
                "近1月(%)": round(r_21d, 2),
                "OOS年化CAGR": f"{s['CAGR']:.2%}",
                "OOS波动Vol": f"{s['Ann_Vol']:.2%}",
                "OOS夏普(扣DTB3)": round(s["Sharpe"], 2),
                "OOS最大回撤": f"{s['Max_DD']:.1%}",
            }
        )

    # Also add SPY row
    s_spy = summarize_backtest(spy_bt, rf=rf_oos)
    rows.append(
        {
            "Portfolio_ID": "SPY_BENCH",
            "组合名称": "基准: 100% SPY",
            "近5日(%)": round(((1.0 + spy_bt.net_returns.iloc[-5:]).prod() - 1.0) * 100.0, 2),
            "近1月(%)": round(((1.0 + spy_bt.net_returns.iloc[-21:]).prod() - 1.0) * 100.0, 2),
            "OOS年化CAGR": f"{s_spy['CAGR']:.2%}",
            "OOS波动Vol": f"{s_spy['Ann_Vol']:.2%}",
            "OOS夏普(扣DTB3)": round(s_spy["Sharpe"], 2),
            "OOS最大回撤": f"{s_spy['Max_DD']:.1%}",
        }
    )

    return results, pd.DataFrame(rows)


def initialize_prospective_ledger(
    spec: dict,
    latest_prices: pd.Series,
    trade_date: str,
    initial_capital: float = 100_000.0,
    cost_bps: float = 5.0,
) -> dict:
    """Create a realistic prospective $100k paper-trading ledger (whole shares + cash residual)."""
    my_cfg = spec["portfolios"]["my_first_allocation"]
    weights = my_cfg["weights"]
    cost_rate = cost_bps / 10_000.0

    positions = {}
    spent = 0.0
    total_commission = 0.0
    for ticker, w in weights.items():
        px = float(latest_prices[ticker])
        target_usd = initial_capital * float(w)
        # Account for 5bps friction when sizing whole shares
        shares = int(target_usd // (px * (1.0 + cost_rate)))
        notional = shares * px
        comm = notional * cost_rate
        spent += notional + comm
        total_commission += comm
        positions[ticker] = {
            "target_weight": round(float(w), 4),
            "shares": shares,
            "entry_price_usd": round(px, 4),
            "entry_value_usd": round(notional, 2),
            "actual_weight": round(notional / initial_capital, 4),
        }

    cash_residual = round(initial_capital - spent, 2)
    ledger = {
        "ledger_version": "1.0",
        "mode": "PAPER_TRADING_ONLY",
        "inception_date": trade_date,
        "initial_capital_usd": initial_capital,
        "rebalance_schedule": my_cfg.get("rebalance", "quarterly"),
        "next_rebalance_date": "2027-03-31",
        "cost_bps_one_way": cost_bps,
        "inception_cost_usd": round(total_commission, 2),
        "cash_dtb3_usd": cash_residual,
        "positions": positions,
        "benchmark_entry": {
            "SPY": round(float(latest_prices["SPY"]), 4),
            "60_40_SPY_price": round(float(latest_prices["SPY"]), 4),
            "60_40_IEF_price": round(float(latest_prices["IEF"]), 4),
        },
        "notes": "前瞻性模拟实盘队列起点（零事后诸葛亮）。此后每周按真实最新收盘价盯市估值并与 SPY / 60-40 对比。",
    }
    return ledger


def generate_weekly_review(refresh: bool = False) -> tuple[str, dict, pd.DataFrame]:
    """Refresh data if requested, build weekly review Markdown & live paper ledger, sync to Drive."""
    spec = load_yaml_from_drive("portfolios.yaml", force=True)
    needed: set[str] = {"SPY", "QQQ", "IEF", "TLT", "GLD", "XLV", "IBB", "XBI"}
    for cfg in spec["portfolios"].values():
        if "weights" in cfg:
            needed.update(cfg["weights"].keys())
        if "universe" in cfg:
            needed.update(cfg["universe"])

    all_prices = load_close_prices(sorted(needed), start="2017-01-01", refresh=refresh)
    macro = load_fred_series(["DTB3", "DGS10", "DGS2", "VIXCLS"], start="2024-01-01", refresh=refresh).ffill()
    rf_daily = load_dtb3_daily_rf(start="2017-01-01", refresh=False)

    latest_dt = all_prices.index.max().strftime("%Y-%m-%d")
    results, summary_df = run_all_portfolios(spec, all_prices, rf_daily, oos_start=spec["metadata"]["out_of_sample_start"])

    # Initialize prospective $100,000 live paper ledger on Drive
    latest_row = all_prices.ffill().iloc[-1]
    ledger = initialize_prospective_ledger(
        spec,
        latest_prices=latest_row,
        trade_date=latest_dt,
        initial_capital=float(spec["metadata"].get("initial_capital_usd", 100_000.0)),
        cost_bps=float(spec["metadata"].get("cost_bps_one_way", 5.0)),
    )
    save_yaml_to_drive(ledger, "paper_ledger.yaml")

    # Macro snapshot
    last_mac = macro.iloc[-1]
    prev_mac = macro.iloc[-6] if len(macro) > 6 else macro.iloc[0]
    spread_now = float(last_mac["DGS10"] - last_mac["DGS2"])
    spread_prev = float(prev_mac["DGS10"] - prev_mac["DGS2"])

    # Biotech 5-day & 21-day snapshot
    bio_sub = all_prices[["SPY", "QQQ", "XLV", "IBB", "XBI"]].dropna()
    bio_5d = bio_sub.pct_change(5).iloc[-1] * 100.0
    bio_21d = bio_sub.pct_change(21).iloc[-1] * 100.0

    # Build Markdown table for summary_df without external tabulate dependency
    disp_df = summary_df.drop(columns=["Portfolio_ID"])
    hdr = "| " + " | ".join(str(c) for c in disp_df.columns) + " |"
    sep = "| " + " | ".join(":---" if i == 0 else "---:" for i in range(len(disp_df.columns))) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in disp_df.itertuples(index=False)]
    table_md = "\n".join([hdr, sep, *body])

    # Ledger table
    led_rows = []
    for sym, info in ledger["positions"].items():
        led_rows.append(
            f"| `{sym}` | {info['target_weight']:.0%} | {info['shares']} 股 | ${info['entry_price_usd']:.2f} | ${info['entry_value_usd']:,.2f} | {info['actual_weight']:.1%} |"
        )
    led_rows.append(
        f"| `现金(DTB3)` | — | — | — | ${ledger['cash_dtb3_usd']:,.2f} | {ledger['cash_dtb3_usd']/ledger['initial_capital_usd']:.1%} |"
    )
    ledger_md = (
        "| 标的 | 目标权重 | 模拟建仓股数 | 建仓复权价 | 建仓市值 | 实际权重 |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
        + "\n".join(led_rows)
    )

    md = f"""# 每周模拟组合复盘报告（截至 {latest_dt}）

> **数据源**：Google Drive `Paper_Portfolio_America`（复权价格 + FRED `DTB3` 无风险利率，单边交易成本 `5 bps`，`t` 日信号 → `t+1` 日成交）。

## 1. 全组合近一周 & 样本外 (OOS: 2018 至今) 成绩单

{table_md}

## 2. 前瞻性实盘模拟账本（`$100,000` 正式建仓，零事后偏倚）

- **建仓基准日**：`{latest_dt}`（已扣单边 `5 bps` 建仓摩擦 `${ledger['inception_cost_usd']:.2f}`）
- **再平衡纪律**：每季末再平衡（下次计划再平衡日：`{ledger['next_rebalance_date']}`）
- **账本文件**：已归档至 Google Drive `Paper_Portfolio_America/paper_ledger.yaml`

{ledger_md}

## 3. FRED 宏观水位变化（近 5 个交易日）

- **3 个月国库券无风险利率 (`DTB3`)**：`{last_mac['DTB3']:.2f}%`（较一周前 `{last_mac['DTB3'] - prev_mac['DTB3']:+.2f}%`）
- **10 年期美债 (`DGS10`)**：`{last_mac['DGS10']:.2f}%` | **2 年期美债 (`DGS2`)**：`{last_mac['DGS2']:.2f}%`
- **期限利差 (`10Y - 2Y`)**：`{spread_now:+.2f}%`（较一周前 `{spread_now - spread_prev:+.2f}%`，{'正常正斜率' if spread_now >= 0 else '⚠️ 倒挂'}）
- **恐慌指数 (`VIXCLS`)**：`{last_mac['VIXCLS']:.2f}`（较一周前 `{last_mac['VIXCLS'] - prev_mac['VIXCLS']:+.2f}`）

## 4. 医药生物板块 & 科技主线周度扫描

| 标的 | 角色 | 近 5 交易日 | 近 21 交易日 (约1月) |
| :--- | :--- | :---: | :---: |
| `SPY` | 标普500大盘 | `{bio_5d['SPY']:+.2f}%` | `{bio_21d['SPY']:+.2f}%` |
| `QQQ` | 纳斯达克100 | `{bio_5d['QQQ']:+.2f}%` | `{bio_21d['QQQ']:+.2f}%` |
| `XLV` | 综合医疗现金牛 | `{bio_5d['XLV']:+.2f}%` | `{bio_21d['XLV']:+.2f}%` |
| `IBB` | 大中型生科 | `{bio_5d['IBB']:+.2f}%` | `{bio_21d['IBB']:+.2f}%` |
| `XBI` | 中小研发药企 | `{bio_5d['XBI']:+.2f}%` | `{bio_21d['XBI']:+.2f}%` |

## 5. 我的判断 vs 实际结果（金融嗅觉训练栏）

- **本周我的事前判断（待填写）**：
  - 对利率/宏观方向的直觉：_例如：10Y 美债利率在 {last_mac['DGS10']:.2f}% 附近震荡，短期高估值成长与中小生科是否承压？_
  - 对医药板块/重磅临床事件的关注点：_（可记录下周你关注的 FDA PDUFA 或三期读出）_
- **下周实际结果复盘（留白）**：_下周运行时对照实际涨跌填写，训练事前预判校准度。_
"""

    rel_md = f"reviews/{latest_dt}_weekly_review.md"
    save_text_to_drive(md, rel_md, append=False)
    return rel_md, ledger, summary_df


if __name__ == "__main__":
    do_refresh = "--refresh" in sys.argv
    rel_path, led, df_sum = generate_weekly_review(refresh=do_refresh)
    print(f"Weekly review saved & synced to Google Drive: Paper_Portfolio_America/{rel_path}")
    print("\n=== OOS & Weekly Scoreboard ===")
    print(df_sum.drop(columns=["Portfolio_ID"]).to_string(index=False))
    print("\n=== Prospective $100,000 Paper Ledger (Inception:", led["inception_date"], ") ===")
    for sym, info in led["positions"].items():
        print(f"  {sym:4s}: {info['shares']:4d} shares @ ${info['entry_price_usd']:7.2f} = ${info['entry_value_usd']:10,.2f} ({info['actual_weight']:.1%})")
    print(f"  CASH: ${led['cash_dtb3_usd']:,.2f} | Friction paid: ${led['inception_cost_usd']:.2f}")
