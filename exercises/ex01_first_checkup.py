"""第一课动手闯关：亲手打出你的第一张「美股资产体检化验单」.

运行命令（完整路径）：
/home/antigravity/us-quant-learning/.venv/bin/python /home/antigravity/us-quant-learning/exercises/ex01_first_checkup.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_close_prices, load_dtb3_daily_rf


def checkup_report(prices: pd.DataFrame, rf_daily: pd.Series) -> pd.DataFrame:
    """用最直观的 6 行公式，从复权收盘价算出四大核心体检指标."""
    daily_ret = prices.pct_change().dropna()
    rf_aligned = rf_daily.reindex(daily_ret.index).ffill().bfill()

    rows = []
    n_days = len(daily_ret)
    for col in daily_ret.columns:
        r = daily_ret[col]
        wealth = (1.0 + r).cumprod()               # $1 复权累计净值曲线
        dd = wealth / wealth.cummax() - 1.0        # 每日相对历史最高点的回撤

        # 计算最长连续「水下被套」交易日数（从跌破前高到重新创新高）
        is_underwater = dd < 0
        uw_groups = (~is_underwater).cumsum()
        max_uw_days = int(is_underwater.groupby(uw_groups).sum().max())

        cagr = float(wealth.iloc[-1] ** (252.0 / n_days) - 1.0)
        ann_vol = float(r.std(ddof=1) * np.sqrt(252.0))

        # 对比：正确扣除 DTB3 安慰剂基线 vs 错误地不扣无风险利率 (rf=0)
        ex_r = r - rf_aligned
        sharpe_true = float((ex_r.mean() * 252.0) / (ex_r.std(ddof=1) * np.sqrt(252.0)))
        sharpe_naive = float((r.mean() * 252.0) / ann_vol)

        rows.append(
            {
                "Ticker": col,
                "10万变成($)": f"${wealth.iloc[-1] * 100_000:,.0f}",
                "年化复利(CAGR)": f"{cagr:.2%}",
                "年化波动(Vol)": f"{ann_vol:.2%}",
                "夏普(扣DTB3)": round(sharpe_true, 2),
                "假夏普(不扣RF)": round(sharpe_naive, 2),
                "最大回撤(MaxDD)": f"{dd.min():.1%}",
                "最长被套(交易日)": max_uw_days,
            }
        )
    return pd.DataFrame(rows).set_index("Ticker")


if __name__ == "__main__":
    # =====================================================================
    # 🛠️ 动手任务区（只需改下面 2 处，保存后在终端运行即可！）
    # 任务 1：把 "GLD"（黄金）、"XLV"（成熟医疗）、"XBI"（中小研发药企）加进列表
    # 任务 2：先用 start_date = "2006-02-06"（XBI 上市日）跑全周期，
    #         再试试改成 "2020-01-01"，观察高利率时代 IEF 和 XBI 的最大回撤！
    # =====================================================================
    tickers = ["SPY", "IEF"]          # <-- TODO 1: 改成 ["SPY", "IEF", "GLD", "XLV", "XBI"]
    start_date = "2006-02-06"         # <-- TODO 2: 跑完一次后，试试改成 "2020-01-01"

    prices = load_close_prices(tickers, start=start_date).dropna()
    rf_daily = load_dtb3_daily_rf(start=start_date)

    print(f"\n=== 美股核心积木体检化验单 ({prices.index.min():%Y-%m-%d} -> {prices.index.max():%Y-%m-%d}, 共 {len(prices)} 个交易日) ===")
    report = checkup_report(prices, rf_daily)
    print(report.to_string())
    print("\n💡 提示：一年约有 252 个美股交易日（1000 个交易日 ≈ 被套整整 4 年！）。\n")
