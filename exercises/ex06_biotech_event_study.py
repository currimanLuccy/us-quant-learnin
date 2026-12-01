"""第六课动手脚本：从 Google Drive 调取医药三物种数据，并提供可复用的临床/FDA 事件研究法 (Event Study CAR) 工具函数.

运行命令：
/home/antigravity/us-quant-learning/.venv/bin/python /home/antigravity/us-quant-learning/exercises/ex06_biotech_event_study.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_close_prices, load_dtb3_daily_rf


def run_event_study(
    stock_prices: pd.Series,
    bench_prices: pd.Series,
    event_date: str,
    est_window: tuple[int, int] = (-140, -21),
    evt_window: tuple[int, int] = (-20, 20),
) -> pd.DataFrame:
    """标准金融事件研究法（生统类比：间断时间序列 ITS）.

    用事件前清洁估计窗 [-140, -21] 拟合个股对行业基准（如 XBI）的正常关系：
        R_stock = alpha + beta * R_bench + eps
    然后在事件窗 [-20, +20] 计算每日异常收益 AR 与累计异常收益 CAR。
    ⚠️ 方法学红线：用现存个股做历史批量回测存在严重「幸存者偏差」（破产退市药企已消失）。
    """
    df = pd.concat([stock_prices.rename("Stock"), bench_prices.rename("Bench")], axis=1).dropna()
    ret = df.pct_change().dropna()

    # 定位事件日（若为非交易日则顺延至下一个交易日）
    pos = int(ret.index.searchsorted(pd.Timestamp(event_date)))
    if pos + est_window[0] < 0 or pos + evt_window[1] >= len(ret):
        raise ValueError(f"事件日 {event_date} 附近交易日样本不足。")

    est = ret.iloc[pos + est_window[0] : pos + est_window[1] + 1]
    fit = sm.OLS(est["Stock"], sm.add_constant(est["Bench"])).fit()

    evt = ret.iloc[pos + evt_window[0] : pos + evt_window[1] + 1].copy()
    evt["Rel_Day"] = np.arange(evt_window[0], evt_window[1] + 1)
    evt["Expected"] = fit.params["const"] + fit.params["Bench"] * evt["Bench"]
    evt["AR"] = evt["Stock"] - evt["Expected"]
    evt["CAR"] = evt["AR"].cumsum()
    return evt[["Rel_Day", "Stock", "Bench", "AR", "CAR"]]


if __name__ == "__main__":
    p = load_close_prices(["SPY", "XLV", "IBB", "XBI"], start="2006-02-06").dropna()
    rf = load_dtb3_daily_rf(start="2006-02-06").reindex(p.index).ffill().bfill()

    for label, start_dt in [
        ("全周期 (2006-02 至今)", "2006-02-06"),
        ("创新药黄金十年 (2015-07 高点至今)", "2015-07-01"),
        ("疫情高点以来 (2021-02 至今)", "2021-02-01"),
    ]:
        sub = p.loc[start_dt:]
        rows = []
        for sym in ["SPY", "XLV", "IBB", "XBI"]:
            r = sub[sym].pct_change().dropna()
            w = (1.0 + r).cumprod()
            dd = (w / w.cummax() - 1.0).min()
            ex = r - rf.reindex(r.index).ffill().bfill()
            rows.append(
                {
                    "ETF": sym,
                    "$100k变成": f"${w.iloc[-1] * 100_000:,.0f}",
                    "年化CAGR": f"{w.iloc[-1] ** (252 / len(r)) - 1:.2%}",
                    "夏普(扣DTB3)": round((ex.mean() * 252) / (ex.std() * np.sqrt(252)), 2),
                    "最大回撤": f"{dd:.1%}",
                }
            )
        print(f"\n=== 医药三物种体检：{label} ===")
        print(pd.DataFrame(rows).set_index("ETF").to_string())
