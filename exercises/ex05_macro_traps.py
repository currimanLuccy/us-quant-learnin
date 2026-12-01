"""第五课动手脚本：从 Google Drive 调取 FRED 宏观与 SPY 数据，亲手验证「曲线倒挂」与「VIX≥30」择时陷阱.

运行命令：
/home/antigravity/us-quant-learning/.venv/bin/python /home/antigravity/us-quant-learning/exercises/ex05_macro_traps.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_close_prices, load_dtb3_daily_rf, load_fred_series


def summarize_curve(ret: pd.Series, rf: pd.Series, name: str) -> dict:
    wealth = (1.0 + ret).cumprod()
    dd = wealth / wealth.cummax() - 1.0
    ex = ret - rf.reindex(ret.index).ffill().bfill()
    return {
        "策略": name,
        "$100k终值": f"${wealth.iloc[-1] * 100_000:,.0f}",
        "年化CAGR": f"{wealth.iloc[-1] ** (252 / len(ret)) - 1:.2%}",
        "夏普(扣DTB3)": round((ex.mean() * 252) / (ex.std() * (252 ** 0.5)), 2),
        "最大回撤": f"{dd.min():.1%}",
    }


if __name__ == "__main__":
    macro = load_fred_series(["DTB3", "DGS10", "DGS2", "VIXCLS"], start="2004-01-01")
    spy = load_close_prices(["SPY"], start="2005-01-01")["SPY"].dropna()
    rf = load_dtb3_daily_rf(start="2005-01-01").reindex(spy.index).ffill().bfill()

    spy_ret = spy.pct_change().dropna()
    spread = (macro["DGS10"] - macro["DGS2"]).reindex(spy_ret.index).ffill()
    vix = macro["VIXCLS"].reindex(spy_ret.index).ffill()

    # 严格零前视偏差：t 日收盘看到信号，t+1 日才生效（shift(1)）
    sig_inv = (spread < 0).shift(1, fill_value=False).astype(bool)
    sig_vix30 = (vix >= 30).shift(1, fill_value=False).astype(bool)

    r_inv_cash = spy_ret.where(~sig_inv, rf.reindex(spy_ret.index))
    r_vix_cash = spy_ret.where(~sig_vix30, rf.reindex(spy_ret.index))

    df_out = pd.DataFrame(
        [
            summarize_curve(spy_ret, rf, "基准：死拿 100% SPY"),
            summarize_curve(r_inv_cash, rf, "陷阱1：曲线倒挂 (10Y-2Y<0) 次日躲进 DTB3"),
            summarize_curve(r_vix_cash, rf, "陷阱2：恐慌 (VIX≥30) 次日躲进 DTB3"),
        ]
    ).set_index("策略")

    print("\n=== 宏观择时反直觉验证 (2005-01 ~ 最新交易日，数据源：Google Drive) ===")
    print(df_out.to_string())
    print(f"\n倒挂日 SPY 年化均收益: {spy_ret[sig_inv].mean() * 252:.2%} (占 {sig_inv.mean():.1%} 交易日)")
    print(f"VIX≥30 次日 SPY 年化均收益: {spy_ret[sig_vix30].mean() * 252:.2%} (占 {sig_vix30.mean():.1%} 交易日)")
