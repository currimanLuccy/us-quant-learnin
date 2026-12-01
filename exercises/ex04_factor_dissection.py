"""第四课动手脚本：从 Google Drive 调取数据，给你的 55% QQQ 组合与医药 ETF 做六因子基因测序.

运行命令：
/home/antigravity/us-quant-learning/.venv/bin/python /home/antigravity/us-quant-learning/exercises/ex04_factor_dissection.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest import run_static_backtest
from src.data import load_close_prices
from src.drive_store import load_yaml_from_drive
from src.factors import load_fama_french_factors, run_factor_regression

if __name__ == "__main__":
    spec = load_yaml_from_drive("portfolios.yaml", force=False)
    my_cfg = spec["portfolios"]["my_first_allocation"]

    tickers = sorted(set(my_cfg["weights"].keys()) | {"XLV", "IBB", "XBI", "MTUM", "VLUE"})
    prices = load_close_prices(tickers, start="2005-01-01")
    ff_m = load_fama_french_factors("monthly", start="2005-01-01")

    # 1. 构造你的组合月度净收益
    my_p = prices[list(my_cfg["weights"].keys())].dropna()
    my_bt = run_static_backtest(my_p, my_cfg["weights"], rebalance=my_cfg["rebalance"], cost_bps=5.0)
    my_ret_m = my_bt.wealth.resample("ME").last().pct_change().dropna()

    # 2. 对比单资产与你的组合在 FF5+Mom 六因子下的基因指纹
    monthly_etf = prices[["XLV", "IBB", "XBI", "MTUM", "VLUE"]].resample("ME").last().pct_change()
    targets = {"我的组合": my_ret_m, **{c: monthly_etf[c].dropna() for c in monthly_etf.columns}}

    rows = []
    for name, s_ret in targets.items():
        res = run_factor_regression(s_ret, ff_m, model="FF5_MOM")
        row = {
            "标的": name,
            "年化Alpha": f"{res['alpha_ann']:+.2%}",
            "Alpha_t": round(res["alpha_tstat"], 2),
            "Adj_R2": f"{res['adj_r2']:.1%}",
        }
        for fk, b in res["betas"].items():
            row[fk] = f"{b:+.2f} (t={res['tstats'][fk]:.1f})"
        rows.append(row)

    print("\n=== Fama-French 六因子多元回归「基因测序单」(数据源: Google Drive Paper_Portfolio_America) ===")
    print(pd.DataFrame(rows).set_index("标的").to_string())
