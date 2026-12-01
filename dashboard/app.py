"""US Quant Learning Academy & Paper Portfolio Studio (Streamlit).

Designed for a biomedical statistician learning US equity investing & quantitative
portfolio construction from zero financial background, backed by real cached
market (yfinance), macro (FRED DTB3/DGS10/DGS2/CPI/VIX), and factor (Ken French) data.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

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
from src.factors import load_fama_french_factors, run_factor_regression
from src.metrics import compute_returns, drawdown_series, sharpe_ratio, summarize_performance, wealth_index

st.set_page_config(
    page_title="美股量化直觉实验室 & 模拟组合看板",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom CSS for clean typography and readable cards
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1280px; }
    .takeaway-box {
        padding: 1rem 1.25rem;
        border-radius: 10px;
        background: rgba(30, 132, 73, 0.08);
        border: 1px solid rgba(30, 132, 73, 0.28);
        margin-top: 0.75rem;
        margin-bottom: 0.75rem;
    }
    .analogy-box {
        padding: 0.9rem 1.15rem;
        border-radius: 10px;
        background: rgba(31, 78, 121, 0.08);
        border: 1px solid rgba(31, 78, 121, 0.25);
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_prices(tickers: tuple[str, ...], start: str = "2005-01-01") -> pd.DataFrame:
    return load_close_prices(list(tickers), start=start, end=None, align="outer")


@st.cache_data(show_spinner=False)
def get_dtb3_rf(start: str = "2005-01-01") -> pd.Series:
    return load_dtb3_daily_rf(start=start)


@st.cache_data(show_spinner=False)
def get_macro_data(start: str = "2004-01-01") -> pd.DataFrame:
    return load_fred_series(["DTB3", "DGS10", "DGS2", "CPIAUCSL", "VIXCLS"], start=start)


@st.cache_data(show_spinner=False)
def get_ff_monthly(start: str = "2005-01-01") -> pd.DataFrame:
    return load_fama_french_factors("monthly", start=start)


def load_portfolio_Specs() -> dict:
    from src.drive_store import load_yaml_from_drive

    return load_yaml_from_drive("portfolios.yaml", force=False)


def save_custom_portfolio_weights(weights: dict[str, float], rebalance: str, note: str) -> None:
    from src.drive_store import save_yaml_to_drive

    spec = load_portfolio_Specs()
    spec["portfolios"]["my_first_allocation"] = {
        "display_name": "我的第一份主动配置",
        "type": "static",
        "rebalance": rebalance,
        "description": note or "在交互式学习实验室中亲手设定的模拟组合。",
        "weights": {k: round(float(v), 4) for k, v in weights.items() if v > 0},
    }
    save_yaml_to_drive(spec, "portfolios.yaml")


def append_decision_journal(station: str, allocation_summary: str, thesis: str) -> Path:
    from src.drive_store import fetch_from_drive, save_text_to_drive

    reviews_dir = PROJECT_ROOT / "reviews"
    reviews_dir.mkdir(parents=True, exist_ok=True)
    today_str = dt.date.today().isoformat()
    log_path = reviews_dir / "decision_journal.md"
    fetch_from_drive("reviews/decision_journal.md", dest_path=log_path, force=False)
    if not log_path.exists():
        header = (
            "# 我的投资决策与金融直觉训练日志\n\n"
            "> 规则：每次调仓或学完一个模块，先写下**事前判断与理由**，后续用样本外真实走势检验自己对在哪、错在哪。\n\n"
        )
        log_path.write_text(header, encoding="utf-8")
    entry = (
        f"## {today_str} · {station}\n"
        f"- **模拟配置方案**：`{allocation_summary}`\n"
        f"- **我的事前判断与理由**：{thesis}\n"
        f"- **后续实际检验（留白待复盘）**：_待 1–4 周或下一模块回看填写_\n\n---\n\n"
    )
    save_text_to_drive(entry, "reviews/decision_journal.md", append=True)
    return log_path


ETF_CATALOG = {
    "SPY": ("标普500大盘", "美国最大的500家上市公司（苹果、微软、礼来等）", "股票引擎", "0.09%", "整个美股的核心基准（阳性对照），长期赚企业盈利增长的钱"),
    "QQQ": ("纳斯达克100", "偏重科技与成长巨头的100家非金融大公司", "高弹性股票", "0.20%", "科技含量高、涨跌弹性比SPY更大"),
    "IWM": ("罗素2000小盘", "美国排名1001–3000名的中小市值公司", "小盘股", "0.19%", "对本土经济和融资利率更敏感"),
    "IEF": ("7–10年美国国债", "美国财政部发行的中期国债组合（久期约7.5年）", "债券减震器", "0.15%", "经济衰退降息时往往上涨，充当股票组合的经典减震器"),
    "TLT": ("20年以上长期美债", "超长期美国国债（久期约16–17年）", "高弹性长债", "0.15%", "对利率极其敏感！降息大涨，但2022加息时暴跌48%"),
    "SHY": ("1–3年短期美债", "短期国债（久期约1.9年）", "短债准现金", "0.15%", "波动很小，但仍有约2年久期，2022急加息时跌了5.7%，不算绝对无风险"),
    "GLD": ("实物黄金ETF", "背后对应伦敦金库里的实物金条，不生利息", "危机/通胀对冲", "0.40%", "不产生现金流，但在货币超发、地缘动荡或央行购金潮中表现亮眼"),
    "XLV": ("标普医疗保健", "礼来、联合健康、强生、艾伯维等成熟医药与医保巨头", "防御型行业", "0.09%", "现金流稳健、人吃五谷都要看病，熊市往往比大盘抗跌"),
    "IBB": ("纳斯达克生物科技", "按市值加权的生科公司（安进、福泰、再生元权重高）", "大中型生科", "0.45%", "既有已盈利药企也有研发管线，波动居中"),
    "XBI": ("标普生物科技等权", "把上百家中小研发型药企按近乎等权重打包", "高风险研发药企", "0.35%", "大量公司尚无上市药品、靠融资烧钱做临床试验，对利率和FDA审批极敏感"),
}


# ---------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------
st.sidebar.title("🧭 美股量化学习导师")
mode = st.sidebar.radio(
    "选择工作台模式",
    [
        "🎓 互动闯关课堂 (零基础 6 站)",
        "💻 在线 Python 练功房 (直接改代码点运行)",
        "📊 模拟组合跟踪看板 & 周度复盘",
    ],
)

if mode.startswith("🎓"):
    station = st.sidebar.radio(
        "选择学习站点（建议按顺序）",
        [
            "第 0 站：从零认识积木（股/债/ETF/现金）",
            "第 1 站：怎么配第一份组合（60/40与再平衡）",
            "第 2 站：β 与 α 是啥（拆穿股神的照妖镜）",
            "第 3 站：每个因子怎么来的（六大因子解剖）",
            "第 4 站：看懂宏观天气与 11 行业冷暖",
            "第 5 站：医药生物主场（三物种与临床事件）",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "💡 **学习法**：每一站都按「先做预测 → 看真实数据揭晓 → 大白话+生统类比 → 亲手拉滑块 → 记下投资判断」推进。"
    )

    # =================================================================
    # STATION 0: Building Blocks from Scratch
    # =================================================================
    if station.startswith("第 0 站"):
        st.title("第 0 站：从零开始 — 我们买的到底是什么？怎么起步？")
        st.markdown(
            "先把所有复杂公式放一边。做美股投资和量化研究，第一步是搞清楚**手里最基础的 4 块积木各自赚什么钱**，以及为什么全世界都用 **ETF** 来搭组合。"
        )

        st.subheader("① 先猜一猜（零术语生活常识题）")
        with st.container(border=True):
            st.markdown(
                "**情景**：美国政府今天发了一张 **10 年期借条（国债）**，面值 **100 元**，写明每年固定给你 **2 元利息**（10 年到期还你 100 元）。\n\n"
                "你买到手刚半年，物价飞涨，美联储突然加息——市面上新发的 10 年期国债变成每年给 **5 元利息**了！"
                "这时你急用钱，想把手里这张「每年只给 2 元」的旧国债在市场上卖给别人，会发生什么？"
            )
            q0 = st.radio(
                "选出你的直觉判断：",
                [
                    "请选择…",
                    "A. 差不多还能卖 100 元——美国政府不赖账，国债是保本的",
                    "B. 必须打折亏本卖（比如跌到 77 元左右）——否则别人直接去买给 5 元的新国债了",
                    "C. 能涨到 100 元以上——加息说明利息高了，借条更值钱",
                ],
                key="q0_bond",
            )
            if q0 != "请选择…":
                if q0.startswith("B"):
                    st.success(
                        "✅ **完全正确！** 这就是金融里最重要的第一个直觉：**市场利率往上升，手里的旧债券价格就往下跌（跷跷板效应）**。"
                        "而且借条剩下的年限越长（金融叫「久期 Duration」越长），你要连续少拿好多年利息，打折幅度就越惨！"
                    )
                else:
                    st.warning(
                        "🔍 **再想一步**：如果你手里攥着 100 元现金，市场上新借条每年给 5 元，旧借条每年只给 2 元（持续近10年共少拿近30元利息），"
                        "除非旧借条的主人愿意**降价到约 77 元**把差价补给你，否则没人会接盘！所以**国债只有拿到期才保本，中途在市场上买卖每天都在涨跌**。"
                    )

        st.subheader("② 动手实验室：拉动美联储利率，亲眼看债券跷跷板（附：为什么不用 SHY 当无风险现金）")
        col_ctrl, col_chart = st.columns([1, 1.8])
        with col_ctrl:
            init_rate = 2.0
            new_rate = st.slider("市场最新利率 (%)", min_value=0.0, max_value=7.0, value=5.0, step=0.25)
            st.markdown(
                f"- 买入时票面利率：**{init_rate:.2f}%**\n"
                f"- 利率变化：**{new_rate - init_rate:+.2f}%**\n\n"
                "**为什么修正无风险利率用 FRED `DTB3` 而不是 `SHY`？**\n"
                "- `DTB3` 是 **3 个月国库券**（只剩 0.25 年就到期还本），加息 3% 价格几乎纹丝不动（仅波动约 -0.7%），立刻就能按新利率滚存；\n"
                "- `SHY` 是 **1–3 年期短债 ETF**（平均剩近 2 年），2022 年激进加息时真金白银跌了 **5.7%**，带有明显利率风险，不能当纯粹现金！"
            )
        with col_chart:
            durations = [("3个月国库券 (DTB3·真现金)", 0.25), ("1-3年短债 (SHY)", 1.9), ("7-10年中债 (IEF)", 7.5), ("20+年长债 (TLT)", 16.5)]
            dy = (new_rate - init_rate) / 100.0
            impacts = []
            for label, dur in durations:
                # Exact bond repricing for par coupon bond of maturity ~ T
                t_mat = max(dur, 0.25)
                c = init_rate / 100.0
                y = max(new_rate / 100.0, 0.0001)
                price_new = 100.0 * (c / y * (1.0 - (1.0 + y) ** (-t_mat)) + (1.0 + y) ** (-t_mat))
                impacts.append({"债券品种": label, "100元本金变为": round(price_new, 2), "涨跌幅(%)": round(price_new - 100.0, 2)})
            imp_df = pd.DataFrame(impacts)
            fig_bond = px.bar(
                imp_df,
                x="债券品种",
                y="涨跌幅(%)",
                text="涨跌幅(%)",
                color="涨跌幅(%)",
                color_continuous_scale=["#c0392b", "#bdc3c7", "#1e8449"],
                color_continuous_midpoint=0.0,
                title=f"当市场利率从 2.0% 变为 {new_rate:.2f}% 时，不同期限国债的即时价格涨跌",
            )
            fig_bond.update_traces(texttemplate="%{text:+.1f}%", textposition="outside")
            fig_bond.update_layout(height=360, yaxis_range=[-48, 45], coloraxis_showscale=False)
            st.plotly_chart(fig_bond, use_container_width=True)

        st.subheader("③ 扫盲卡片：美股三大指数与 ETF「乐高积木」目录")
        st.markdown(
            """
            <div class="analogy-box">
            🧬 <b>生物医学类比</b>：买单只股票就像押注某一个单基因靶点，一旦临床失败可能归零；
            而 <b>ETF（交易所交易基金）</b> 就像买进一整套经过质控的<b>标准化多基因 Panel</b>——你在美股账户里像买一股苹果股票一样输入 <code>SPY</code>，
            背后基金公司自动按权重帮你打包持有美国最大的 500 家公司，每年只收万分之九（0.09%）的管理费，倒闭的公司自动剔除、新崛起巨头自动纳入。
            </div>
            """,
            unsafe_allow_html=True,
        )
        cat_df = pd.DataFrame.from_dict(
            ETF_CATALOG,
            orient="index",
            columns=["中文简称", "里面装了什么", "组合角色", "年管理费", "底层赚钱逻辑与脾气"],
        )
        cat_df.index.name = "代码 (Ticker)"
        st.dataframe(cat_df, use_container_width=True)

        with st.expander("🛠️ 我平时怎么免费查一只 ETF、怎么拿数据开始做研究？（点开查看）"):
            st.markdown(
                "1. **查持仓与费率（免费网站）**：直接在浏览器搜 `etfdb.com/etf/SPY` 或基金官网（SPDR / iShares / Vanguard），重点看 3 个数：**Expense Ratio（年费率，越低越好，宽基 <0.15%）**、**Top 10 Holdings（前十大重仓股，防买重）**、**AUM（资产规模，>10亿美元流动性好）**。\n"
                "2. **拿价格数据（本项目 `src/data.py`）**：用 `yfinance` 拉取 `auto_adjust=True` 的**分红拆股复权收盘价**，自动存进 `data/cache/*.parquet`，本地秒读。\n"
                "3. **拿宏观与无风险利率（`FRED`）**：美联储圣路易斯分行官方免费库，拉 `DTB3`（3个月国库券利率）、`DGS10`（10年美债利率）、`VIXCLS`（恐慌指数）。"
            )

        st.markdown(
            """
            <div class="takeaway-box">
            🎯 <b>这对我做投资决策意味着什么？</b><br>
            1. 新手起步<b>永远先用低费率宽基/资产类别 ETF 搭骨架</b>，不要一上来押注单只个股。<br>
            2. 配债券前先看<b>期限（久期）</b>：想放稳健备用金选短库券（<code>DTB3</code>/<code>SGOV</code>/<code>BIL</code>）；想对冲股市衰退选 7–10 年中债（<code>IEF</code>）；买 20 年长债（<code>TLT</code>）等于在做高波动的利率押注！
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("💻 对照核心 Python 代码（免费拉取复权价格与 DTB3 无风险利率 · 6行）"):
            st.code(
                'from src.data import load_close_prices, load_dtb3_daily_rf\n\n'
                '# 1. 拉取分红拆股复权收盘价（自动缓存到 data/cache/*.parquet）\n'
                'prices = load_close_prices(["SPY", "IEF", "TLT", "GLD"], start="2005-01-01")\n'
                '# 2. 拉取美联储 3 个月国库券年化利率并折算为日无风险收益\n'
                'rf_daily = load_dtb3_daily_rf(start="2005-01-01").reindex(prices.index).ffill()',
                language="python",
            )

    # =================================================================
    # STATION 1: Asset Allocation & Rebalancing
    # =================================================================
    elif station.startswith("第 1 站"):
        st.title("第 1 站：怎么配第一份组合？（底盘配置与再平衡）")
        st.markdown(
            """
            <div class="analogy-box">
            📋 <b>先学会看金融「化验单」——评价任何组合只有这 4 个最基础指标</b>：<br>
            1. <b>年化复利收益 (CAGR)</b>：折算成平均每年连本带利涨百分之几（注意：先跌50%再涨50%是 100→50→75 亏25%，不是打平！）。<br>
            2. <b>年化波动率 (Ann_Vol, σ)</b>：就是<b>生统里的标准差 SD</b>，衡量过程颠簸程度。<br>
            3. <b>最大回撤 (Max_DD)</b>：<b>病程最深谷底</b>——从历史最高点一路跌到坑底最惨亏百分之几，决定你会不会中途崩溃割肉（脱落）。<br>
            4. <b>夏普比率 (Sharpe)</b>：就是<b>生统的信噪比 / 效应量 Cohen's d</b> = <code>(年化收益 - DTB3无风险利息) ÷ 年化波动率</code>。问的是「每多承受 1 份心跳颠簸，比躺买国库券多赚了几份净收益？」（大盘约 0.53，股债分散优秀配置约 0.63–0.70）。
            </div>
            """,
            unsafe_allow_html=True,
        )
        prices = get_prices(("SPY", "IEF", "TLT", "GLD"), start="2005-01-01").dropna()
        rf_daily = get_dtb3_rf(start="2005-01-01").reindex(prices.index).ffill().bfill()
        latest_dt = prices.index.max().strftime("%Y-%m-%d")

        st.subheader("① 先做决策预测（先猜再看真实回测！）")
        with st.container(border=True):
            st.markdown(
                f"假设 **2005 年初**给你 **$100,000**，一直拿到最新交易日（**{latest_dt}**，横跨 2008 金融危机、2020 疫情、2022 大加息），"
                "扣除单边 5 bp（万分之五）交易费、以 `DTB3` 为无风险利率："
            )
            c1, c2 = st.columns(2)
            with c1:
                q1a = st.radio(
                    "问题 1：哪个方案的「风险收益性价比（夏普比率）」最高？",
                    [
                        "请选择…",
                        "1A. 100% 全仓美股 SPY（股票长期涨最多）",
                        "1B. 经典 60% SPY + 40% IEF（每年再平衡）",
                        "1C. 四资产等权 25% SPY + 25% IEF + 25% TLT + 25% GLD（每年再平衡）",
                    ],
                )
            with c2:
                q1b = st.radio(
                    "问题 2：对于 60% SPY + 40% IEF，「永不再平衡」vs「每年再平衡」会怎样？",
                    [
                        "请选择…",
                        "2A. 永不再平衡赚得更多，但最大回撤也更深（因为涨得快的SPY权重一路膨胀到80%+）",
                        "2B. 每年再平衡赚得更多，且回撤更小",
                        "2C. 两者几乎完全一样",
                    ],
                )

            if q1a != "请选择…" or q1b != "请选择…":
                bt_spy = run_static_backtest(prices, {"SPY": 1.0}, rebalance="none", cost_bps=5.0, name="100% SPY")
                bt_6040 = run_static_backtest(prices, {"SPY": 0.6, "IEF": 0.4}, rebalance="annual", cost_bps=5.0, name="60/40 Annual")
                bt_6040_bh = run_static_backtest(prices, {"SPY": 0.6, "IEF": 0.4}, rebalance="none", cost_bps=5.0, name="60/40 Buy&Hold")
                bt_ew4 = run_static_backtest(prices, {"SPY": 0.25, "IEF": 0.25, "TLT": 0.25, "GLD": 0.25}, rebalance="annual", cost_bps=5.0, name="Equal-Weight 4")

                s_spy = summarize_backtest(bt_spy, rf=rf_daily)
                s_6040 = summarize_backtest(bt_6040, rf=rf_daily)
                s_6040_bh = summarize_backtest(bt_6040_bh, rf=rf_daily)
                s_ew4 = summarize_backtest(bt_ew4, rf=rf_daily)

                st.info(
                    f"📊 **真实数据揭晓（2005-01 至 {latest_dt}，无风险利率 = FRED DTB3）**：\n"
                    f"- **四资产等权 (1C)**：夏普 **{s_ew4['Sharpe']:.2f}**（最高！），年化复利 **{s_ew4['CAGR']:.2%}**，最大回撤仅 **{s_ew4['Max_DD']:.1%}**\n"
                    f"- **经典 60/40 年度再平衡 (1B)**：夏普 **{s_6040['Sharpe']:.2f}**，年化复利 **{s_6040['CAGR']:.2%}**，最大回撤 **{s_6040['Max_DD']:.1%}**\n"
                    f"- **100% SPY 全仓美股 (1A)**：年化复利最高（**{s_spy['CAGR']:.2%}**），但 2008 年最大回撤高达 **{s_spy['Max_DD']:.1%}**（10万跌剩4.5万！），夏普 **{s_spy['Sharpe']:.2f}**\n"
                    f"- **再平衡真相**：`60/40` 如果永不再平衡，2008 年初刚起步不久漂移尚小，但到今天 `SPY` 权重已自动膨胀到 **{bt_6040_bh.weights_history['SPY'].iloc[-1]:.1%}**！"
                    f"虽然牛市顺风让它历史年化更高（{s_6040_bh['CAGR']:.2%} vs {s_6040['CAGR']:.2%}），但组合年化波动率升至 {s_6040_bh['Ann_Vol']:.2%}，且**如今已变成近九成股票仓位**，未来一旦再遇大熊市，回撤风险将远超初始 60/40——**再平衡的本质是「把失控的风险拉回原位」**。"
                )

        st.subheader("② 亲手配你的 $100,000 模拟组合（支持样本内 IS / 样本外 OOS 切换）")
        c_left, c_right = st.columns([1, 2.2])
        with c_left:
            w_spy = st.slider("美股大盘 SPY (%)", 0, 100, 55, 5)
            w_ief = st.slider("中期美债 IEF (%)", 0, 100, 25, 5)
            w_tlt = st.slider("长期美债 TLT (%)", 0, 100, 5, 5)
            w_gld = st.slider("实物黄金 GLD (%)", 0, 100, 15, 5)
            w_cash = max(0, 100 - (w_spy + w_ief + w_tlt + w_gld))
            st.caption(f"自动补齐/归一化：若四项之和 < 100%，剩余 **{w_cash}%** 放入 `DTB3` 国库券现金；若 > 100% 则按比例缩放到 100%（不加杠杆）。")

            reb_choice = st.selectbox(
                "再平衡规则",
                [("annual", "每年末再平衡"), ("quarterly", "每季末再平衡"), ("monthly", "每月末再平衡"), ("threshold_5pct", "偏离超 5% 触发再平衡"), ("none", "永不再平衡 (观察漂移)")],
                format_func=lambda x: x[1],
            )[0]
            period_choice = st.radio(
                "回测检验区间",
                [
                    ("full", f"全周期 (2005-01 ~ {latest_dt})"),
                    ("is", "样本内 IS (2005-01 ~ 2017-12)"),
                    ("oos", f"样本外 OOS (2018-01 ~ {latest_dt})"),
                ],
                format_func=lambda x: x[1],
            )[0]
            cost_bps = st.slider("单边交易成本 (bps, 5bp=0.05%)", 0.0, 25.0, 5.0, 1.0)

        with c_right:
            raw_sum = w_spy + w_ief + w_tlt + w_gld
            if raw_sum == 0:
                weights_dict = {"RF_DTB3": 1.0}
            elif raw_sum < 100:
                weights_dict = {"SPY": w_spy / 100, "IEF": w_ief / 100, "TLT": w_tlt / 100, "GLD": w_gld / 100, "RF_DTB3": w_cash / 100}
            else:
                weights_dict = {"SPY": w_spy / raw_sum, "IEF": w_ief / raw_sum, "TLT": w_tlt / raw_sum, "GLD": w_gld / raw_sum}
            weights_dict = {k: v for k, v in weights_dict.items() if v > 0}

            if period_choice == "is":
                sub_p = prices.loc[:"2017-12-31"]
            elif period_choice == "oos":
                sub_p = prices.loc["2018-01-01":]
            else:
                sub_p = prices

            sub_rf = rf_daily.reindex(sub_p.index).ffill().bfill()
            extra_df = pd.DataFrame({"RF_DTB3": sub_rf}, index=sub_p.index)

            my_bt = run_static_backtest(sub_p, weights_dict, rebalance=reb_choice, cost_bps=cost_bps, name="我的配置", extra_returns=extra_df)
            spy_bt = run_static_backtest(sub_p, {"SPY": 1.0}, rebalance="none", cost_bps=cost_bps, name="100% SPY 基准")
            b6040_bt = run_static_backtest(sub_p, {"SPY": 0.6, "IEF": 0.4}, rebalance="annual", cost_bps=cost_bps, name="经典 60/40")

            m_my = summarize_backtest(my_bt, rf=sub_rf, benchmark_returns=spy_bt.net_returns)
            m_spy = summarize_backtest(spy_bt, rf=sub_rf)
            m_6040 = summarize_backtest(b6040_bt, rf=sub_rf)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("最终资产 ($100k起步)", f"${my_bt.wealth.iloc[-1] * 100_000:,.0f}", f"年化 {m_my['CAGR']:.2%}")
            k2.metric("夏普比率 (扣DTB3)", f"{m_my['Sharpe']:.2f}", f"vs SPY {m_spy['Sharpe']:.2f}")
            k3.metric("最大回撤 (最惨跌幅)", f"{m_my['Max_DD']:.1%}", f"vs SPY {m_spy['Max_DD']:.1%}", delta_color="inverse")
            k4.metric("年均换手成本拖累", f"{m_my['Ann_Cost_Drag']*100:.2f}%/年", f"年换手 {m_my['Ann_Turnover']:.1%}")

            fig_w = go.Figure()
            fig_w.add_trace(go.Scatter(x=my_bt.wealth.index, y=my_bt.wealth * 100_000, name="我的配置", line=dict(width=2.6, color="#1e8449")))
            fig_w.add_trace(go.Scatter(x=b6040_bt.wealth.index, y=b6040_bt.wealth * 100_000, name="经典 60/40", line=dict(width=1.8, dash="dot", color="#d35400")))
            fig_w.add_trace(go.Scatter(x=spy_bt.wealth.index, y=spy_bt.wealth * 100_000, name="100% SPY", line=dict(width=1.8, color="#1f4e79")))
            fig_w.update_layout(title="$100,000 累计净值对比（对数坐标，已扣交易成本）", yaxis_type="log", yaxis_title="Portfolio Value ($)", height=340, margin=dict(t=40, b=20))
            st.plotly_chart(fig_w, use_container_width=True)

            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(x=my_bt.drawdown.index, y=my_bt.drawdown * 100, name="我的配置回撤", fill="tozeroy", line=dict(color="#1e8449", width=1.6)))
            fig_dd.add_trace(go.Scatter(x=spy_bt.drawdown.index, y=spy_bt.drawdown * 100, name="SPY 回撤", line=dict(color="#1f4e79", width=1.3)))
            fig_dd.update_layout(title="水下回撤对比 (%) —— 你在危机底部能不能拿得住？", yaxis_title="Drawdown (%)", height=250, margin=dict(t=35, b=20))
            st.plotly_chart(fig_dd, use_container_width=True)

        st.subheader("③ 把你的第一份配置决策存入 `portfolios.yaml` 与 `reviews/`")
        with st.form("save_station1_decision"):
            alloc_str = ", ".join(f"{k}:{v:.0%}" for k, v in weights_dict.items())
            st.markdown(f"当前待保存配方：`{alloc_str}`（再平衡：`{reb_choice}`）")
            thesis_txt = st.text_area(
                "写下你为什么这样配（事前理由）：",
                placeholder="例如：我不希望在类似2008年危机时回撤超过30%导致心态崩盘，所以保留55%美股吃长期增长，配25%中债+15%黄金对冲衰退和通胀冲击…",
            )
            submitted = st.form_submit_button("💾 保存到模拟组合配置 & 记入复盘日志")
            if submitted:
                etf_only = {k: v for k, v in weights_dict.items() if k != "RF_DTB3"}
                if etf_only:
                    tot = sum(etf_only.values())
                    save_custom_portfolio_weights({k: v / tot for k, v in etf_only.items()}, reb_choice, thesis_txt)
                log_file = append_decision_journal("第 1 站：底盘配置", f"{alloc_str} | reb={reb_choice}", thesis_txt or "首次底盘配置体验")
                st.success(f"已更新 `portfolios.yaml` 并记入 `{log_file}`！后续可在「模拟组合跟踪看板」持续检验。")

        with st.expander("💻 对照核心 Python 代码（零前视偏差回测 60/40 并算夏普与最大回撤 · 6行）"):
            st.code(
                'from src.backtest import run_static_backtest, summarize_backtest\n\n'
                'bt_6040 = run_static_backtest(\n'
                '    prices, weights={"SPY": 0.60, "IEF": 0.40}, rebalance="annual", cost_bps=5.0\n'
                ')  # 内部严格执行 t 日收盘信号 -> t+1 日成交，扣除单边 5bp 摩擦\n'
                'stats = summarize_backtest(bt_6040, rf=rf_daily)  # 输出 CAGR, Ann_Vol, Sharpe, Max_DD',
                language="python",
            )

    # =================================================================
    # STATION 2: Beta vs Alpha
    # =================================================================
    elif station.startswith("第 2 站"):
        st.title("第 2 站：β（贝塔）与 α（阿尔法）到底是啥？")
        st.markdown(
            """
            <div class="analogy-box">
            🧬 <b>生物统计秒懂类比（一元线性回归调整混杂）</b>：<br>
            某科室宣称「我们的新疗法让患者康复率高达 80%！」——你作为统计学家第一反应一定是问：<b>「你们收治的是轻症患者还是重症患者（基线混杂）？对照组是多少？」</b><br><br>
            投资里完全一样！有人吹嘘「我去年赚了 28%」，当那年标普 500（<code>SPY</code>）自己就涨了 25% 时，我们把他的月度超额收益 $Y = R_i - R_f$ 对大盘超额收益 $X = R_{\\text{SPY}} - R_f$ 做一条最简单的直线回归：<br>
            $$R_i - R_f = \\alpha + \\beta (R_{\\text{SPY}} - R_f) + \\varepsilon$$
            • <b>斜率 $\\beta$（贝塔 = 搭大盘顺风车的暴露）</b>：大盘每涨跌 1%，你跟着涨跌 $\\beta\\%$。$\\beta = 1.3$ 只是放大了大盘波动，免费买指数就能拿到，不值高额管理费。<br>
            • <b>截距 $\\alpha$（阿尔法 = 扣除大盘顺风车后的净疗效）</b>：大盘不涨不跌时，你每年还能不能多赚？<b>真正的选股/择时本事叫 $\\alpha$，但现实中超过 85% 的高收费主动基金扣费后 $\\alpha < 0$！</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ff_m = get_ff_monthly("2005-01-01")
        ab_tickers = ("QQQ", "XLV", "IBB", "XBI", "IWM", "TLT", "GLD", "XLK", "XLE", "XLU", "USMV", "MTUM", "VLUE", "QUAL")
        p_ab = get_prices(("SPY",) + ab_tickers, start="2005-01-01")
        m_prices = p_ab.resample("ME").last()
        m_rets = m_prices.pct_change(fill_method=None).dropna(how="all")

        col1, col2 = st.columns([1, 2.2])
        with col1:
            target_sym = st.selectbox("选择要放进「照妖镜」检验的 ETF", list(ab_tickers), index=0)
            win_choice = st.radio("分析时段", ["全样本 (2005至今)", "低利率十年 (2010–2019)", "疫情与高利率期 (2020至今)"])
            if win_choice.startswith("低利率"):
                sub_m = m_rets.loc["2010-01-01":"2019-12-31"]
            elif win_choice.startswith("疫情"):
                sub_m = m_rets.loc["2020-01-01":]
            else:
                sub_m = m_rets

            rf_m = ff_m["RF"].reindex(sub_m.index).ffill().fillna(0.0)
            df_reg = pd.DataFrame(
                {
                    "Asset_Ex": sub_m[target_sym] - rf_m,
                    "SPY_Ex": sub_m["SPY"] - rf_m,
                }
            ).dropna()

            # Simple OLS + HAC via statsmodels
            import statsmodels.api as sm

            X_mat = sm.add_constant(df_reg["SPY_Ex"])
            ols_fit = sm.OLS(df_reg["Asset_Ex"], X_mat).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
            beta_val = float(ols_fit.params["SPY_Ex"])
            alpha_m = float(ols_fit.params["const"])
            alpha_ann = (1.0 + alpha_m) ** 12 - 1.0
            alpha_p = float(ols_fit.pvalues["const"])
            r2_val = float(ols_fit.rsquared)

            st.metric("市场暴露斜率 β (Beta)", f"{beta_val:.2f}", "SPY涨10%时跟涨约 " + f"{beta_val*10:.1f}%")
            st.metric(
                "年化超额截距 α (Alpha)",
                f"{alpha_ann:+.2%}",
                f"HAC p = {alpha_p:.3f} ({'统计显著!' if alpha_p < 0.05 else '与0无显著差异(可能是噪声)'})",
            )
            st.metric("大盘解释度 R²", f"{r2_val:.1%}", f"剩余 {1-r2_val:.1%} 是行业/特质波动")

        with col2:
            x_grid = np.linspace(df_reg["SPY_Ex"].min(), df_reg["SPY_Ex"].max(), 100)
            y_hat = alpha_m + beta_val * x_grid
            fig_sc = go.Figure()
            fig_sc.add_trace(
                go.Scatter(
                    x=df_reg["SPY_Ex"] * 100,
                    y=df_reg["Asset_Ex"] * 100,
                    mode="markers",
                    name="月度超额收益点",
                    marker=dict(size=7, opacity=0.65, color="#2874a6"),
                    text=[d.strftime("%Y-%m") for d in df_reg.index],
                    hovertemplate="月份: %{text}<br>SPY超额: %{x:.2f}%<br>" + target_sym + "超额: %{y:.2f}%<extra></extra>",
                )
            )
            fig_sc.add_trace(
                go.Scatter(
                    x=x_grid * 100,
                    y=y_hat * 100,
                    mode="lines",
                    name=f"回归线 (β={beta_val:.2f}, 年化α={alpha_ann:+.1%})",
                    line=dict(color="#c0392b", width=2.8),
                )
            )
            fig_sc.update_layout(
                title=f"{target_sym} vs SPY 月度超额收益回归（共 {len(df_reg)} 个月）",
                xaxis_title="SPY 月度超额收益 (%)",
                yaxis_title=f"{target_sym} 月度超额收益 (%)",
                height=430,
            )
            st.plotly_chart(fig_sc, use_container_width=True)

        st.markdown(
            """
            <div class="takeaway-box">
            🎯 <b>这对我做投资决策意味着什么？</b><br>
            1. <b>不要为纯 $\\beta$ 付高昂管理费</b>：如果一个策略或基金 $R^2 > 85\\%$、$\\beta = 1.2$、$\\alpha \\approx 0$，它只是暗中放大了大盘仓位，你自己买低费率 <code>SPY</code>/<code>QQQ</code> 就行。<br>
            2. 试着在上面切换 <code>XLV</code>（医疗，$\\beta \\approx 0.72$ 防御型）、<code>XBI</code>（小生科，$\\beta \\approx 1.15$ 但 $R^2$ 很低，说明有大量临床/利率特质波动）、<code>TLT</code>（长债，低利率期 $\\beta < 0$ 负相关对冲）。
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("💻 对照核心 Python 代码（statsmodels 一元线性回归求 α 与 β · 6行）"):
            st.code(
                'import statsmodels.api as sm\n\n'
                'y = monthly_ret["QQQ"] - rf_monthly                 # 因变量：标的月超额收益\n'
                'X = sm.add_constant(monthly_ret["SPY"] - rf_monthly)  # 自变量：1 + 大盘月超额收益\n'
                'fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})\n'
                'alpha_ann, beta = (1 + fit.params["const"]) ** 12 - 1, fit.params["SPY"]',
                language="python",
            )

    # =================================================================
    # STATION 3: Where Factors Come From
    # =================================================================
    elif station.startswith("第 3 站"):
        st.title("第 3 站：每个「因子」是怎么来的、到底是什么？")
        st.markdown(
            "刚才第 2 站只调整了「大盘 `Mkt-RF`」这一个变量。但经济学家 Eugene Fama、Kenneth French 等人发现："
            "**很多所谓的选股大师，其实并没有神奇预测力，他们只是长期偏爱买某几类共同特征的股票**——把这些特征抽出来作为多元回归的协变量，就是**因子（Factors）**。"
        )

        factor_cards = pd.DataFrame(
            [
                ("市场 Market (Mkt-RF)", "买全部股票 vs 存3个月国库券", "风险补偿：经济衰退、失业时股票一起暴跌的心理折磨补偿", "SPY / VTI"),
                ("规模 Size (SMB)", "买小市值公司 vs 买大巨头", "风险补偿：小公司融资难、寒冬易破产（注：过去15年美股科技巨头虹吸，小盘因子表现疲弱）", "IWM"),
                ("价值 Value (HML)", "买低市净率/低估值便宜股 vs 买高估值明星股", "风险+行为双重来源：便宜公司往往身处困境让人不敢拿；同时散户容易对明星成长股过度乐观给太贵估值", "VLUE / VTV"),
                ("动量 Momentum (Mom)", "买过去6–12个月涨最好的（跳过近1个月）vs 跌最惨的", "行为偏误：投资者对重大好消息起初反应不足，随后又羊群追涨（代价：市场急转弯时会发生猛烈动量崩盘）", "MTUM"),
                ("质量 Quality (RMW)", "买高利润率、现金流稳、低负债好公司 vs 烧钱垃圾股", "行为偏误：人们迷恋「翻十倍彩票型亏损股」而高估垃圾股，反而让无聊但稳健赚钱的好公司长期性价比更高", "QUAL"),
                ("低波动 Low-Vol", "买历史波动率最低的股票 vs 上蹿下跳的高波动股", "制度与行为异象：公募基金不准加杠杆，为了跑赢同行扎堆抢高弹性股票，把稳健低波股冷落出了高夏普", "USMV"),
            ],
            columns=["因子名称", "具体买什么 vs 避开什么", "为什么长期存在？（赚谁的钱 / 为什么没失效）", "代表美股 ETF"],
        )
        st.dataframe(factor_cards, use_container_width=True, hide_index=True)

        ff_m = get_ff_monthly("2005-01-01")
        st.subheader("① 真实历史检验：Ken French 多空因子累计净值（2005 至今）")
        st.caption("注：下图是学术界标准的「多空纯因子（做多该特征前30%股票 + 做空后30%股票）」。你会立刻看到：**没有任何一个因子是每年稳赚的提款机**——正因为它会连续几年跑输折磨人，大多数人坚持不住，溢价才没有被套利消灭！")
        fac_wealth = (1.0 + ff_m[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]]).cumprod()
        fig_f = px.line(
            fac_wealth,
            title="Ken French 六大纯因子累计表现（$1 起步，月度数据）",
            labels={"value": "Cumulative Growth ($)", "Date": "日期", "variable": "因子"},
        )
        fig_f.update_layout(height=370)
        st.plotly_chart(fig_f, use_container_width=True)

        st.subheader("② 多元混杂「剥洋葱」实验：从 CAPM → FF3 → FF5+Mom 看 α 怎么现原形")
        test_etfs = ("VLUE", "MTUM", "QUAL", "USMV", "QQQ", "IWM", "XLV", "IBB", "XBI")
        p_fac = get_prices(test_etfs, start="2005-01-01").resample("ME").last().pct_change(fill_method=None)

        c_f1, c_f2 = st.columns([1, 2])
        with c_f1:
            sel_etf = st.selectbox("选择要解剖因子基因的 ETF", list(test_etfs), index=2)
            r_series = p_fac[sel_etf].dropna()
            res_capm = run_factor_regression(r_series, ff_m, model="CAPM")
            res_ff3 = run_factor_regression(r_series, ff_m, model="FF3")
            res_ff6 = run_factor_regression(r_series, ff_m, model="FF5_MOM")

            alpha_cmp = pd.DataFrame(
                [
                    {"模型": "1. CAPM (只控大盘)", "年化 α": f"{res_capm['alpha_ann']:+.2%}", "α 的 t 值": round(res_capm["alpha_tstat"], 2), "Adj R²": f"{res_capm['adj_r2']:.1%}"},
                    {"模型": "2. FF3 (+规模/价值)", "年化 α": f"{res_ff3['alpha_ann']:+.2%}", "α 的 t 值": round(res_ff3["alpha_tstat"], 2), "Adj R²": f"{res_ff3['adj_r2']:.1%}"},
                    {"模型": "3. FF5+Mom (全6因子)", "年化 α": f"{res_ff6['alpha_ann']:+.2%}", "α 的 t 值": round(res_ff6["alpha_tstat"], 2), "Adj R²": f"{res_ff6['adj_r2']:.1%}"},
                ]
            )
            st.table(alpha_cmp)

        with c_f2:
            b_df = pd.DataFrame(
                {
                    "因子": list(res_ff6["betas"].keys()),
                    "回归系数 (因子暴露 β)": list(res_ff6["betas"].values()),
                    "HAC t统计量": [round(v, 2) for v in res_ff6["tstats"].values()],
                }
            )
            fig_b = px.bar(
                b_df,
                x="因子",
                y="回归系数 (因子暴露 β)",
                text="HAC t统计量",
                color="回归系数 (因子暴露 β)",
                color_continuous_scale=["#c0392b", "#bdc3c7", "#1f4e79"],
                color_continuous_midpoint=0.0,
                title=f"{sel_etf} 的六因子指纹图（柱顶数字为 Newey-West HAC t 值，|t|>2 显著）",
            )
            fig_b.update_traces(texttemplate="t=%{text}", textposition="outside")
            fig_b.update_layout(height=360, coloraxis_showscale=False)
            st.plotly_chart(fig_b, use_container_width=True)

        with st.expander("💻 对照核心 Python 代码（Fama-French 六因子多元回归归因 · 5行）"):
            st.code(
                'from src.factors import load_fama_french_factors, run_factor_regression\n\n'
                'ff_monthly = load_fama_french_factors("monthly", start="2005-01-01")\n'
                'res = run_factor_regression(monthly_ret["XBI"], ff_monthly, model="FF5_MOM")\n'
                'print(res["alpha_ann"], res["betas"], res["tstats"])',
                language="python",
            )

    # =================================================================
    # STATION 4: Macro Regimes & 11 Sectors
    # =================================================================
    elif station.startswith("第 4 站"):
        st.title("第 4 站：看懂宏观「天气预报」与 11 个行业冷暖")
        macro = get_macro_data("2004-01-01")
        sectors = ("XLK", "XLV", "XLF", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "SPY")
        sec_names = {
            "XLK": "XLK 科技(进攻)",
            "XLY": "XLY 可选消费(进攻)",
            "XLF": "XLF 金融(周期)",
            "XLE": "XLE 能源(通胀/周期)",
            "XLI": "XLI 工业(周期)",
            "XLB": "XLB 原材料(周期)",
            "XLV": "XLV 医疗保健(防御)",
            "XLP": "XLP 必选消费(防御)",
            "XLU": "XLU 公用事业(防御/类债)",
            "SPY": "SPY 标普大盘基准",
        }
        p_sec = get_prices(sectors, start="2005-01-01").dropna()

        # Monthly macro regime classification (using 1-month lagged CPI to avoid look-ahead!)
        m_sec_ret = p_sec.resample("ME").last().pct_change(fill_method=None).dropna()
        cpi_m = macro["CPIAUCSL"].dropna().resample("ME").last()
        cpi_yoy_lagged = cpi_m.pct_change(12, fill_method=None).shift(1) * 100.0  # 1-month publication lag!
        vix_m = macro["VIXCLS"].resample("ME").mean()
        spread_10_2 = (macro["DGS10"] - macro["DGS2"]).resample("ME").last()
        dtb3_m = macro["DTB3"].resample("ME").last()

        macro_m = pd.DataFrame(
            {
                "CPI_YoY_Lag1M": cpi_yoy_lagged,
                "VIX_Avg": vix_m,
                "Term_Spread_10Y2Y": spread_10_2,
                "DTB3": dtb3_m,
            }
        ).reindex(m_sec_ret.index).ffill()

        st.markdown(
            "**4 个最核心的免费宏观仪表（来自美联储 FRED）**：\n"
            "- **短期利率 `DTB3`**：美联储加息/降息的水龙头；\n"
            "- **期限利差 `DGS10 - DGS2`（10年减2年国债利率）**：正常情况下借10年利息高于2年（利差 > 0）；一旦**倒挂（< 0）**，往往预示市场预期未来经济衰退被迫降息；\n"
            "- **通胀同比 `CPIAUCSL YoY`**：⚠️ **方法学铁律**：美国劳工部每月月中旬才公布上月 CPI，所以下面所有分析严格对 CPI **滞后 1 个月**，绝不偷看未来数据；\n"
            "- **恐慌指数 `VIXCLS`**：期权市场隐含的未来30天标普波动率，平时 12–18，>25 代表市场显著恐慌。"
        )

        fig_mac = go.Figure()
        fig_mac.add_trace(go.Scatter(x=macro_m.index, y=macro_m["CPI_YoY_Lag1M"], name="CPI 通胀同比 (%, 滞后1月)", line=dict(color="#c0392b", width=2)))
        fig_mac.add_trace(go.Scatter(x=macro_m.index, y=macro_m["DTB3"], name="3个月国库券利率 DTB3 (%)", line=dict(color="#1f4e79", width=2)))
        fig_mac.add_trace(go.Scatter(x=macro_m.index, y=macro_m["Term_Spread_10Y2Y"], name="10Y-2Y 期限利差 (%)", line=dict(color="#1e8449", width=1.8, dash="dot")))
        fig_mac.add_hline(y=0, line_dash="solid", line_color="gray")
        fig_mac.update_layout(title="2005 至今美国三大宏观水位（通胀 vs 短期利率 vs 收益率曲线利差）", height=330, margin=dict(t=40, b=20))
        st.plotly_chart(fig_mac, use_container_width=True)

        regime_filter = st.radio(
            "切换宏观天气，看 9 大行业谁抗揍、谁领跑（年化平均超额表现 vs SPY）：",
            [
                "🌤️ 温和低通胀期 (CPI < 3% 且 VIX < 22)",
                "🔥 高通胀冲击期 (CPI ≥ 3.5%)",
                "⚡ 市场恐慌避险期 (月均 VIX ≥ 25)",
            ],
            horizontal=True,
        )
        if regime_filter.startswith("🌤️"):
            mask = (macro_m["CPI_YoY_Lag1M"] < 3.0) & (macro_m["VIX_Avg"] < 22.0)
        elif regime_filter.startswith("🔥"):
            mask = macro_m["CPI_YoY_Lag1M"] >= 3.5
        else:
            mask = macro_m["VIX_Avg"] >= 25.0

        sub_sec = m_sec_ret.loc[mask]
        rel_ann = ((sub_sec.sub(sub_sec["SPY"], axis=0)).mean() * 12.0 * 100.0).drop("SPY")
        rel_df = pd.DataFrame(
            {"行业": [sec_names[k] for k in rel_ann.index], "相对SPY年化超额 (%)": rel_ann.values}
        ).sort_values("相对SPY年化超额 (%)", ascending=True)

        fig_sec = px.bar(
            rel_df,
            x="相对SPY年化超额 (%)",
            y="行业",
            orientation="h",
            color="相对SPY年化超额 (%)",
            color_continuous_scale=["#c0392b", "#bdc3c7", "#1e8449"],
            color_continuous_midpoint=0.0,
            text="相对SPY年化超额 (%)",
            title=f"{regime_filter}（共命中 {int(mask.sum())} 个月）—— 各行业相对 SPY 年化超额收益",
        )
        fig_sec.update_traces(texttemplate="%{text:+.1f}%", textposition="outside")
        fig_sec.update_layout(height=400, coloraxis_showscale=False)
        st.plotly_chart(fig_sec, use_container_width=True)

        with st.expander("💻 对照核心 Python 代码（FRED 宏观拉取 + CPI 严格滞后1月防泄漏 · 6行）"):
            st.code(
                'from src.data import load_fred_series\n\n'
                'macro = load_fred_series(["DTB3", "DGS10", "DGS2", "CPIAUCSL", "VIXCLS"], start="2004-01-01")\n'
                'cpi_yoy_lag1 = macro["CPIAUCSL"].resample("ME").last().pct_change(12).shift(1) * 100\n'
                'term_spread = (macro["DGS10"] - macro["DGS2"]).resample("ME").last()\n'
                'high_inf_months = sector_monthly_ret.loc[cpi_yoy_lag1 >= 3.5]',
                language="python",
            )

    # =================================================================
    # STATION 5: Biotech & Event Study
    # =================================================================
    elif station.startswith("第 5 站"):
        st.title("第 5 站：回到你的医学主场 — 医药三物种与临床/FDA 事件冲击")
        p_bio = get_prices(("SPY", "XLV", "IBB", "XBI"), start="2006-02-06").dropna()
        rf_bio = get_dtb3_rf(start="2006-02-06").reindex(p_bio.index).ffill().bfill()

        st.markdown(
            "同样叫「买医药」，美股这三只代表性 ETF 其实是**完全不同的三个物种**：\n"
            "- **`XLV`（大盘综合医疗）**：礼来、联合健康、强生、艾伯维——有成熟重磅药现金流和医保收费，旱涝保收，像**三甲医院成熟大科室**；\n"
            "- **`IBB`（市值加权生科）**：福泰（Vertex）、安进、再生元占大头——商业化成功的生科龙头带队；\n"
            "- **`XBI`（等权中小生科）**：上百家市值几十亿甚至几亿美元的 Biotech 平均分权重——大量公司只有 Phase 2/3 管线、没有营业收入、靠融资烧钱。**金融本质：远期才有现金流的「超长久期资产」+ 二元临床胜负彩票**！"
        )

        sum_bio = summarize_performance(p_bio, benchmark="SPY", rf=rf_bio)[
            ["CAGR", "Ann_Vol", "Sharpe", "Max_DD", "Max_UW_Days", "Corr_Bench"]
        ]
        st.dataframe(
            sum_bio.style.format(
                {"CAGR": "{:.2%}", "Ann_Vol": "{:.2%}", "Sharpe": "{:.2f}", "Max_DD": "{:.1%}", "Max_UW_Days": "{:d}", "Corr_Bench": "{:.2f}"}
            ),
            use_container_width=True,
        )

        w_bio = wealth_index(compute_returns(p_bio))
        fig_bio = px.line(
            w_bio,
            log_y=True,
            title="2006 至今 XLV vs IBB vs XBI vs SPY 复权总回报（对数坐标，注意 2021–2023 加息周期 XBI 腰斩超 60%！）",
        )
        fig_bio.update_layout(height=360)
        st.plotly_chart(fig_bio, use_container_width=True)

        st.subheader("🧪 临床 III 期读出 / FDA PDUFA 事件研究模拟器（Event Study ↔ 间断时间序列 ITS）")
        c_e1, c_e2 = st.columns([1, 2])
        with c_e1:
            prior_prob = st.slider("市场在读出前隐含的成功预期概率 (%)", 10, 90, 65, 5)
            outcome = st.radio(
                "临床 / FDA 揭盲结果",
                [
                    "大超预期阳性（主要+关键次要终点全优，安全性干净）",
                    "勉强达标但有瑕疵（p=0.048，或肝毒性信号/黑框警告担忧）",
                    "主要终点失败 / FDA 发出 CRL 拒绝信",
                ],
            )
            leakage = st.slider("读出前 15 天的预期抢跑幅度 Run-up (%)", -5, 25, 10, 5)
        with c_e2:
            days = np.arange(-20, 21)
            # Pedagogical rational-expectations pricing curve around Day 0
            val_success = 160.0
            val_marginal = 88.0
            val_fail = 38.0
            pre_price = (prior_prob / 100.0) * val_success + (1.0 - prior_prob / 100.0) * val_fail
            post_target = val_success if outcome.startswith("大超") else (val_marginal if outcome.startswith("勉强") else val_fail)

            car_curve = []
            for d in days:
                if d < -15:
                    car_curve.append(0.0)
                elif d < 0:
                    car_curve.append(leakage * (d + 15) / 15.0)
                else:
                    jump_pct = (post_target / pre_price - 1.0) * 100.0
                    drift = (jump_pct - leakage) * (0.92 if d == 0 else 1.0)
                    car_curve.append(leakage + drift)

            fig_ev = go.Figure()
            fig_ev.add_trace(go.Scatter(x=days, y=car_curve, mode="lines+markers", name="扣除 XBI 基准后的累计异常收益 CAR (%)", line=dict(width=2.8, color="#7d3c98")))
            fig_ev.add_vline(x=0, line_dash="dash", line_color="#c0392b", annotation_text="Day 0: 读出/PDUFA")
            fig_ev.add_hline(y=0, line_color="gray")
            fig_ev.update_layout(
                title="事件窗口 [-20, +20] 交易日累计异常收益 CAR (%)",
                xaxis_title="相对事件发生日交易天数 (t)",
                yaxis_title="Cumulative Abnormal Return (%)",
                height=340,
            )
            st.plotly_chart(fig_ev, use_container_width=True)

            if outcome.startswith("勉强") and car_curve[-1] < 0:
                st.info(
                    "💡 **看懂「利好出尽变暴跌」了吗？** 你刚才是怎么发挥医学专业优势的：当市场事前已经按 **65%+ 完美获批** 定价并抢跑时，"
                    "如果临床虽然 $p < 0.05$ 达标，但你一眼看出**次要终点/安全性隐患会限制医生处方量**，商业峰值折现下调，股价在「阳性新闻」当天照样大跌！"
                )

        with st.expander("💻 对照核心 Python 代码（临床/FDA 事件研究法计算累计异常收益 CAR · 6行）"):
            st.code(
                '# 1. 用事件前清洁估计窗 [-140, -21] 拟合个股对行业基准 XBI 的 α, β\n'
                'est = ret.loc[t0_idx - 140 : t0_idx - 21]\n'
                'fit = sm.OLS(est["DRUG"], sm.add_constant(est["XBI"])).fit()\n'
                '# 2. 在事件窗 [-20, +20] 算每日异常收益 AR 并累加得 CAR\n'
                'evt = ret.loc[t0_idx - 20 : t0_idx + 20]\n'
                'car = (evt["DRUG"] - (fit.params["const"] + fit.params["XBI"] * evt["XBI"])).cumsum()',
                language="python",
            )

# =====================================================================
# MODE 2: Live Paper Portfolio Dashboard & Weekly Review Generator
# =====================================================================
elif mode.startswith("📊"):
    st.title("📊 模拟组合实盘跟踪看板 & 周度复盘")
    spec = load_portfolio_Specs()
    meta = spec["metadata"]
    port_defs = spec["portfolios"]
    cost_bps = float(meta.get("cost_bps_one_way", 5.0))

    # Gather union of all needed tickers
    needed: set[str] = {"SPY"}
    for p_cfg in port_defs.values():
        if "weights" in p_cfg:
            needed.update(p_cfg["weights"].keys())
        if "universe" in p_cfg:
            needed.update(p_cfg["universe"])

    all_prices = get_prices(tuple(sorted(needed)), start="2005-01-01")
    rf_daily = get_dtb3_rf(start="2005-01-01").reindex(all_prices.index).ffill().bfill()
    ff_m = get_ff_monthly("2005-01-01")

    view_range = st.radio(
        "选择看板观察窗口",
        [
            ("oos", "样本外跟踪期 OOS (2018-01-01 ~ 最新交易日，重点看真实样本外表现！)"),
            ("recent_1y", "最近 1 年 (滚动近 252 个交易日)"),
            ("full", "全历史回溯 (2006-03 ~ 最新交易日)"),
        ],
        format_func=lambda x: x[1],
        horizontal=True,
    )[0]

    results: dict[str, BacktestResult] = {}
    spy_bt_full = run_static_backtest(all_prices[["SPY"]].dropna(), {"SPY": 1.0}, rebalance="none", cost_bps=0.0, name="SPY 基准")

    for pid, p_cfg in port_defs.items():
        disp = p_cfg["display_name"]
        ptype = p_cfg["type"]
        if ptype == "static":
            w = p_cfg["weights"]
            sub = all_prices[list(w.keys())].dropna()
            res = run_static_backtest(sub, w, rebalance=p_cfg.get("rebalance", "annual"), cost_bps=cost_bps, name=disp)
        elif ptype == "inverse_vol":
            univ = p_cfg["universe"]
            sub = all_prices[univ].dropna()
            sig_w = build_inverse_vol_weights(sub, lookback_days=int(p_cfg.get("lookback_days", 126)), rebalance=p_cfg.get("rebalance", "monthly"))
            res = run_dynamic_backtest(sub, sig_w, cost_bps=cost_bps, name=disp)
        elif ptype == "momentum_top_k":
            univ = p_cfg["universe"]
            sub = all_prices[univ].dropna()
            sig_w = build_momentum_top_k_weights(
                sub,
                top_k=int(p_cfg.get("top_k", 3)),
                lookback_days=int(p_cfg.get("lookback_days", 252)),
                skip_recent_days=int(p_cfg.get("skip_recent_days", 21)),
                rebalance=p_cfg.get("rebalance", "monthly"),
            )
            res = run_dynamic_backtest(sub, sig_w, cost_bps=cost_bps, name=disp)
        else:
            continue
        results[pid] = res

    # Align common start for selected window
    if view_range == "oos":
        win_start = pd.Timestamp("2018-01-01")
    elif view_range == "recent_1y":
        win_start = all_prices.index.max() - pd.Timedelta(days=365)
    else:
        win_start = max(r.net_returns.index.min() for r in results.values())

    summary_rows = []
    fig_nav = go.Figure()
    fig_dd = go.Figure()
    fig_rs = go.Figure()

    spy_sub = spy_bt_full.net_returns.loc[win_start:]
    rf_sub = rf_daily.reindex(spy_sub.index).ffill().bfill()
    fig_nav.add_trace(go.Scatter(x=spy_sub.index, y=wealth_index(spy_sub, 100_000), name="SPY 基准", line=dict(color="#1f4e79", width=2.8, dash="dash")))
    fig_dd.add_trace(go.Scatter(x=spy_sub.index, y=drawdown_series(spy_sub) * 100, name="SPY 基准", line=dict(color="#1f4e79", width=2, dash="dash")))

    spy_ex = spy_sub - rf_sub
    spy_roll_sr = spy_ex.rolling(252).mean() / spy_ex.rolling(252).std(ddof=1) * np.sqrt(252)
    fig_rs.add_trace(go.Scatter(x=spy_roll_sr.index, y=spy_roll_sr, name="SPY 基准", line=dict(color="#1f4e79", width=2, dash="dash")))

    spy_m = summarize_backtest(
        BacktestResult("SPY 基准", spy_sub, spy_sub, wealth_index(spy_sub), drawdown_series(spy_sub), pd.DataFrame(), pd.Series(0.0, index=spy_sub.index), pd.Series(0.0, index=spy_sub.index)),
        rf=rf_sub,
    )
    summary_rows.append({"组合名称": "SPY 标普500基准", **spy_m})

    for pid, res in results.items():
        r_sub = res.net_returns.loc[win_start:]
        rf_p = rf_daily.reindex(r_sub.index).ffill().bfill()
        w_curve = wealth_index(r_sub, 100_000)
        dd_curve = drawdown_series(r_sub) * 100.0
        ex_r = r_sub - rf_p
        roll_sr = ex_r.rolling(252).mean() / ex_r.rolling(252).std(ddof=1) * np.sqrt(252)

        fig_nav.add_trace(go.Scatter(x=w_curve.index, y=w_curve, name=res.name, line=dict(width=2.1)))
        fig_dd.add_trace(go.Scatter(x=dd_curve.index, y=dd_curve, name=res.name, line=dict(width=1.6)))
        fig_rs.add_trace(go.Scatter(x=roll_sr.index, y=roll_sr, name=res.name, line=dict(width=1.7)))

        sub_bt = BacktestResult(
            res.name,
            r_sub,
            res.gross_returns.loc[win_start:],
            w_curve / 100_000.0,
            dd_curve / 100.0,
            res.weights_history.loc[win_start:],
            res.one_way_turnover.loc[win_start:],
            res.cost_drag.loc[win_start:],
        )
        m_row = summarize_backtest(sub_bt, rf=rf_p, benchmark_returns=spy_sub)
        summary_rows.append({"组合名称": res.name, **m_row})

    sum_df = pd.DataFrame(summary_rows).set_index("组合名称")
    st.subheader(f"核心绩效对比（起点 {win_start.date()} 至 {spy_sub.index.max().date()}，无风险利率 = FRED DTB3，单边成本 = {cost_bps:.0f} bps）")
    st.dataframe(
        sum_df[["CAGR", "Ann_Vol", "Sharpe", "Max_DD", "Max_UW_Days", "Ann_Turnover", "Excess_CAGR", "Info_Ratio", "Corr_SPY"]].style.format(
            {
                "CAGR": "{:.2%}",
                "Ann_Vol": "{:.2%}",
                "Sharpe": "{:.2f}",
                "Max_DD": "{:.1%}",
                "Max_UW_Days": "{:.0f}",
                "Ann_Turnover": "{:.1%}",
                "Excess_CAGR": "{:+.2%}",
                "Info_Ratio": "{:.2f}",
                "Corr_SPY": "{:.2f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
    )

    fig_nav.update_layout(title="$100,000 模拟净值曲线 vs SPY（对数坐标）", yaxis_type="log", height=380)
    st.plotly_chart(fig_nav, use_container_width=True)

    c_d1, c_d2 = st.columns(2)
    with c_d1:
        fig_dd.update_layout(title="水下回撤曲线 (%)", height=310)
        st.plotly_chart(fig_dd, use_container_width=True)
    with c_d2:
        fig_rs.add_hline(y=0.0, line_color="gray")
        fig_rs.update_layout(title="252日滚动夏普比率（基于 DTB3）", height=310)
        st.plotly_chart(fig_rs, use_container_width=True)

    st.subheader("🔍 单组合透视：当前最新持仓权重 & Fama-French 六因子暴露")
    sel_pid = st.selectbox("选择模拟组合", list(results.keys()), format_func=lambda k: results[k].name)
    sel_res = results[sel_pid]

    cw1, cw2 = st.columns(2)
    with cw1:
        latest_w = sel_res.weights_history.iloc[-1]
        latest_w = latest_w[latest_w > 0.001].sort_values(ascending=False)
        fig_pie = px.bar(
            x=latest_w.index,
            y=latest_w.values * 100,
            text=[f"{v*100:.1f}%" for v in latest_w.values],
            labels={"x": "持仓标的", "y": "当前最新权重 (%)"},
            title=f"{sel_res.name} —— 最新持仓权重 ({sel_res.weights_history.index[-1].date()})",
        )
        fig_pie.update_traces(textposition="outside")
        fig_pie.update_layout(height=320)
        st.plotly_chart(fig_pie, use_container_width=True)

    with cw2:
        port_m_ret = (1.0 + sel_res.net_returns).resample("ME").prod() - 1.0
        ff_res = run_factor_regression(port_m_ret, ff_m, model="FF5_MOM")
        fac_df = pd.DataFrame(
            {
                "因子": list(ff_res["betas"].keys()),
                "暴露系数 β": list(ff_res["betas"].values()),
                "HAC t值": [round(v, 2) for v in ff_res["tstats"].values()],
            }
        )
        fig_fexp = px.bar(
            fac_df,
            x="因子",
            y="暴露系数 β",
            text="HAC t值",
            color="暴露系数 β",
            color_continuous_scale=["#c0392b", "#bdc3c7", "#1f4e79"],
            color_continuous_midpoint=0.0,
            title=f"Fama-French 6因子暴露 (年化α={ff_res['alpha_ann']:+.2%}, R²={ff_res['r2']:.1%})",
        )
        fig_fexp.update_traces(texttemplate="t=%{text}", textposition="outside")
        fig_fexp.update_layout(height=320, coloraxis_showscale=False)
        st.plotly_chart(fig_fexp, use_container_width=True)

    st.subheader("📝 自动生成本周 Markdown 复盘（含宏观水位、医药板块动态与「我的判断 vs 实际结果」）")
    macro_now = get_macro_data("2025-01-01").ffill()
    last_mac = macro_now.iloc[-1]
    prev_mac = macro_now.iloc[-6] if len(macro_now) > 6 else macro_now.iloc[0]

    bio_5d = all_prices[["SPY", "XLV", "XBI"]].dropna().pct_change(5).iloc[-1] * 100.0 if {"XLV", "XBI"}.issubset(all_prices.columns) else None
    wk_lines = []
    for pid, res in results.items():
        r5 = ((1.0 + res.net_returns.iloc[-5:]).prod() - 1.0) * 100.0
        wk_lines.append(f"- **{res.name}**：近5个交易日净值变动 `{r5:+.2f}%`")

    spy_5d = ((1.0 + spy_bt_full.net_returns.iloc[-5:]).prod() - 1.0) * 100.0
    today_iso = all_prices.index.max().strftime("%Y-%m-%d")

    my_judgement = st.text_area(
        "填写本周「我的判断 vs 实际结果」（训练你的金融直觉）：",
        placeholder="例如：上周我认为10Y美债利率接近5%会压制中小生科XBI，因此医药仓位维持偏重XLV现金牛；本周实际XBI表现……下周我重点关注……",
    )
    if st.button("📄 生成并保存本周 Markdown 复盘到 reviews/"):
        bio_summary = (
            f"- 近5交易日涨跌：`SPY {bio_5d['SPY']:+.2f}%` | `XLV (大药企) {bio_5d['XLV']:+.2f}%` | `XBI (中小研发药企) {bio_5d['XBI']:+.2f}%`\n"
            if bio_5d is not None
            else ""
        )
        md_report = (
            f"# 周度模拟组合复盘报告（截至 {today_iso}）\n\n"
            f"## 1. 本周模拟组合表现 vs SPY (`{spy_5d:+.2f}%`)\n"
            + "\n".join(wk_lines)
            + "\n\n## 2. FRED 宏观水位周度变化\n"
            f"- **3个月国库券 (`DTB3`)**：`{last_mac['DTB3']:.2f}%`（较一周前 `{last_mac['DTB3'] - prev_mac['DTB3']:+.2f}%`）\n"
            f"- **10年期美债 (`DGS10`)**：`{last_mac['DGS10']:.2f}%` | **2年期美债 (`DGS2`)**：`{last_mac['DGS2']:.2f}%` | **10Y-2Y 利差**：`{last_mac['DGS10'] - last_mac['DGS2']:+.2f}%`\n"
            f"- **恐慌指数 (`VIXCLS`)**：`{last_mac['VIXCLS']:.2f}`（较一周前 `{last_mac['VIXCLS'] - prev_mac['VIXCLS']:+.2f}`）\n\n"
            f"## 3. 医药生物板块观察\n"
            + bio_summary
            + "- 待跟进临床读出 / FDA PDUFA 事件：_可在此补充本周你关注的靶点或三期临床读出_\n\n"
            f"## 4. 我的判断 vs 实际结果（金融嗅觉训练栏）\n"
            f"{my_judgement or '_（本周暂未填写主观判断，请补充你对利率、市场风险偏好或医药催化剂的预判）_'}\n"
        )
        from src.drive_store import save_text_to_drive

        rel_review = f"reviews/{today_iso}_weekly_review.md"
        save_text_to_drive(md_report, rel_review, append=False)
        st.success(f"✅ 已同步保存周度复盘报告至 Google Drive (`Paper_Portfolio_America/{rel_review}`)")
        st.markdown(md_report)

# =====================================================================
# MODE 3: Interactive In-Browser Python Coding Dojo
# =====================================================================
else:
    import contextlib
    import io
    import traceback
    import statsmodels.api as sm

    st.title("💻 在线 Python 练功房（直接在网页里改参数/改代码，点运行即看结果）")
    st.caption("无需去只读文件预览或终端折腾编辑器——直接在下方代码框里修改任意代码，点击「▶️ 运行代码」，秒读本地 Parquet 缓存算真实结果！")

    DOJO_TEMPLATES = {
        "第 2 练（当前进度）：相关系数矩阵 & 为什么单看都有毛病的积木拼起来会变强？": (
            '# 🛠️ 动手任务：改改下面 my_weights 里的配比，或把 rebalance="annual" 改成 "none"，点运行看结果！\n'
            'prices = load_close_prices(["SPY", "IEF", "TLT", "GLD", "XLV"], start="2005-01-01").dropna()\n'
            'rf_daily = load_dtb3_daily_rf(start="2005-01-01").reindex(prices.index).ffill().bfill()\n\n'
            '# 1. 先算日收益率的相关系数矩阵（生统里的 Pearson r：越接近 0 或负数，互补减震越强！）\n'
            'corr_matrix = prices.pct_change().dropna().corr().round(2)\n'
            'print("=== 1. 资产日收益率相关系数矩阵 (Pearson r) ===")\n'
            'print(corr_matrix)\n\n'
            '# 2. 对比单资产 vs 你的组合（扣单边 5bp 交易费，t日信号 -> t+1成交）\n'
            'my_weights = {"SPY": 0.50, "IEF": 0.25, "GLD": 0.15, "XLV": 0.10}  # <-- 试试改这里的比例！\n'
            'rebalance_rule = "annual"                                         # <-- 试试改成 "none" 或 "quarterly"\n\n'
            'rows = []\n'
            'for name, w, reb in [\n'
            '    ("100% 标普 SPY", {"SPY": 1.0}, "none"),\n'
            '    ("100% 中债 IEF", {"IEF": 1.0}, "none"),\n'
            '    ("100% 黄金 GLD", {"GLD": 1.0}, "none"),\n'
            '    ("经典 60/40 (SPY/IEF)", {"SPY": 0.60, "IEF": 0.40}, "annual"),\n'
            '    ("四等权 (SPY/IEF/TLT/GLD)", {"SPY": 0.25, "IEF": 0.25, "TLT": 0.25, "GLD": 0.25}, "annual"),\n'
            '    ("✨ 我的自定义组合", my_weights, rebalance_rule),\n'
            ']:\n'
            '    bt = run_static_backtest(prices, w, rebalance=reb, cost_bps=5.0, name=name)\n'
            '    s = summarize_backtest(bt, rf=rf_daily)\n'
            '    rows.append({\n'
            '        "方案": name,\n'
            '        "10万变成($)": f"${bt.wealth.iloc[-1]*100_000:,.0f}",\n'
            '        "年化CAGR": f"{s[\'CAGR\']:.2%}",\n'
            '        "波动率Vol": f"{s[\'Ann_Vol\']:.2%}",\n'
            '        "夏普(扣DTB3)": round(s["Sharpe"], 2),\n'
            '        "最大回撤": f"{s[\'Max_DD\']:.1%}",\n'
            '        "最长被套(天)": int(s["Max_UW_Days"]),\n'
            '    })\n'
            'result_df = pd.DataFrame(rows).set_index("方案")\n'
        ),
        "第 1 练（回顾）：第一张美股资产体检化验单（复权净值、真假夏普、被套天数）": (
            '# 试试改 tickers 或把 start_date 改成 "2020-01-01" 观察加息周期！\n'
            'tickers = ["SPY", "IEF", "GLD", "XLV", "XBI"]\n'
            'start_date = "2006-02-06"\n\n'
            'prices = load_close_prices(tickers, start=start_date).dropna()\n'
            'rf_daily = load_dtb3_daily_rf(start=start_date)\n'
            'result_df = summarize_performance(prices, benchmark="SPY", rf=rf_daily)[\n'
            '    ["CAGR", "Ann_Vol", "Sharpe", "Max_DD", "Max_UW_Days", "Corr_Bench"]\n'
            '].round(3)\n'
            'print(f"统计区间: {prices.index.min():%Y-%m-%d} -> {prices.index.max():%Y-%m-%d}")\n'
        ),
        "第 3 练：一元回归拆穿假股神（算任意 ETF 对 SPY 的 α 与 β）": (
            'target = "XLV"  # <-- 试试改成 "QQQ", "XBI", "USMV", "TLT"\n'
            'p = load_close_prices(["SPY", target], start="2006-02-06").resample("ME").last()\n'
            'ret_m = p.pct_change().dropna()\n'
            'ff_m = load_fama_french_factors("monthly", start="2006-02-01")\n'
            'rf_m = ff_m["RF"].reindex(ret_m.index).ffill().fillna(0.0)\n\n'
            'y = ret_m[target] - rf_m\n'
            'X = sm.add_constant(ret_m["SPY"] - rf_m)\n'
            'fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})\n'
            'print(f"=== {target} vs SPY 月度超额回归 ===")\n'
            'print(f"斜率 Beta  = {fit.params[\'SPY\']:.3f} (t = {fit.tvalues[\'SPY\']:.2f})")\n'
            'print(f"年化 Alpha = {(1 + fit.params[\'const\'])**12 - 1:+.2%} (HAC p = {fit.pvalues[\'const\']:.3f})")\n'
            'print(f"大盘解释度 R² = {fit.rsquared:.1%}")\n'
        ),
        "第 4 练：医药三物种 XLV / IBB / XBI 的 Fama-French 六因子指纹": (
            'p_m = load_close_prices(["XLV", "IBB", "XBI"], start="2006-02-06").resample("ME").last().pct_change().dropna()\n'
            'ff_m = load_fama_french_factors("monthly", start="2006-02-01")\n\n'
            'rows = []\n'
            'for sym in ["XLV", "IBB", "XBI"]:\n'
            '    res = run_factor_regression(p_m[sym], ff_m, model="FF5_MOM")\n'
            '    row = {"ETF": sym, "年化Alpha": f"{res[\'alpha_ann\']:+.2%}", "Adj_R2": f"{res[\'adj_r2\']:.1%}"}\n'
            '    for f_name, b_val in res["betas"].items():\n'
            '        row[f"{f_name}(β)"] = f"{b_val:+.2f} (t={res[\'tstats\'][f_name]:.1f})"\n'
            '    rows.append(row)\n'
            'result_df = pd.DataFrame(rows).set_index("ETF")\n'
        ),
    }

    chosen_tpl = st.selectbox("选择练习模板（切换模板会加载对应起步代码）", list(DOJO_TEMPLATES.keys()))
    code_input = st.text_area(
        "✏️ 在下方直接修改 Python 代码（预置可用函数：`load_close_prices`, `load_dtb3_daily_rf`, `run_static_backtest`, `summarize_backtest`, `summarize_performance`, `load_fama_french_factors`, `run_factor_regression`, `pd`, `np`, `sm`, `px`, `go`）：",
        value=DOJO_TEMPLATES[chosen_tpl],
        height=340,
    )

    run_clicked = st.button("▶️ 立即运行我的 Python 代码", type="primary")
    if run_clicked or "dojo_autoran" not in st.session_state:
        st.session_state["dojo_autoran"] = True
        buf = io.StringIO()
        local_env = {
            "pd": pd,
            "np": np,
            "sm": sm,
            "px": px,
            "go": go,
            "load_close_prices": load_close_prices,
            "load_dtb3_daily_rf": load_dtb3_daily_rf,
            "load_fred_series": load_fred_series,
            "load_fama_french_factors": load_fama_french_factors,
            "run_factor_regression": run_factor_regression,
            "run_static_backtest": run_static_backtest,
            "summarize_backtest": summarize_backtest,
            "summarize_performance": summarize_performance,
            "compute_returns": compute_returns,
            "wealth_index": wealth_index,
            "drawdown_series": drawdown_series,
            "sharpe_ratio": sharpe_ratio,
        }
        try:
            with contextlib.redirect_stdout(buf):
                exec(code_input, local_env, local_env)
            out_txt = buf.getvalue()
            if out_txt.strip():
                st.subheader("🖨️ 终端输出 (stdout)")
                st.code(out_txt, language="text")
            if isinstance(local_env.get("result_df"), pd.DataFrame):
                st.subheader("📋 结果数据表 (`result_df`)")
                st.dataframe(local_env["result_df"], use_container_width=True)
            if local_env.get("fig") is not None:
                st.plotly_chart(local_env["fig"], use_container_width=True)
        except Exception:
            st.error("代码运行报错了，请对照下方报错信息修改：")
            st.code(traceback.format_exc(), language="python")

