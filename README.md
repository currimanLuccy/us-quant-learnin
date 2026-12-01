# US Quant Learning & Paper Portfolio Studio

专为**生物医学统计背景、金融零基础**设计的美股量化交互式学习与模拟组合研究工作区。

## 核心设计原则

1. **先金融直觉，后统计检验**：从“股票/国债/黄金/ETF 赚什么钱 → 怎么配第一份组合 → $\alpha/\beta$ 照妖镜 → 六大因子来源 → 宏观与行业轮动 → 生物医药与临床事件”循序渐进。
2. **严谨回测纪律（防自欺欺人）**：
   - **复权与本地缓存**：所有价格采用分红拆股完全复权价（`auto_adjust=True`），自动缓存至 `data/cache/*.parquet`。
   - **真实无风险利率**：采用美联储 **FRED `DTB3`（3个月国库券利率）**，而非带有约 1.9 年久期风险的 `SHY`。
   - **零前视偏差与真实成本**：`t` 日收盘信号在 `t+1` 日成交；再平衡之间保留真实市值权重漂移；默认扣除单边 `5 bps`（0.05%）交易成本；宏观 `CPIAUCSL` 强制滞后 1 个月防发布前泄漏。
   - **样本内外切分**：样本内（IS）`2005-01-01 ~ 2017-12-31`；样本外（OOS）`2018-01-01 ~ 最新可用交易日`。

## 云端主存储（Google Drive `Paper_Portfolio_America`）

本项目所有代码、Parquet 历史缓存、模拟组合配置、复盘日志、Notebook 与交互式 HTML 实验室均以 Google Drive 文件夹 **`Paper_Portfolio_America/`**（`ID: 1U8g7g5bMp_wpNWjXQ6w8M-0SOEQu3UKx`）为**唯一主数据源（Single Source of Truth）**：

- **按需自动调取与回写（`src/drive_store.py`）**：
  - `src/data.py` 与 `src/factors.py` 调用数据时自动从 Drive `data/cache/*.parquet` 拉取至临时运行目录（`/tmp/Paper_Portfolio_America/data/cache`），当触发 `refresh=True` 更新行情时自动写回 Drive。
  - `portfolios.yaml` 与 `reviews/*.md` 的读取与更新均实时同步至 Drive。
- **在 Google Colab 中一键调取（零配置）**：
  Drive 中的 `.ipynb` 已注册为 Colab 格式，双击即可在 Colab 打开，开头挂载即可直接读取全部缓存与模块：
  ```python
  from google.colab import drive
  drive.mount("/content/drive")
  import sys
  sys.path.insert(0, "/content/drive/MyDrive/Paper_Portfolio_America")
  from src.data import load_close_prices, load_dtb3_daily_rf
  ```

## 目录结构（Google Drive `Paper_Portfolio_America/`）

```text
Paper_Portfolio_America/
├── data/cache/        # 32 个 Parquet 缓存 (25 只 ETF 复权价、5 项 FRED 宏观、Ken French 因子)
├── learning_app/      # 免服务纯前端交互式学习实验室 HTML 合集（下载双击或浏览器即开）
├── dashboard/app.py   # Streamlit 互动闯关课堂 + 在线 Python 练功房 + 模拟组合看板
├── notebooks/         # Colab / Jupyter 模块化学习笔记 (01_basics.ipynb ...)
├── exercises/         # 动手闯关小脚本 (ex01_first_checkup.py ...)
├── figures/           # 论文级双格式图表 (英文标注, PNG + PDF)
├── src/               # 核心库: drive_store.py, data.py, metrics.py, backtest.py, factors.py
├── portfolios.yaml    # 模拟组合配置文件
├── reviews/           # 事前配置理由与每周复盘 Markdown 记录
└── requirements.txt
```

## 常用完整路径命令

查看 Google Drive 主目录文件树同步状态：

```bash
/home/antigravity/us-quant-learning/.venv/bin/python -m src.drive_store status
```

运行第一课体检脚本（自动从 Google Drive 调取 Parquet 数据）：

```bash
/home/antigravity/us-quant-learning/.venv/bin/python /home/antigravity/us-quant-learning/exercises/ex01_first_checkup.py
```

