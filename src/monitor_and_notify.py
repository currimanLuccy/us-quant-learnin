"""Automated Daily / Weekly / Month-End Paper Portfolio Monitor & Email Notifier.

Designed for GitHub Actions (zero-maintenance cloud cron) or local execution:
  --mode daily   : Yesterday's mark-to-market return vs SPY + DGS10/VIX snapshot
  --mode weekly  : Weekly attribution + 2-rule Risk Sentinel (drift >=5% or macro shock)
  --mode monthly : Expanding Logit Soft prediction + exact buy/sell share diff

Required environment variables for email delivery (set in GitHub Repository Secrets):
  SMTP_HOST (e.g. smtp.gmail.com or smtp.qq.com)
  SMTP_PORT (e.g. 465 for SSL or 587 for STARTTLS)
  SMTP_USER (sender email)
  SMTP_PASS (app password / authorization code)
  NOTIFY_TO (recipient email; defaults to SMTP_USER)
"""

from __future__ import annotations

import argparse
import os
import smtplib
import sys
from email.message import EmailMessage
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_close_prices, load_fred_series
from src.regime_model import deploy_logit_soft_to_drive


def _load_yaml_local_or_drive(rel_path: str) -> dict:
    local_p = PROJECT_ROOT / rel_path
    if local_p.exists():
        with local_p.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    from src.drive_store import load_yaml_from_drive

    return load_yaml_from_drive(rel_path, force=False)


def _save_text_local_and_optional_drive(content: str, rel_path: str) -> None:
    local_p = PROJECT_ROOT / rel_path
    local_p.parent.mkdir(parents=True, exist_ok=True)
    local_p.write_text(content, encoding="utf-8")
    if os.getenv("SYNC_TO_DRIVE", "0") == "1":
        from src.drive_store import push_to_drive

        push_to_drive(local_p, rel_path)


def send_email(subject: str, body_text: str) -> bool:
    """Send plain-text/Markdown email via SMTP. Prints preview if SMTP_USER is unset."""
    host = os.getenv("SMTP_HOST", "").strip()
    port = int(os.getenv("SMTP_PORT", "465"))
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASS", "").strip()
    to_addr = os.getenv("NOTIFY_TO", user).strip()

    if not (host and user and password and to_addr):
        print(f"[DRY-RUN EMAIL] Subject: {subject}\n" + "-" * 50 + f"\n{body_text}\n" + "-" * 50)
        return False

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = to_addr
    msg.set_content(body_text)

    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=30) as srv:
            srv.login(user, password)
            srv.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=30) as srv:
            srv.starttls()
            srv.login(user, password)
            srv.send_message(msg)
    print(f"Email sent successfully to {to_addr}: {subject}")
    return True


def _safe_load_prices(tickers: list[str], start: str = "2025-01-01", refresh: bool = True) -> pd.DataFrame:
    """Try refreshing prices; gracefully fall back to cached data if Yahoo rate-limits."""
    try:
        return load_close_prices(tickers, start=start, refresh=refresh).ffill()
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Live price refresh failed ({exc}); falling back to cached Parquet.")
        return load_close_prices(tickers, start=start, refresh=False).ffill()


def _safe_load_macro(refresh: bool = True) -> pd.DataFrame:
    try:
        return load_fred_series(["DTB3", "DGS10", "DGS2", "CPIAUCSL", "VIXCLS"], start="2024-01-01", refresh=refresh).ffill()
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Live FRED refresh failed ({exc}); falling back to cached Parquet.")
        return load_fred_series(["DTB3", "DGS10", "DGS2", "CPIAUCSL", "VIXCLS"], start="2024-01-01", refresh=False).ffill()


def mark_to_market_ledger(ledger: dict, prices: pd.DataFrame) -> dict:
    """Value current paper_ledger.yaml positions at latest & previous trading-day closes."""
    latest_px = prices.iloc[-1]
    prev_px = prices.iloc[-2]
    cash = float(ledger.get("cash_dtb3_usd", 0.0))

    total_now = cash
    total_prev = cash
    pos_rows = []
    for sym, info in ledger["positions"].items():
        sh = int(info["shares"])
        p_now = float(latest_px[sym])
        p_prev = float(prev_px[sym])
        val_now = sh * p_now
        val_prev = sh * p_prev
        total_now += val_now
        total_prev += val_prev
        pos_rows.append(
            {
                "sym": sym,
                "shares": sh,
                "price": p_now,
                "day_pct": (p_now / p_prev - 1.0) * 100.0,
                "value": val_now,
                "target_w": float(info["target_weight"]),
            }
        )

    for r in pos_rows:
        r["actual_w"] = r["value"] / total_now
        r["drift_pct"] = (r["actual_w"] - r["target_w"]) * 100.0

    day_ret = (total_now / total_prev - 1.0) * 100.0
    spy_day = (float(latest_px["SPY"]) / float(prev_px["SPY"]) - 1.0) * 100.0
    return {
        "as_of": prices.index[-1].strftime("%Y-%m-%d"),
        "total_now": total_now,
        "day_ret": day_ret,
        "spy_day": spy_day,
        "rows": pos_rows,
    }


def run_daily() -> None:
    ledger = _load_yaml_local_or_drive("paper_ledger.yaml")
    tickers = sorted(set(ledger["positions"].keys()) | {"SPY", "IEF"})
    prices = _safe_load_prices(tickers, start="2025-01-01", refresh=True)
    macro = _safe_load_macro(refresh=True)

    mtm = mark_to_market_ledger(ledger, prices)
    last_mac = macro.iloc[-1]
    lines = [
        f"📅 每日模拟实盘简报 ({mtm['as_of']})",
        f"• 组合净值：${mtm['total_now']:,.2f} | 今日涨跌：{mtm['day_ret']:+.2f}% (vs SPY {mtm['spy_day']:+.2f}%)",
        f"• 宏观水位：10Y美债 {last_mac['DGS10']:.2f}% | 3M国库券 {last_mac['DTB3']:.2f}% | VIX {last_mac['VIXCLS']:.2f}",
        "",
        "持仓明细：",
    ]
    for r in mtm["rows"]:
        lines.append(f"  - {r['sym']:4s}: ${r['price']:7.2f} ({r['day_pct']:+.2f}%) | 实际权重 {r['actual_w']:.1%} (目标 {r['target_w']:.1%})")

    subject = f"[美股模拟每日简报 {mtm['as_of']}] 净值 ${mtm['total_now']:,.0f} ({mtm['day_ret']:+.2f}% vs SPY {mtm['spy_day']:+.2f}%)"
    send_email(subject, "\n".join(lines))


def run_weekly() -> None:
    ledger = _load_yaml_local_or_drive("paper_ledger.yaml")
    tickers = sorted(set(ledger["positions"].keys()) | {"SPY", "QQQ", "XLV", "IBB", "XBI", "IEF"})
    prices = _safe_load_prices(tickers, start="2025-01-01", refresh=True)
    macro = _safe_load_macro(refresh=True)

    mtm = mark_to_market_ledger(ledger, prices)
    last_mac = macro.iloc[-1]
    prev_mac = macro.iloc[-6] if len(macro) > 6 else macro.iloc[0]
    spread_now = float(last_mac["DGS10"] - last_mac["DGS2"])
    vix_now = float(last_mac["VIXCLS"])
    vix_5d = float(vix_now - prev_mac["VIXCLS"])

    # 2-Rule Risk Sentinel (No weekly parameter refitting!)
    alerts = []
    max_drift = max(abs(r["drift_pct"]) for r in mtm["rows"])
    if max_drift >= 5.0:
        alerts.append(f"仓位漂移超限：最大偏离达 {max_drift:.1f}% (红线 ±5.0%)")
    if vix_now >= 30.0 and vix_5d >= 10.0:
        alerts.append(f"极端恐慌跃迁：VIX 飙升 {vix_5d:+.1f} 至 {vix_now:.1f} (红线 ≥30)")
    if spread_now < 0.0:
        alerts.append(f"收益率曲线倒挂：10Y-2Y = {spread_now:+.2f}%")

    sentinel_tag = "🚨 [触发预警·请人工复核]" if alerts else "✅ [哨兵正常·无需临时调仓]"
    bio_5d = prices[["SPY", "QQQ", "XLV", "IBB", "XBI"]].pct_change(5).iloc[-1] * 100.0

    report = [
        f"# 每周模拟组合复盘 & 风险哨兵报告 ({mtm['as_of']})",
        "",
        f"## 1. 风险哨兵结论：{sentinel_tag}",
        *(["- " + a for a in alerts] if alerts else ["- 所有持仓权重漂移均在 ±5% 安全带内，宏观无极端突发跃迁，继续严格等到月末调仓。"]),
        "",
        f"## 2. 模拟账本盯市：`${mtm['total_now']:,.2f}`（最新交易日 `{mtm['day_ret']:+.2f}%` vs `SPY {mtm['spy_day']:+.2f}%`）",
        "| 标的 | 股数 | 最新价 | 实际权重 | 目标权重 | 偏离 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in mtm["rows"]:
        report.append(f"| `{r['sym']}` | {r['shares']} | ${r['price']:.2f} | {r['actual_w']:.1%} | {r['target_w']:.1%} | {r['drift_pct']:+.1f}% |")

    report += [
        "",
        "## 3. 宏观水位 & 医药生物板块 (近5交易日)",
        f"- **FRED 宏观**：`DGS10 = {last_mac['DGS10']:.2f}%` | `DTB3 = {last_mac['DTB3']:.2f}%` | `10Y-2Y = {spread_now:+.2f}%` | `VIX = {vix_now:.2f}` (5日 `{vix_5d:+.2f}`)",
        f"- **医药 vs 大盘 (5日)**：`SPY {bio_5d['SPY']:+.2f}%` | `QQQ {bio_5d['QQQ']:+.2f}%` | `XLV {bio_5d['XLV']:+.2f}%` | `IBB {bio_5d['IBB']:+.2f}%` | `XBI {bio_5d['XBI']:+.2f}%`",
    ]
    md_txt = "\n".join(report) + "\n"
    _save_text_local_and_optional_drive(md_txt, f"reviews/{mtm['as_of']}_weekly_review.md")
    send_email(f"{sentinel_tag} 美股模拟周报 ({mtm['as_of']})", md_txt)


def run_monthly() -> None:
    old_ledger = _load_yaml_local_or_drive("paper_ledger.yaml")
    old_shares = {k: int(v["shares"]) for k, v in old_ledger.get("positions", {}).items()}

    res = deploy_logit_soft_to_drive(
        initial_capital=float(old_ledger.get("initial_capital_usd", 100_000.0)),
        cost_bps=float(old_ledger.get("cost_bps_one_way", 5.0)),
    )
    pred = res["prediction"]
    new_led = res["ledger"]

    lines = [
        f"# 月末经济周期调仓清单 ({new_led['inception_date']})",
        f"- **当前宏观象限**：`{pred['current_regime']}`",
        "- **下月概率预测 (Expanding Logit Soft)**："
        + ", ".join(f"{k}: {v:.1%}" for k, v in sorted(pred["predicted_next_month_probs"].items(), key=lambda kv: -kv[1])),
        "",
        "## 本次调仓买卖明细（对比上期持仓）：",
    ]
    all_syms = sorted(set(old_shares.keys()) | set(new_led["positions"].keys()))
    for sym in all_syms:
        s_old = old_shares.get(sym, 0)
        info = new_led["positions"].get(sym, {"shares": 0, "entry_price_usd": 0.0, "target_weight": 0.0})
        s_new = int(info["shares"])
        diff = s_new - s_old
        action = f"买入 +{diff} 股" if diff > 0 else (f"卖出 {diff} 股" if diff < 0 else "持仓不变")
        lines.append(f"- `{sym:4s}`: {s_old} 股 -> {s_new} 股 ({action}) | 目标权重 {info['target_weight']:.1%}")

    lines.append(f"- `现金 (DTB3)`: ${new_led['cash_dtb3_usd']:,.2f}")
    body = "\n".join(lines) + "\n"
    _save_text_local_and_optional_drive(body, f"reviews/{new_led['inception_date']}_monthly_rebalance.md")
    send_email(f"[月末调仓清单 {new_led['inception_date']}] {pred['current_regime']} · Logit Soft", body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["daily", "weekly", "monthly"], required=True)
    args = parser.parse_args()
    if args.mode == "daily":
        run_daily()
    elif args.mode == "weekly":
        run_weekly()
    else:
        run_monthly()
