"""M1 scalping backtest using the shared order, fill, and metrics engines."""
from __future__ import annotations

import datetime as dt
import logging
from typing import Optional

import pandas as pd

from sweepbot.config import CFG, TZ_IST
from sweepbot.data.timeutil import trading_day_label
from sweepbot.engine.fills import TradeResult, simulate_fill
from sweepbot.engine.metrics import MetricsResult, compute_metrics
from sweepbot.engine.reports import print_summary, print_trade_log, save_trade_csv
from sweepbot.risk import build_order
from sweepbot.strategy_scalp import scalp_signals, scalping_execution_config

log = logging.getLogger(__name__)


def run_scalping_backtest(
    m1_df_utc: pd.DataFrame,
    account_balance: float = 10_000.0,
    cfg=CFG,
    print_log: bool = True,
    save_csv: Optional[str] = None,
    title: str = "M1 Scalping Backtest",
) -> tuple[list[TradeResult], MetricsResult]:
    """Run the M1 breakout profile with sequential, non-overlapping trades."""
    if m1_df_utc.empty:
        raise ValueError("M1 data is empty")
    if m1_df_utc.index.tz is None:
        raise ValueError("M1 data must have a timezone-aware UTC index")

    scalp_cfg = scalping_execution_config(cfg)
    signals = scalp_signals(m1_df_utc, scalp_cfg)
    results: list[TradeResult] = []
    trades_by_day: dict[dt.date, int] = {}
    day_start_balance: dict[dt.date, float] = {}
    balance = account_balance
    available_after: pd.Timestamp | None = None

    for signal in signals:
        entry_utc = signal.entry_bar_time.tz_convert("UTC")
        if available_after is not None and entry_utc <= available_after:
            continue

        trade_date = trading_day_label(signal.entry_bar_time.tz_convert(TZ_IST))
        if trade_date.weekday() >= 5:
            continue
        day_start_balance.setdefault(trade_date, balance)
        if balance <= day_start_balance[trade_date] * (1.0 - cfg.daily_loss_kill_pct / 100.0):
            continue
        if trades_by_day.get(trade_date, 0) >= cfg.scalp_max_trades_per_day:
            continue

        entry_idx = m1_df_utc.index.searchsorted(entry_utc, side="left")
        if entry_idx >= len(m1_df_utc) or m1_df_utc.index[entry_idx] != entry_utc:
            continue
        bid_at_entry = float(m1_df_utc.iloc[entry_idx]["open"])
        order = build_order(signal, bid_at_entry, balance, scalp_cfg)
        if order is None:
            continue

        result = simulate_fill(order, m1_df_utc, trade_date, scalp_cfg)
        if result is None:
            continue
        results.append(result)
        trades_by_day[trade_date] = trades_by_day.get(trade_date, 0) + 1
        balance += result.net_r * order.risk_amount_usd
        available_after = result.exit_time.tz_convert("UTC")

    metrics = compute_metrics(results)
    print_summary(metrics, title=title)
    if print_log and results:
        print_trade_log(results)
    if save_csv:
        save_trade_csv(results, save_csv)
    log.info("Scalping backtest complete: %d trades", len(results))
    return results, metrics


def apply_portfolio_daily_cap(
    results: list[TradeResult],
    max_trades_per_day: int,
) -> list[TradeResult]:
    """Keep at most *max_trades_per_day* trades per trading day across a portfolio."""
    if max_trades_per_day <= 0:
        return []
    ordered = sorted(results, key=lambda trade: trade.entry_time)
    kept: list[TradeResult] = []
    counts: dict[dt.date, int] = {}
    for trade in ordered:
        trade_date = trading_day_label(trade.entry_time.tz_convert(TZ_IST))
        if counts.get(trade_date, 0) < max_trades_per_day:
            kept.append(trade)
            counts[trade_date] = counts.get(trade_date, 0) + 1
    return kept
