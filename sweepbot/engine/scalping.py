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
    assert not scalp_cfg.enable_breakeven, "enable_breakeven must be False in scalping mode"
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


def run_scalping_portfolio_backtest(
    data_by_symbol: dict[str, pd.DataFrame],
    account_balance: float = 10_000.0,
    cfg=CFG,
    print_log: bool = True,
    save_csv: Optional[str] = None,
    title: str = "Portfolio Scalping Backtest",
) -> tuple[list[TradeResult], MetricsResult, dict[str, tuple[int, float, float]]]:
    """
    Simulate multi-pair scalping with one shared equity curve and
    chronological portfolio daily caps (scalp_max_portfolio_trades_per_day).
    """
    from dataclasses import replace
    from sweepbot.config import Config

    if not data_by_symbol:
        raise ValueError("data_by_symbol cannot be empty")

    # Build per-symbol configs and collect all candidate signals in time order
    cfg_by_sym: dict[str, Config] = {}
    all_candidates: list[tuple[pd.Timestamp, str, object]] = []

    for sym, m1_df_utc in data_by_symbol.items():
        if m1_df_utc.empty:
            continue
        if m1_df_utc.index.tz is None:
            raise ValueError(f"M1 data for {sym} must have a timezone-aware UTC index")

        base_sym = Config.for_symbol(
            sym,
            strategy_mode="scalping",
            enable_breakeven=False,
            risk_per_trade_pct=cfg.risk_per_trade_pct,
            daily_loss_kill_pct=cfg.daily_loss_kill_pct,
            max_open_positions=cfg.max_open_positions,
            scalp_tf_minutes=cfg.scalp_tf_minutes,
            scalp_lookback_bars=cfg.scalp_lookback_bars,
            scalp_sweep_min_pips=cfg.scalp_sweep_min_pips,
            scalp_stop_buffer_pips=cfg.scalp_stop_buffer_pips,
            scalp_min_stop_pips=cfg.scalp_min_stop_pips,
            scalp_max_stop_pips=cfg.scalp_max_stop_pips,
            scalp_target_r=cfg.scalp_target_r,
            scalp_max_holding_minutes=cfg.scalp_max_holding_minutes,
            scalp_max_trades_per_day=cfg.scalp_max_trades_per_day,
            scalp_max_portfolio_trades_per_day=cfg.scalp_max_portfolio_trades_per_day,
            scalp_session_start_h=cfg.scalp_session_start_h,
            scalp_session_start_m=cfg.scalp_session_start_m,
            scalp_end_at_ny_open=cfg.scalp_end_at_ny_open,
            scalp_min_rejection_ratio=cfg.scalp_min_rejection_ratio,
        )
        scalp_cfg = scalping_execution_config(base_sym)
        assert not scalp_cfg.enable_breakeven, "enable_breakeven must be False in scalping mode"
        cfg_by_sym[sym] = scalp_cfg

        for sig in scalp_signals(m1_df_utc, scalp_cfg):
            all_candidates.append((sig.entry_bar_time.tz_convert("UTC"), sym, sig))

    all_candidates.sort(key=lambda item: (item[0], item[1]))

    results: list[TradeResult] = []
    balance = float(account_balance)
    open_trades: list[tuple[pd.Timestamp, str, float]] = []
    day_start_balance: dict[dt.date, float] = {}
    portfolio_trades_by_day: dict[dt.date, int] = {}
    sym_trades_by_day: dict[tuple[dt.date, str], int] = {}

    for entry_utc, sym, signal in all_candidates:
        # Settle any previously opened trades that closed at or before this entry bar
        still_open = []
        for exit_utc, open_sym, pnl_usd in open_trades:
            if exit_utc <= entry_utc:
                balance += pnl_usd
            else:
                still_open.append((exit_utc, open_sym, pnl_usd))
        open_trades = still_open

        trade_date = trading_day_label(signal.entry_bar_time.tz_convert(TZ_IST))
        if trade_date.weekday() >= 5:
            continue

        day_start_balance.setdefault(trade_date, balance)
        if balance <= day_start_balance[trade_date] * (1.0 - cfg.daily_loss_kill_pct / 100.0):
            continue
        if portfolio_trades_by_day.get(trade_date, 0) >= cfg.scalp_max_portfolio_trades_per_day:
            continue

        cfg_s = cfg_by_sym[sym]
        if sym_trades_by_day.get((trade_date, sym), 0) >= cfg_s.scalp_max_trades_per_day:
            continue
        if len(open_trades) >= cfg.max_open_positions:
            continue
        if any(open_sym == sym for _, open_sym, _ in open_trades):
            continue

        m1_df = data_by_symbol[sym]
        entry_idx = m1_df.index.searchsorted(entry_utc, side="left")
        if entry_idx >= len(m1_df) or m1_df.index[entry_idx] != entry_utc:
            continue

        bid_at_entry = float(m1_df.iloc[entry_idx]["open"])
        order = build_order(signal, bid_at_entry, balance, cfg_s)
        if order is None:
            continue

        result = simulate_fill(order, m1_df, trade_date, cfg_s)
        if result is None:
            continue

        results.append(result)
        portfolio_trades_by_day[trade_date] = portfolio_trades_by_day.get(trade_date, 0) + 1
        sym_trades_by_day[(trade_date, sym)] = sym_trades_by_day.get((trade_date, sym), 0) + 1
        open_trades.append((result.exit_time.tz_convert("UTC"), sym, result.net_r * order.risk_amount_usd))

    for _, _, pnl_usd in open_trades:
        balance += pnl_usd

    metrics = compute_metrics(results)
    if print_log and results:
        print_trade_log(results)
    print_summary(metrics, title=title)
    if save_csv:
        save_trade_csv(results, save_csv)

    symbol_summaries: dict[str, tuple[int, float, float]] = {}
    for sym in data_by_symbol:
        sym_tr = [t for t in results if getattr(t.order, "symbol", sym) == sym]
        sym_m = compute_metrics(sym_tr)
        symbol_summaries[sym] = (len(sym_tr), sym_m.total_net_r, sym_m.win_rate)

    return results, metrics, symbol_summaries
