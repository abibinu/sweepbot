"""
sweepbot/live/runner.py
------------------------
Live / paper trading multi-pair portfolio runner loop.

SDD §9 Runner loop:
  - At 17:25 IST (18:25 winter): load day's levels for all active symbols.
  - Multi-pair portfolio risk management:
      * Max concurrent open positions across the portfolio (default 3).
      * Max 1 trade at a time per symbol, capped at max_trades_per_day.
      * Global daily loss kill switch: stops if portfolio equity drops by -1.5%.
  - Every 15 min: resample and call on_m15_close for each symbol.
  - Periodic polling: checks SL/TP and trails breakeven (+1.3R) between bars.
  - At 21:30 IST (22:30 winter): hard kill — close all positions across all symbols.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import logging
from pathlib import Path
import time
from typing import Optional

import pandas as pd
from rich.console import Console
from rich.table import Table

from sweepbot.config import CFG, Config, TZ_IST, TZ_UTC
from sweepbot.data.news import active_news_blackout, load_news_events, refresh_news_calendar_cache
from sweepbot.data.resample import resample_m1_to_m15
from sweepbot.data.timeutil import get_session_times, trading_day_label
from sweepbot.levels import DayLevels, compute_levels
from sweepbot.live.broker_base import BrokerBase
from sweepbot.live.notify import TelegramNotifier
from sweepbot.risk import build_order
from sweepbot.strategy import StrategyStateMachine

log = logging.getLogger(__name__)
console = Console()


def _now_ist() -> pd.Timestamp:
    return pd.Timestamp.now(tz=TZ_IST)


def _next_m15_close(now: pd.Timestamp, cfg=CFG) -> pd.Timestamp:
    """
    Return the timestamp of the next M15 bar close from *now*.
    M15 bars close at :00, :15, :30, :45 of every hour.
    We add 1 second buffer to avoid hitting exactly on close.
    """
    minute = now.minute
    next_min = ((minute // cfg.signal_tf_minutes) + 1) * cfg.signal_tf_minutes
    if next_min >= 60:
        next_close = now.replace(minute=0, second=1, microsecond=0) + pd.Timedelta(hours=1)
    else:
        next_close = now.replace(minute=next_min, second=1, microsecond=0)
    return next_close


def _next_m1_close(now: pd.Timestamp) -> pd.Timestamp:
    """Return the next minute boundary plus a 3-second bar-finalization buffer."""
    return now.floor("min") + pd.Timedelta(minutes=1, seconds=3)


def _session_bounds_for_date(
    session_date: dt.date,
    strategy_mode: str,
    cfg: Config,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Return (start_ist, entry_end_ist, time_exit_ist) for a calendar date."""
    session = get_session_times(session_date)
    if strategy_mode == "scalping":
        start_ist = pd.Timestamp(
            dt.datetime.combine(
                session_date,
                dt.time(cfg.scalp_session_start_h, cfg.scalp_session_start_m),
            ),
            tz=TZ_IST,
        )
        entry_end_ist = session.entry_start_ist if cfg.scalp_end_at_ny_open else session.time_exit_ist
        return start_ist, entry_end_ist, session.time_exit_ist
    return session.arm_time_ist, session.entry_last_bar_ist, session.time_exit_ist


def _next_trading_session(
    now_ist: pd.Timestamp,
    strategy_mode: str,
    cfg: Config,
    after_date: Optional[dt.date] = None,
) -> tuple[dt.date, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """
    Find the next tradable weekday session (session_date, start_ist, entry_end_ist, time_exit_ist).
    Skips weekends (Sat/Sun) and rolls forward when today's window has ended.
    If *after_date* is given, guarantees session_date > after_date.
    """
    candidate = now_ist.date()
    if after_date is not None and candidate <= after_date:
        candidate = after_date + dt.timedelta(days=1)

    for _ in range(14):
        while candidate.weekday() >= 5:
            candidate += dt.timedelta(days=1)
        start_ist, entry_end_ist, time_exit_ist = _session_bounds_for_date(candidate, strategy_mode, cfg)
        cutoff = entry_end_ist if strategy_mode == "scalping" else time_exit_ist
        if now_ist < cutoff:
            return candidate, start_ist, entry_end_ist, time_exit_ist
        candidate += dt.timedelta(days=1)

    raise RuntimeError("Could not resolve next trading session within 14 days")


def _sleep_until(
    target_ist: pd.Timestamp,
    label: str = "next session",
    poll_cap_sec: float = 30.0,
) -> None:
    """Sleep in short interruptible chunks until _now_ist() reaches *target_ist*."""
    now = _now_ist()
    if now >= target_ist:
        return

    wait_sec = (target_ist - now).total_seconds()
    hours = int(wait_sec // 3600)
    minutes = int((wait_sec % 3600) // 60)
    log.info(
        "[STANDBY] Sleeping %dh %02dm (%.0fs) until %s IST (%s)...",
        hours, minutes, wait_sec, target_ist.strftime("%Y-%m-%d %H:%M"), label,
    )

    last_log_hour = hours
    while _now_ist() < target_ist:
        rem = (target_ist - _now_ist()).total_seconds()
        if rem <= 0:
            break
        time.sleep(min(poll_cap_sec, max(0.05, rem)))
        cur_rem = (target_ist - _now_ist()).total_seconds()
        cur_h = int(cur_rem // 3600)
        cur_m = int((cur_rem % 3600) // 60)
        if cur_rem > 60 and cur_h < last_log_hour:
            last_log_hour = cur_h
            log.info(
                "[STANDBY] %dh %02dm remaining until %s IST (%s)...",
                cur_h, cur_m, target_ist.strftime("%Y-%m-%d %H:%M"), label,
            )


def _make_notifier(cfg: Config) -> TelegramNotifier:
    return TelegramNotifier(
        bot_token=getattr(cfg, "telegram_bot_token", None),
        chat_id=getattr(cfg, "telegram_chat_id", None),
    )


def _ensure_broker_connected(
    broker: BrokerBase,
    notifier: Optional[TelegramNotifier] = None,
    was_disconnected: bool = False,
) -> bool:
    """Ensure broker/MT5 link is healthy before starting or resuming a session."""
    if not hasattr(broker, "ensure_connected"):
        return True
    ok = broker.ensure_connected(max_retries=5, retry_delay_sec=10.0)
    if not ok:
        if notifier and notifier.is_enabled and not was_disconnected:
            notifier.notify_connection(
                "DISCONNECTED",
                "MT5 connection check failed; retrying in 60s.",
            )
        return False
    if was_disconnected and notifier and notifier.is_enabled:
        notifier.notify_connection("RECONNECTED", "MT5 terminal link restored.")
    return True


def _get_live_order_quote(
    broker: BrokerBase,
    sym: str,
    order_cfg: Config,
) -> Optional[tuple[float, Config]]:
    """
    Fetch live bid/ask, enforce symmetric max_spread_pips, and return
    (bid, adjusted_order_cfg) using the actual real-time spread.
    """
    from dataclasses import replace

    bid = broker.get_current_bid(sym)
    try:
        ask = broker.get_ask(sym)
    except Exception:
        ask = None

    if isinstance(bid, (int, float)) and isinstance(ask, (int, float)) and order_cfg.pip > 0:
        live_spread_pips = max(0.0, (float(ask) - float(bid)) / order_cfg.pip)
        max_sp = getattr(order_cfg, "max_spread_pips", 1.5)
        log.info("[SPREAD] %s live_spread=%.2fp (limit %.2fp)", sym, live_spread_pips, max_sp)
        if live_spread_pips > max_sp:
            log.warning(
                "[SPREAD GUARD] Skipping %s: live spread %.2fp > max %.2fp",
                sym, live_spread_pips, max_sp,
            )
            return None
        return float(bid), replace(order_cfg, spread_pips=live_spread_pips)

    return float(bid), order_cfg


def _load_safety_state(cfg: Config) -> dict:
    """Load persisted equity peak / consecutive loss state if configured and matching account."""
    path_str = getattr(cfg, "safety_state_path", None)
    if not path_str:
        return {}
    path = Path(path_str)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        cur_login = getattr(cfg, "mt5_login", None)
        saved_login = data.get("account_login")
        if cur_login is not None and saved_login is not None and int(saved_login) != int(cur_login):
            log.info("[SAFETY STATE] Account login changed (%s -> %s); resetting persisted peak/streak.", saved_login, cur_login)
            return {}
        return data
    except Exception as exc:
        log.warning("[SAFETY STATE] Failed to read %s: %s", path, exc)
        return {}


def _save_safety_state(
    cfg: Config,
    initial_balance: float,
    peak_equity: float,
    consec_losses: int,
    processed_tickets: list[str],
    session_date: Optional[dt.date] = None,
) -> None:
    """Persist prop drawdown floor, peak equity, and daily loss streak across restarts."""
    path_str = getattr(cfg, "safety_state_path", None)
    if not path_str:
        return
    try:
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        day_str = str(session_date or _now_ist().date())
        payload = {
            "account_login": getattr(cfg, "mt5_login", None),
            "initial_balance": float(initial_balance),
            "peak_equity": float(peak_equity),
            "consec_losses": int(consec_losses),
            "last_session_date": day_str,
            "processed_tickets": processed_tickets[-50:],
            "updated_at": _now_ist().isoformat(),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception as exc:
        log.warning("[SAFETY STATE] Failed to save %s: %s", path_str, exc)


def _adopt_open_positions(broker: BrokerBase, session_tickets) -> None:
    """Adopt any open SweepBot-magic positions so max-hold and time-exit manage them after restarts."""
    try:
        open_positions = broker.get_open_positions()
    except Exception:
        return
    for pos in open_positions:
        t = str(pos.get("ticket", ""))
        if not t:
            continue
        if isinstance(session_tickets, set):
            if t not in session_tickets:
                session_tickets.add(t)
                log.warning(
                    "[POSITION ADOPTION] Adopted open position ticket=%s (%s) into session management.",
                    t, pos.get("symbol", "?"),
                )
        else:
            if t not in session_tickets:
                session_tickets.append(t)
                log.warning(
                    "[POSITION ADOPTION] Adopted open position ticket=%s (%s) into session management.",
                    t, pos.get("symbol", "?"),
                )


def _poll_closed_trades(
    broker: BrokerBase,
    session_tickets,
    notifier: TelegramNotifier,
    consec_losses: int,
    processed_tickets: list[str],
) -> tuple[int, bool]:
    """Check broker SL/TP closures, update live consecutive-loss streak, and trim session_tickets."""
    if not hasattr(broker, "check_sl_tp"):
        return consec_losses, False
    closed = broker.check_sl_tp(notifier=notifier)
    changed = False
    for ticket in closed:
        t_str = str(ticket)
        if isinstance(session_tickets, set):
            session_tickets.discard(t_str)
        elif t_str in session_tickets:
            session_tickets.remove(t_str)
        if t_str in processed_tickets:
            continue
        pnl = None
        if hasattr(broker, "get_last_closed_pnl"):
            pnl = broker.get_last_closed_pnl(t_str)
        if isinstance(pnl, (int, float)):
            if float(pnl) < 0:
                consec_losses += 1
            else:
                consec_losses = 0
            changed = True
        processed_tickets.append(t_str)
    return consec_losses, changed


def _log_effective_config(cfg: Config, symbols: list[str], dry_run: bool) -> None:
    """Log sanitized effective runtime configuration (excluding secrets)."""
    items = [
        ("strategy", cfg.strategy_mode),
        ("symbols", ",".join(symbols)),
        ("dry_run", dry_run),
        ("risk_pct", cfg.risk_per_trade_pct),
        ("commission_usd", cfg.commission_usd_per_lot),
        ("spread_pips", cfg.spread_pips),
        ("max_spread_pips", cfg.max_spread_pips),
        ("max_slippage_r", cfg.max_entry_slippage_r),
        ("mt5_deviation", cfg.mt5_deviation),
        ("mt5_server_tz", cfg.mt5_server_tz),
        ("mt5_server", cfg.mt5_server),
        ("mt5_login", cfg.mt5_login),
        ("daily_kill_pct", cfg.daily_loss_kill_pct),
        ("prop_max_dd_pct", cfg.prop_max_drawdown_pct),
        ("prop_initial_bal", cfg.prop_initial_balance),
        ("max_consec_losses", cfg.max_consecutive_losses),
        ("max_positions", cfg.max_open_positions),
        ("enable_news_filter", cfg.enable_news_filter),
        ("news_blackout_min", cfg.news_blackout_minutes),
        ("news_csv", cfg.news_blackout_csv),
        ("safety_state_path", cfg.safety_state_path),
    ]
    if cfg.strategy_mode == "scalping":
        items.extend([
            ("scalp_tf_min", cfg.scalp_tf_minutes),
            ("scalp_lookback", cfg.scalp_lookback_bars),
            ("scalp_sweep_min_pips", cfg.scalp_sweep_min_pips),
            ("scalp_stop_range", f"{cfg.scalp_min_stop_pips}-{cfg.scalp_max_stop_pips}+buf{cfg.scalp_stop_buffer_pips}"),
            ("scalp_rej_ratio", cfg.scalp_min_rejection_ratio),
            ("scalp_target_r", cfg.scalp_target_r),
            ("scalp_max_hold_min", cfg.scalp_max_holding_minutes),
            ("scalp_cap_sym_port", f"{cfg.scalp_max_trades_per_day}/{cfg.scalp_max_portfolio_trades_per_day}"),
            ("scalp_start_ist", f"{cfg.scalp_session_start_h:02d}:{cfg.scalp_session_start_m:02d}"),
            ("scalp_end_ny_open", cfg.scalp_end_at_ny_open),
        ])
    else:
        items.extend([
            ("target_r", cfg.target_r),
            ("enable_be", cfg.enable_breakeven),
            ("be_trigger_r", cfg.breakeven_trigger_r),
            ("early_only", cfg.early_entries_only),
        ])
    summary = " | ".join(f"{k}={v}" for k, v in items)
    log.info("[EFFECTIVE CONFIG] %s", summary)


def _init_session_safety_state(
    broker: BrokerBase,
    trade_date: dt.date,
    symbols: list[str],
    cfg: Config,
    trades_today: dict[str, int],
    max_bars: Optional[int],
) -> tuple[float, float, float, int, list[str], float]:
    """Initialize (start_balance, initial_balance, peak_equity, consec_losses, processed_tickets, kill_threshold)."""
    cur_balance = broker.get_account_balance()
    start_balance = cur_balance
    consec_losses = 0
    processed_tickets: list[str] = []
    hist_consec = 0
    hist_closed_pnls = False
    if max_bars is None:
        start_balance, hist_consec = _restore_daily_safety_state(
            broker, trade_date, symbols, cfg, start_balance, trades_today
        )
        hist_closed_pnls = hist_consec > 0
    saved_state = _load_safety_state(cfg) if max_bars is None else {}
    prop_initial = getattr(cfg, "prop_initial_balance", None)
    initial_balance = (
        float(prop_initial)
        if isinstance(prop_initial, (int, float)) and prop_initial > 0
        else float(saved_state.get("initial_balance") or start_balance)
    )
    peak_equity = max(
        float(saved_state.get("peak_equity") or 0.0),
        initial_balance,
        start_balance,
        cur_balance,
    )
    if saved_state and saved_state.get("last_session_date") == str(trade_date):
        if isinstance(saved_state.get("consec_losses"), int):
            consec_losses = int(saved_state["consec_losses"])
    elif saved_state and isinstance(saved_state.get("consec_losses"), int) and saved_state.get("consec_losses", 0) > 0:
        log.info(
            "[SAFETY STATE] New trading day %s — resetting prior day's consecutive-loss streak (%d -> 0).",
            trade_date, int(saved_state["consec_losses"]),
        )
    if hist_closed_pnls:
        consec_losses = max(consec_losses, hist_consec)
    if isinstance(saved_state.get("processed_tickets"), list):
        processed_tickets = [str(t) for t in saved_state["processed_tickets"]]
    if max_bars is None:
        _save_safety_state(cfg, initial_balance, peak_equity, consec_losses, processed_tickets, session_date=trade_date)
    kill_threshold = start_balance * (1.0 - cfg.daily_loss_kill_pct / 100.0)
    return start_balance, initial_balance, peak_equity, consec_losses, processed_tickets, kill_threshold


def _restore_daily_safety_state(
    broker: BrokerBase,
    trade_date: dt.date,
    symbols: list[str],
    cfg: Config,
    start_balance: float,
    trades_today: dict[str, int],
) -> tuple[float, int]:
    """Restore today's trade counts, pre-loss balance, and consecutive losses on restart."""
    if not hasattr(broker, "get_today_trade_summary"):
        return start_balance, 0
    day_start_ist = pd.Timestamp(trade_date, tz=TZ_IST) + pd.Timedelta(
        hours=cfg.day_roll_h, minutes=cfg.day_roll_m
    )
    hist = broker.get_today_trade_summary(day_start_ist.tz_convert(TZ_UTC), symbols=symbols)
    if not isinstance(hist, dict) or "trades_by_symbol" not in hist:
        return start_balance, 0
    for sym in symbols:
        trades_today[sym] = int(hist["trades_by_symbol"].get(sym, 0))
    restored_bal = hist.get("day_start_balance") or 0.0
    effective_start = float(restored_bal) if isinstance(restored_bal, (int, float)) and restored_bal > 0 else start_balance
    consec_losses = int(hist.get("consecutive_losses", 0) or 0)
    if hist.get("total_trades", 0) > 0:
        log.warning(
            "[RESTART RECOVERY] Today's trades=%s | day_start_balance=$%.2f | consec_losses=%d",
            trades_today, effective_start, consec_losses,
        )
    return effective_start, consec_losses


def _prop_drawdown_breached(
    cur_balance: float,
    peak_equity: float,
    cfg: Config,
) -> bool:
    """Return True if optional prop_max_drawdown_pct peak-to-trough limit is breached."""
    limit = getattr(cfg, "prop_max_drawdown_pct", None)
    if limit is None or peak_equity <= 0:
        return False
    dd_pct = (peak_equity - cur_balance) / peak_equity * 100.0
    return dd_pct >= float(limit)


def print_portfolio_dashboard(
    levels_map: dict[str, DayLevels],
    cfg_map: dict[str, Config],
    start_balance: float,
    kill_threshold: float,
    trade_date: dt.date,
    prev_close_map: Optional[dict[str, float]] = None,
) -> None:
    """Display an informative, formatted multi-pair status table."""
    table = Table(
        title=f"SweepBot Multi-Pair Portfolio Dashboard — {trade_date}",
        header_style="bold magenta",
        show_lines=True,
    )
    table.add_column("Symbol", style="bold cyan", justify="center")
    table.add_column("PDH", justify="right")
    table.add_column("PDL", justify="right")
    table.add_column("Asia High", justify="right")
    table.add_column("Asia Low", justify="right")
    table.add_column("Prev Close", justify="right")
    table.add_column("Stop Range (pips)", justify="center")
    table.add_column("Status", justify="center")

    for sym, levels in levels_map.items():
        cfg_s = cfg_map[sym]
        status = "[green]ACTIVE[/green]" if levels.is_valid else "[red]INVALID[/red]"
        prev_close = prev_close_map.get(sym) if prev_close_map else getattr(levels, "prev_close", None)
        prev_close_str = f"{prev_close:.5f}" if prev_close is not None else "-"
        stop_range_str = f"{cfg_s.min_stop_pips:.1f} - {cfg_s.max_stop_pips:.1f}"
        table.add_row(
            sym,
            f"{levels.pdh:.5f}",
            f"{levels.pdl:.5f}",
            f"{levels.asia_h:.5f}",
            f"{levels.asia_l:.5f}",
            prev_close_str,
            stop_range_str,
            status,
        )

    console.print(table)
    console.print(
        f"[bold]Account Equity:[/bold] ${start_balance:,.2f}  |  "
        f"[bold red]Kill Switch Threshold (-1.5%):[/bold red] ${kill_threshold:,.2f}  |  "
        f"[bold]Max Concurrent Positions:[/bold] {CFG.max_open_positions}"
    )


def _run_sweep_session(
    broker: BrokerBase,
    symbol_list: list[str],
    cfg: Config,
    dry_run: bool,
    poll_interval_sec: float,
    wait_for_arm: bool,
    max_bars: Optional[int],
    skip_bar_wait: bool,
    notifier: TelegramNotifier,
) -> tuple[dt.date, str, int, float]:
    """Execute one NY-open M15 sweep session. Returns (trade_date, reason, trades, end_equity)."""
    now = _now_ist()
    sess = get_session_times(now.date())
    arm_time = sess.arm_time_ist
    time_exit = sess.time_exit_ist

    if wait_for_arm and now < arm_time:
        _sleep_until(arm_time, label="sweep arm time")

    trade_date = trading_day_label(_now_ist())
    log.info("Loading levels for %s across %d symbols...", trade_date, len(symbol_list))

    cfg_map: dict[str, Config] = {}
    sm_map: dict[str, StrategyStateMachine] = {}
    levels_map: dict[str, DayLevels] = {}
    trades_today: dict[str, int] = {}

    for sym in symbol_list:
        cfg_s = cfg.with_symbol_profile(sym)
        cfg_map[sym] = cfg_s
        trades_today[sym] = 0

        m1_hist = broker.get_m1_bars(sym, count=2880)
        if m1_hist.empty:
            log.warning("No historical M1 bars returned for %s — skipping today.", sym)
            continue

        levels = compute_levels(m1_hist, trade_date)
        levels_map[sym] = levels
        if not levels.is_valid:
            log.warning("Levels invalid for %s on %s — skipping today.", sym, trade_date)
            continue

        seed_prev_close = float(m1_hist["close"].iloc[-1]) if not m1_hist.empty and "close" in m1_hist else None
        sm = StrategyStateMachine(cfg_s)
        sm.on_day_start(trade_date, levels, seed_prev_close=seed_prev_close)
        sm_map[sym] = sm

    active_symbols = list(sm_map.keys())
    if not active_symbols:
        log.warning("No valid symbols to trade for %s — session standing by.", trade_date)
        try:
            equity = broker.get_account_balance()
        except Exception:
            equity = 0.0
        return trade_date, "no-valid-symbols", 0, equity

    if max_bars is None and hasattr(broker, "verify_server_clock"):
        clock_res = broker.verify_server_clock()
        if isinstance(clock_res, tuple) and len(clock_res) == 2 and clock_res[0] is False:
            log.error("[CLOCK MISMATCH] Refusing sweep session on %s: %s", trade_date, clock_res[1])
            if notifier.is_enabled:
                notifier.notify_error("Server Clock Mismatch — Session Skipped", str(clock_res[1]))
            try:
                equity = broker.get_account_balance()
            except Exception:
                equity = 0.0
            return trade_date, "clock-mismatch", 0, equity

    (
        start_balance,
        initial_balance,
        peak_equity,
        consec_losses,
        processed_tickets,
        kill_threshold,
    ) = _init_session_safety_state(broker, trade_date, symbol_list, cfg, trades_today, max_bars)
    print_portfolio_dashboard(levels_map, cfg_map, start_balance, kill_threshold, trade_date)

    if notifier.is_enabled:
        log.info("[TELEGRAM] Notifications enabled for chat_id: %s", notifier.chat_id)
        mode_label = "DRY RUN" if dry_run else ("LIVE" if not hasattr(broker, "_initial_balance") else "PAPER")
        notifier.notify_startup(str(trade_date), active_symbols, start_balance, kill_threshold, mode=mode_label)
    _log_effective_config(cfg, active_symbols, dry_run)

    session_tickets: list[str] = []
    _adopt_open_positions(broker, session_tickets)
    news_events = (
        load_news_events(
            news_csv=getattr(cfg, "news_blackout_csv", None),
            cache_path=getattr(cfg, "news_calendar_cache_path", None),
            years=[trade_date.year],
            include_nfp=True,
        )
        if getattr(cfg, "enable_news_filter", True)
        else []
    )
    bar_idx = 0
    end_reason = "session-complete"

    while True:
        if max_bars is not None and bar_idx >= max_bars:
            log.info("Reached maximum bar count (%d) — exiting session loop.", max_bars)
            end_reason = "max-bars"
            break

        now = _now_ist()
        _adopt_open_positions(broker, session_tickets)

        if now >= time_exit:
            log.warning(
                "[TIME EXIT] %s IST reached — closing all open positions.",
                time_exit.strftime("%H:%M"),
            )
            _close_all_open(broker, session_tickets, reason="time-exit")
            end_reason = "time-exit"
            break

        current_balance = broker.get_account_balance()
        if current_balance > peak_equity:
            peak_equity = current_balance
            if max_bars is None:
                _save_safety_state(cfg, initial_balance, peak_equity, consec_losses, processed_tickets)
        if _prop_drawdown_breached(current_balance, peak_equity, cfg):
            log.error(
                "[PROP DRAWDOWN GUARD] Equity %.2f breached %.2f%% limit from peak %.2f — closing positions.",
                current_balance, cfg.prop_max_drawdown_pct, peak_equity,
            )
            if notifier.is_enabled:
                notifier.notify_kill_switch(current_balance, peak_equity * (1.0 - float(cfg.prop_max_drawdown_pct) / 100.0))
            _close_all_open(broker, session_tickets, reason="prop-drawdown-halt")
            end_reason = "prop-drawdown-halt"
            break
        if cfg.max_consecutive_losses > 0 and consec_losses >= cfg.max_consecutive_losses:
            log.warning("[CONSECUTIVE LOSS HALT] %d consecutive losses reached; halting session.", consec_losses)
            end_reason = "consecutive-loss-halt"
            break
        if current_balance <= kill_threshold:
            log.error(
                "[KILL SWITCH] Daily loss limit triggered: balance %.2f <= %.2f (-%.2f%%). STOPPING.",
                current_balance, kill_threshold, cfg.daily_loss_kill_pct,
            )
            if notifier.is_enabled:
                notifier.notify_kill_switch(current_balance, kill_threshold)
            _close_all_open(broker, session_tickets, reason="kill-switch")
            end_reason = "kill-switch"
            break

        consec_losses, streak_changed = _poll_closed_trades(
            broker, session_tickets, notifier, consec_losses, processed_tickets
        )
        if streak_changed and max_bars is None:
            _save_safety_state(cfg, initial_balance, peak_equity, consec_losses, processed_tickets)

        if not skip_bar_wait:
            next_bar_close = _next_m15_close(now, cfg)
            while _now_ist() < next_bar_close:
                cur_now = _now_ist()
                if cur_now >= time_exit:
                    break
                if broker.get_account_balance() <= kill_threshold:
                    break
                consec_losses, streak_changed = _poll_closed_trades(
                    broker, session_tickets, notifier, consec_losses, processed_tickets
                )
                if streak_changed and max_bars is None:
                    _save_safety_state(cfg, initial_balance, peak_equity, consec_losses, processed_tickets)

                remaining_sec = (next_bar_close - cur_now).total_seconds()
                sleep_chunk = min(poll_interval_sec, max(0.05, remaining_sec))
                time.sleep(sleep_chunk)

            now_post_wake = _now_ist()
            if now_post_wake >= time_exit:
                log.warning("[TIME EXIT] Time exit reached after bar wait — closing positions.")
                _close_all_open(broker, session_tickets, reason="time-exit")
                end_reason = "time-exit"
                break
            cur_balance = broker.get_account_balance()
            if cur_balance <= kill_threshold:
                log.error("[KILL SWITCH] Kill threshold breached — closing positions.")
                if notifier.is_enabled:
                    notifier.notify_kill_switch(cur_balance, kill_threshold)
                _close_all_open(broker, session_tickets, reason="kill-switch")
                end_reason = "kill-switch"
                break

        log.info(
            "--- M15 Bar %d Close [%s IST] ---",
            bar_idx, _now_ist().strftime("%H:%M:%S"),
        )

        for sym in active_symbols:
            cfg_s = cfg_map[sym]
            sm = sm_map[sym]

            news_hit = active_news_blackout(
                _now_ist(), sym, news_events, int(getattr(cfg, "news_blackout_minutes", 5) or 5)
            )
            if news_hit is not None:
                log.warning(
                    "[NEWS BLACKOUT] Skipping %s entry within +/-%dm of %s (%s).",
                    sym, cfg.news_blackout_minutes, news_hit.title, news_hit.currency,
                )
                continue

            open_positions = broker.get_open_positions()
            if len(open_positions) >= cfg.max_open_positions:
                log.info(
                    "[PORTFOLIO RISK] Max concurrent positions (%d/%d) reached — skipping %s entries",
                    len(open_positions), cfg.max_open_positions, sym,
                )
                break

            if trades_today[sym] >= cfg_s.max_trades_per_day:
                log.info("Max trades/day (%d) reached for %s — skipping", cfg_s.max_trades_per_day, sym)
                continue

            sym_positions = broker.get_open_positions(symbol=sym)
            if sym_positions:
                log.debug("Symbol %s already has an open position (%s) — skipping", sym, sym_positions[0]["ticket"])
                continue

            if hasattr(broker, "has_recovered_positions_for") and broker.has_recovered_positions_for(sym):
                log.warning("[SAFETY] Blocking entry on %s — recovered position still open", sym)
                continue

            m1_recent = broker.get_m1_bars(sym, count=200)
            if m1_recent.empty:
                log.warning("No recent M1 bars for %s — skipping bar %d", sym, bar_idx)
                continue

            m15 = resample_m1_to_m15(m1_recent)
            if m15.empty:
                continue

            current_m15 = m15.iloc[-1]
            new_signals = sm.on_m15_close(bar_idx, current_m15)

            for signal in new_signals:
                if len(broker.get_open_positions()) >= cfg.max_open_positions:
                    log.info("[PORTFOLIO RISK] Max open positions reached during signal processing.")
                    break

                if trades_today[sym] >= cfg_s.max_trades_per_day:
                    break

                if dry_run:
                    log.info("[DRY RUN] Signal on %s: %s", sym, signal)
                    continue

                try:
                    q = _get_live_order_quote(broker, sym, cfg_s)
                except Exception as e:
                    log.error("Failed to get quote for %s: %s", sym, e)
                    continue
                if q is None:
                    continue
                bid, live_cfg = q

                balance = broker.get_account_balance()
                order = build_order(signal, bid, balance, live_cfg)

                if order is None:
                    log.info("Signal on %s skipped — risk_pips out of bounds", sym)
                    continue

                ticket = broker.place_order(order)
                if ticket:
                    session_tickets.append(ticket)
                    trades_today[sym] += 1
                    log.info(
                        "Order placed: %s %s %.2fL @ %.5f ticket=%s (today: %d/%d)",
                        order.direction.name, sym, order.lot_size, order.entry_price,
                        ticket, trades_today[sym], cfg_s.max_trades_per_day,
                    )
                    if notifier.is_enabled:
                        notifier.notify_order(order, ticket)

        bar_idx += 1

    total_trades = sum(trades_today.values())
    log.info("=== Sweep Session Finished (%s) ===", end_reason)
    log.info("Total orders placed this session: %d", total_trades)
    for sym in active_symbols:
        log.info("  - %s trades: %d", sym, trades_today.get(sym, 0))

    try:
        end_equity = broker.get_account_balance()
    except Exception:
        end_equity = start_balance

    if hasattr(notifier, "flush"):
        notifier.flush(timeout=2.0)
    return trade_date, end_reason, total_trades, end_equity


def _run_continuous_loop(
    broker: BrokerBase,
    symbol_list: list[str],
    cfg: Config,
    dry_run: bool,
    poll_interval_sec: float,
    wait_for_arm: bool,
    skip_bar_wait: bool,
    strategy_mode: str,
    session_fn,
    notifier: TelegramNotifier,
) -> None:
    """Shared 24/7 daemon loop across weekday sessions for sweep and scalping."""
    after_date: Optional[dt.date] = None
    session_idx = 0
    was_disconnected = False

    while True:
        session_idx += 1
        now = _now_ist()
        should_wait = wait_for_arm or (session_idx > 1)

        if should_wait:
            sess_date, start_time, _, _ = _next_trading_session(
                now, strategy_mode, cfg, after_date=after_date
            )
            wake_time = (
                start_time - pd.Timedelta(minutes=1)
                if strategy_mode == "scalping"
                else start_time
            )
            if now < wake_time:
                if session_idx == 1 and (wake_time - now).total_seconds() > 300 and notifier.is_enabled:
                    notifier.notify_connection(
                        "STANDBY",
                        (
                            f"Daemon active. Waiting until {start_time.strftime('%Y-%m-%d %H:%M')} IST "
                            f"for {strategy_mode.upper()} session ({sess_date})."
                        ),
                    )
                _sleep_until(wake_time, label=f"{strategy_mode} session {sess_date}")

        if not _ensure_broker_connected(broker, notifier, was_disconnected=was_disconnected):
            was_disconnected = True
            time.sleep(60.0)
            continue
        was_disconnected = False

        if getattr(cfg, "enable_news_filter", True) and getattr(cfg, "news_calendar_cache_path", None):
            try:
                refresh_news_calendar_cache(cfg.news_calendar_cache_path)
            except Exception as exc:
                log.debug("News calendar refresh skipped: %s", exc)

        try:
            trade_date, end_reason, trades_count, end_equity = session_fn(
                broker, symbol_list, cfg, dry_run, poll_interval_sec,
                should_wait, None, skip_bar_wait, notifier,
            )
            after_date = trade_date
            _, next_start, _, _ = _next_trading_session(_now_ist(), strategy_mode, cfg, after_date=after_date)
            if notifier.is_enabled:
                notifier.notify_session_end(
                    date_str=str(trade_date),
                    strategy=strategy_mode,
                    trades_taken=trades_count,
                    equity=end_equity,
                    reason=end_reason,
                    next_session_str=f"{next_start.strftime('%Y-%m-%d %H:%M')} IST",
                )
            gc.collect()
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            log.exception("Unhandled error during %s session: %s", strategy_mode.upper(), exc)
            if notifier.is_enabled:
                notifier.notify_error(f"{strategy_mode.title()} Session Loop", str(exc))
            was_disconnected = not _ensure_broker_connected(broker, notifier, was_disconnected=True)
            time.sleep(60.0)


def run_live(
    broker: BrokerBase,
    symbols: list[str] | str | None = None,
    cfg: Config = CFG,
    dry_run: bool = False,
    poll_interval_sec: float = 1.0,
    wait_for_arm: bool = True,
    max_bars: Optional[int] = None,
    skip_bar_wait: bool = False,
    continuous: bool = True,
) -> None:
    """
    Main live/paper trading loop with multi-pair portfolio execution.
    When *continuous* is True and *max_bars* is None, sleeps until the next
    trading day's session after window cutoff or kill switch instead of exiting.
    """
    if symbols is None:
        symbol_list = [cfg.symbol]
    elif isinstance(symbols, str):
        symbol_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    else:
        symbol_list = [s.strip().upper() for s in symbols]

    if cfg.strategy_mode == "scalping":
        _run_scalping_live(
            broker,
            symbol_list,
            cfg,
            dry_run,
            poll_interval_sec,
            wait_for_arm,
            max_bars,
            skip_bar_wait,
            continuous=continuous,
        )
        return

    log.info("=== SweepBot Multi-Pair Portfolio Runner Starting ===")
    log.info(
        "Mode: %s | Symbols: %s | Continuous: %s",
        "DRY RUN" if dry_run else "LIVE", ", ".join(symbol_list), continuous and max_bars is None,
    )

    notifier = _make_notifier(cfg)
    if not (continuous and max_bars is None):
        _run_sweep_session(
            broker, symbol_list, cfg, dry_run, poll_interval_sec,
            wait_for_arm, max_bars, skip_bar_wait, notifier,
        )
        return

    _run_continuous_loop(
        broker, symbol_list, cfg, dry_run, poll_interval_sec,
        wait_for_arm, skip_bar_wait, "sweep", _run_sweep_session, notifier,
    )


def _close_all_open(
    broker: BrokerBase,
    session_tickets: list[str],
    reason: str = "time-exit",
) -> None:
    """Close all open positions safely across all symbols."""
    if hasattr(broker, "close_all_positions"):
        broker.close_all_positions(reason=reason)
    else:
        for ticket in list(session_tickets):
            broker.close_position(ticket)
        for pos in broker.get_open_positions():
            broker.close_position(pos["ticket"])


def _run_scalp_session(
    broker: BrokerBase,
    symbols: list[str],
    cfg: Config,
    dry_run: bool,
    poll_interval_sec: float,
    wait_for_arm: bool,
    max_bars: Optional[int],
    skip_bar_wait: bool,
    notifier: TelegramNotifier,
) -> tuple[dt.date, str, int, float]:
    """Execute one M5 sweep-reject scalping session. Returns (trade_date, reason, trades, end_equity)."""
    from dataclasses import replace

    from sweepbot.risk import build_order
    from sweepbot.strategy_scalp import latest_scalp_signal, scalping_execution_config

    now = _now_ist()
    trade_date = now.date()
    if trade_date.weekday() >= 5 and max_bars is None:
        log.info("Forex market is closed for the weekend; no scalping session started.")
        try:
            equity = broker.get_account_balance()
        except Exception:
            equity = 0.0
        return trade_date, "weekend-closed", 0, equity

    scalp_start, entry_end, time_exit = _session_bounds_for_date(trade_date, "scalping", cfg)
    arm_wake = scalp_start - pd.Timedelta(minutes=1)

    if wait_for_arm and now < arm_wake:
        _sleep_until(arm_wake, label="scalping session open")
    if max_bars is None and _now_ist() >= time_exit:
        log.info("Scalping session has ended for today.")
        stale_tickets: set[str] = set()
        _adopt_open_positions(broker, stale_tickets)
        if stale_tickets:
            _close_scalp_positions(broker, stale_tickets)
        try:
            equity = broker.get_account_balance()
        except Exception:
            equity = 0.0
        return trade_date, "time-exit", 0, equity

    cfg_map = {
        sym: replace(
            cfg.with_symbol_profile(sym),
            strategy_mode="scalping",
            enable_breakeven=False,
        )
        for sym in symbols
    }
    assert not cfg.enable_breakeven, "enable_breakeven must be False in scalping mode"
    for cfg_s in cfg_map.values():
        assert not cfg_s.enable_breakeven, "enable_breakeven must be False in scalping mode"

    trades_today = {sym: 0 for sym in symbols}
    (
        start_balance,
        initial_balance,
        peak_equity,
        consec_losses,
        processed_tickets,
        kill_threshold,
    ) = _init_session_safety_state(broker, trade_date, symbols, cfg, trades_today, max_bars)
    last_seen: dict[str, pd.Timestamp] = {}
    session_tickets: set[str] = set()
    _adopt_open_positions(broker, session_tickets)
    news_events = (
        load_news_events(
            news_csv=getattr(cfg, "news_blackout_csv", None),
            cache_path=getattr(cfg, "news_calendar_cache_path", None),
            years=[trade_date.year],
            include_nfp=True,
        )
        if getattr(cfg, "enable_news_filter", True)
        else []
    )

    log.info(
        "M%d sweep-reject scalping started | symbols=%s | risk=%.2f%% | target=%.2fR | max hold=%d min | entries until %s IST",
        cfg.scalp_tf_minutes,
        ", ".join(symbols),
        cfg.risk_per_trade_pct,
        cfg.scalp_target_r,
        cfg.scalp_max_holding_minutes,
        entry_end.strftime("%H:%M"),
    )
    _log_effective_config(cfg, symbols, dry_run)
    if notifier.is_enabled:
        notifier.notify_startup(
            date_str=str(trade_date),
            symbols=symbols,
            equity=start_balance,
            kill_threshold=kill_threshold,
            mode=f"{'DRY RUN' if dry_run else 'LIVE'} SCALPING",
        )

    # Pre-warm MT5 symbol M1 caches before the first M5 boundary
    if max_bars is None:
        for sym in symbols:
            try:
                warm = broker.get_m1_bars(sym, count=250)
                if not warm.empty:
                    log.info(
                        "[PRE-WARM] %s M1 cache synced up to %s IST",
                        sym, warm.index[-1].tz_convert(TZ_IST).strftime("%Y-%m-%d %H:%M"),
                    )
            except Exception as exc:
                log.warning("[PRE-WARM] %s failed: %s", sym, exc)

        if hasattr(broker, "verify_server_clock"):
            clock_res = broker.verify_server_clock()
            if isinstance(clock_res, tuple) and len(clock_res) == 2 and clock_res[0] is False:
                log.error("[CLOCK MISMATCH] Refusing scalping session on %s: %s", trade_date, clock_res[1])
                if notifier.is_enabled:
                    notifier.notify_error("Server Clock Mismatch — Session Skipped", str(clock_res[1]))
                return trade_date, "clock-mismatch", 0, start_balance

    bar_count = 0
    end_reason = "session-complete"
    last_heartbeat_hour = -1
    while max_bars is None or bar_count < max_bars:
        now = _now_ist()
        _adopt_open_positions(broker, session_tickets)
        if now >= time_exit and max_bars is None:
            log.info("Scalping session exit reached; closing positions.")
            _close_scalp_positions(broker, session_tickets)
            end_reason = "time-exit"
            break
        cur_balance = broker.get_account_balance()
        if cur_balance > peak_equity:
            peak_equity = cur_balance
            if max_bars is None:
                _save_safety_state(cfg, initial_balance, peak_equity, consec_losses, processed_tickets)
        if _prop_drawdown_breached(cur_balance, peak_equity, cfg):
            log.error(
                "[PROP DRAWDOWN GUARD] Equity %.2f breached %.2f%% limit from peak %.2f — closing positions.",
                cur_balance, cfg.prop_max_drawdown_pct, peak_equity,
            )
            if notifier.is_enabled:
                notifier.notify_kill_switch(cur_balance, peak_equity * (1.0 - float(cfg.prop_max_drawdown_pct) / 100.0))
            _close_scalp_positions(broker, session_tickets)
            end_reason = "prop-drawdown-halt"
            break
        if cur_balance <= kill_threshold:
            log.error("Scalping daily loss kill switch triggered.")
            if notifier.is_enabled:
                notifier.notify_kill_switch(cur_balance, kill_threshold)
            _close_scalp_positions(broker, session_tickets)
            end_reason = "kill-switch"
            break
        if cfg.max_consecutive_losses > 0 and consec_losses >= cfg.max_consecutive_losses:
            log.warning(
                "[CONSECUTIVE LOSS HALT] %d consecutive losses reached; standing by for next session.",
                consec_losses,
            )
            end_reason = "consecutive-loss-halt"
            break

        consec_losses, streak_changed = _poll_closed_trades(
            broker, session_tickets, notifier, consec_losses, processed_tickets
        )
        if streak_changed and max_bars is None:
            _save_safety_state(cfg, initial_balance, peak_equity, consec_losses, processed_tickets)
        if cfg.max_consecutive_losses > 0 and consec_losses >= cfg.max_consecutive_losses:
            log.warning(
                "[CONSECUTIVE LOSS HALT] %d consecutive losses reached mid-session; standing by for next session.",
                consec_losses,
            )
            end_reason = "consecutive-loss-halt"
            break

        # Close stale scalp positions opened by this session only.
        for position in broker.get_open_positions():
            if position["ticket"] not in session_tickets:
                continue
            opened = position.get("open_time")
            if opened is None:
                continue
            opened_at = pd.Timestamp(opened)
            if opened_at.tzinfo is None:
                opened_at = opened_at.tz_localize(TZ_IST)
            if (now - opened_at.tz_convert(TZ_IST)).total_seconds() >= cfg.scalp_max_holding_minutes * 60:
                pos_sym = str(position.get("symbol", symbols[0] if symbols else cfg.symbol))
                news_hit = active_news_blackout(
                    now, pos_sym, news_events, int(getattr(cfg, "news_blackout_minutes", 5) or 5)
                )
                if news_hit is not None:
                    log.warning(
                        "[NEWS BLACKOUT] Deferring %dm max-hold close for %s (%s) inside +/-%dm of %s.",
                        cfg.scalp_max_holding_minutes, position["ticket"], pos_sym, cfg.news_blackout_minutes, news_hit.title,
                    )
                    continue
                log.info("Maximum holding time reached for %s; closing.", position["ticket"])
                broker.close_position(position["ticket"])
                session_tickets.discard(position["ticket"])

        if now >= entry_end and not session_tickets and max_bars is None:
            log.info("Scalping entry window ended (%s IST) with no open positions; session finished.", entry_end.strftime("%H:%M"))
            end_reason = "entry-window-ended"
            break

        if not skip_bar_wait:
            next_close = _next_m1_close(now)
            while _now_ist() < next_close:
                time.sleep(min(poll_interval_sec, max(0.05, (next_close - _now_ist()).total_seconds())))

        now = _now_ist()
        if now >= time_exit and max_bars is None:
            _close_scalp_positions(broker, session_tickets)
            end_reason = "time-exit"
            break
        if now >= entry_end and max_bars is None:
            bar_count += 1
            continue

        closed_before = now.floor("min").tz_convert("UTC")
        if closed_before.minute % cfg.scalp_tf_minutes != 0:
            bar_count += 1
            continue

        emit_heartbeat = now.hour != last_heartbeat_hour
        if emit_heartbeat:
            last_heartbeat_hour = now.hour

        for sym in symbols:
            cfg_s = cfg_map[sym]
            news_hit = active_news_blackout(
                now, sym, news_events, int(getattr(cfg, "news_blackout_minutes", 5) or 5)
            )
            if news_hit is not None:
                log.warning(
                    "[NEWS BLACKOUT] Skipping %s entry within +/-%dm of %s (%s).",
                    sym, cfg.news_blackout_minutes, news_hit.title, news_hit.currency,
                )
                continue
            if sum(trades_today.values()) >= cfg.scalp_max_portfolio_trades_per_day:
                break
            if trades_today[sym] >= cfg_s.scalp_max_trades_per_day:
                continue
            if len(broker.get_open_positions()) >= cfg.max_open_positions:
                break
            if broker.get_open_positions(symbol=sym):
                continue
            if hasattr(broker, "has_recovered_positions_for") and broker.has_recovered_positions_for(sym):
                log.warning("Blocking scalp entry for %s while a recovered position is open.", sym)
                continue

            bar_count_needed = max(250, (cfg_s.scalp_lookback_bars + 10) * cfg_s.scalp_tf_minutes)
            bars = broker.get_m1_bars(sym, count=bar_count_needed)
            if bars.empty:
                log.warning("No recent M1 bars returned for %s.", sym)
                continue
            closed_bars = bars.loc[bars.index < closed_before]
            if closed_bars.empty:
                if emit_heartbeat:
                    log.warning(
                        "[SCALP HEARTBEAT] %s: 0 closed bars before %s IST (raw range %s..%s IST)",
                        sym,
                        closed_before.tz_convert(TZ_IST).strftime("%H:%M"),
                        bars.index.min().tz_convert(TZ_IST).strftime("%H:%M"),
                        bars.index.max().tz_convert(TZ_IST).strftime("%H:%M"),
                    )
                continue
            bar_time = closed_bars.index[-1]
            if last_seen.get(sym) == closed_before:
                continue
            last_seen[sym] = closed_before
            lag_sec = (closed_before - bar_time).total_seconds()
            if emit_heartbeat:
                log.info(
                    "[SCALP HEARTBEAT] %s scanning | bar_ist=%s | lag=%.0fs | trades=%d/%d",
                    sym,
                    bar_time.tz_convert(TZ_IST).strftime("%Y-%m-%d %H:%M"),
                    lag_sec,
                    trades_today[sym],
                    cfg_s.scalp_max_trades_per_day,
                )
            if lag_sec > 120:
                log.warning(
                    "Latest completed M1 bar for %s is stale (%s vs %s, %.0fs lag); skipping.",
                    sym,
                    bar_time.tz_convert(TZ_IST).strftime("%H:%M"),
                    closed_before.tz_convert(TZ_IST).strftime("%H:%M"),
                    lag_sec,
                )
                continue

            signal = latest_scalp_signal(closed_bars, cfg_s)
            if signal is None:
                continue
            if signal.entry_bar_time.tz_convert("UTC") != closed_before:
                log.debug(
                    "[SCALP] %s latest signal entry_bar=%s != closed_before=%s (bar_time=%s)",
                    sym,
                    signal.entry_bar_time.tz_convert(TZ_IST).strftime("%H:%M"),
                    closed_before.tz_convert(TZ_IST).strftime("%H:%M"),
                    bar_time.tz_convert(TZ_IST).strftime("%H:%M"),
                )
                continue
            if dry_run:
                log.info("[DRY RUN] M%d scalp signal on %s: %s", cfg_s.scalp_tf_minutes, sym, signal)
                continue

            try:
                q = _get_live_order_quote(broker, sym, scalping_execution_config(cfg_s))
            except Exception as exc:
                log.error("Failed to get quote for %s: %s", sym, exc)
                continue
            if q is None:
                continue
            bid, order_cfg = q
            order = build_order(signal, bid, broker.get_account_balance(), order_cfg)
            if order is None:
                log.info("Scalp signal on %s skipped because stop distance is outside bounds.", sym)
                continue
            ticket = broker.place_order(order)
            if ticket:
                session_tickets.add(ticket)
                trades_today[sym] += 1
                log.info(
                    "[SCALP] %s %s %.2fL | %.2fR target | max %d min | %d/%d today",
                    sym,
                    order.direction.name,
                    order.lot_size,
                    cfg_s.scalp_target_r,
                    cfg_s.scalp_max_holding_minutes,
                    trades_today[sym],
                    cfg_s.scalp_max_trades_per_day,
                )
                if notifier.is_enabled:
                    notifier.notify_order(order, ticket)

        bar_count += 1
    else:
        end_reason = "max-bars"

    total_trades = sum(trades_today.values())
    try:
        end_equity = broker.get_account_balance()
    except Exception:
        end_equity = start_balance

    if hasattr(notifier, "flush"):
        notifier.flush(timeout=2.0)
    return trade_date, end_reason, total_trades, end_equity


def _run_scalping_live(
    broker: BrokerBase,
    symbols: list[str],
    cfg: Config,
    dry_run: bool,
    poll_interval_sec: float,
    wait_for_arm: bool,
    max_bars: Optional[int],
    skip_bar_wait: bool,
    continuous: bool = True,
) -> None:
    """Run the selectable scalper continuously across trading sessions or once."""
    notifier = _make_notifier(cfg)
    if not (continuous and max_bars is None):
        _run_scalp_session(
            broker, symbols, cfg, dry_run, poll_interval_sec,
            wait_for_arm, max_bars, skip_bar_wait, notifier,
        )
        return

    _run_continuous_loop(
        broker, symbols, cfg, dry_run, poll_interval_sec,
        wait_for_arm, skip_bar_wait, "scalping", _run_scalp_session, notifier,
    )


def _close_scalp_positions(broker: BrokerBase, tickets: set[str]) -> None:
    """Close positions opened by this scalping session, not unrelated account trades."""
    for position in broker.get_open_positions():
        if position["ticket"] in tickets:
            broker.close_position(position["ticket"])
