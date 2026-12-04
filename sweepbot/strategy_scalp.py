"""M5 London-session rolling sweep-and-reject signals for the scalping profile."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from sweepbot.config import CFG, TZ_IST
from sweepbot.data.timeutil import get_session_times
from sweepbot.strategy import Direction, Signal


def scalping_execution_config(cfg=CFG):
    """Apply scalp-only order and holding parameters without changing sweep mode."""
    return replace(
        cfg,
        target_r=cfg.scalp_target_r,
        min_stop_pips=cfg.scalp_min_stop_pips,
        max_stop_pips=cfg.scalp_max_stop_pips,
        stop_buffer_pips=cfg.scalp_stop_buffer_pips,
        max_holding_minutes=cfg.scalp_max_holding_minutes,
        enable_breakeven=False,
    )


def _resample_completed_tf(m1: pd.DataFrame, tf_minutes: int) -> pd.DataFrame:
    """Resample M1 bars to left-labelled TF bars and drop any incomplete trailing bar."""
    if m1.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close"])

    ohlc = (
        m1.resample(f"{tf_minutes}min", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    if ohlc.empty:
        return ohlc

    cutoff = m1.index.max() + pd.Timedelta(minutes=1)
    completed = ohlc.index + pd.Timedelta(minutes=tf_minutes) <= cutoff
    return ohlc.loc[completed]


def _compute_signal_frame(m1: pd.DataFrame, cfg=CFG) -> pd.DataFrame:
    """Compute M5 rolling-range two-candle sweep-and-reject signal columns."""
    bars = _resample_completed_tf(m1, cfg.scalp_tf_minutes)
    if len(bars) < cfg.scalp_lookback_bars + 3:
        return pd.DataFrame()

    prior_high = bars["high"].rolling(cfg.scalp_lookback_bars).max().shift(1)
    prior_low = bars["low"].rolling(cfg.scalp_lookback_bars).min().shift(1)

    close = bars["close"]
    open_ = bars["open"]
    high = bars["high"]
    low = bars["low"]

    prev_close = close.shift(1)
    two_bars_ago_close = close.shift(2)
    prev_prior_high = prior_high.shift(1)
    prev_prior_low = prior_low.shift(1)

    sweep = cfg.scalp_sweep_min_pips * cfg.pip

    long_signal = (
        (low.shift(1) <= prev_prior_low - sweep)
        & (two_bars_ago_close > prev_prior_low)
        & (prev_close <= prev_prior_low)
        & (close > prev_prior_low)
        & (close > open_)
    )
    short_signal = (
        (high.shift(1) >= prev_prior_high + sweep)
        & (two_bars_ago_close < prev_prior_high)
        & (prev_close >= prev_prior_high)
        & (close < prev_prior_high)
        & (close < open_)
    )

    if cfg.scalp_min_rejection_ratio > 0:
        rng = (high - low).replace(0, np.nan)
        long_signal = long_signal & (((close - low) / rng) >= cfg.scalp_min_rejection_ratio)
        short_signal = short_signal & (((high - close) / rng) >= cfg.scalp_min_rejection_ratio)

    return pd.DataFrame(
        {
            "long_signal": long_signal.fillna(False),
            "short_signal": short_signal.fillna(False),
            "level_low": prev_prior_low,
            "level_high": prev_prior_high,
            "extreme_low": np.minimum(low.to_numpy(), low.shift(1).to_numpy()),
            "extreme_high": np.maximum(high.to_numpy(), high.shift(1).to_numpy()),
        },
        index=bars.index,
    )


def _entry_in_session(entry_bar_ist: pd.Timestamp, cfg=CFG) -> bool:
    """Return True if *entry_bar_ist* falls inside the configured scalping entry window."""
    date = entry_bar_ist.date()
    session = get_session_times(date)
    start = pd.Timestamp(date, tz=TZ_IST) + pd.Timedelta(
        hours=cfg.scalp_session_start_h, minutes=cfg.scalp_session_start_m
    )
    end = session.entry_start_ist if cfg.scalp_end_at_ny_open else session.time_exit_ist
    return bool(start <= entry_bar_ist < end)


def _signal_from_row(bar_time: pd.Timestamp, row: pd.Series, cfg=CFG) -> Signal | None:
    """Build a Signal if the completed bar triggers a valid in-window setup."""
    is_long = bool(row["long_signal"])
    is_short = bool(row["short_signal"])
    if not is_long and not is_short:
        return None

    entry_bar_ist = (bar_time + pd.Timedelta(minutes=cfg.scalp_tf_minutes)).tz_convert(TZ_IST)
    if not _entry_in_session(entry_bar_ist, cfg):
        return None

    return Signal(
        direction=Direction.LONG if is_long else Direction.SHORT,
        level_name="M5_SR2",
        level_price=float(row["level_low"] if is_long else row["level_high"]),
        pattern="m5_sweep_reject",
        extreme=float(row["extreme_low"] if is_long else row["extreme_high"]),
        entry_bar_time=entry_bar_ist,
    )


def latest_scalp_signal(m1: pd.DataFrame, cfg=CFG) -> Signal | None:
    """Return a scalp signal based only on the latest completed M5 bar."""
    frame = _compute_signal_frame(m1, cfg)
    if frame.empty:
        return None
    return _signal_from_row(frame.index[-1], frame.iloc[-1], cfg)


def scalp_signals(m1: pd.DataFrame, cfg=CFG) -> list[Signal]:
    """Build all M5 scalping signals from historical M1 data without look-ahead."""
    frame = _compute_signal_frame(m1, cfg)
    if frame.empty:
        return []

    tf_delta = pd.Timedelta(minutes=cfg.scalp_tf_minutes)
    entry_times_ist = (frame.index + tf_delta).tz_convert(TZ_IST)

    # Vectorized session-window mask per calendar date
    eligible = np.zeros(len(frame), dtype=bool)
    date_values = entry_times_ist.date
    group_starts = np.r_[0, np.flatnonzero(date_values[1:] != date_values[:-1]) + 1]
    for group_start in group_starts:
        date = date_values[group_start]
        session = get_session_times(date)
        local_start = pd.Timestamp(date, tz=TZ_IST) + pd.Timedelta(
            hours=cfg.scalp_session_start_h, minutes=cfg.scalp_session_start_m
        )
        local_end = session.entry_start_ist if cfg.scalp_end_at_ny_open else session.time_exit_ist
        left = entry_times_ist.searchsorted(local_start, side="left")
        right = entry_times_ist.searchsorted(local_end, side="left")
        eligible[left:right] = True

    active_mask = (frame["long_signal"].to_numpy() | frame["short_signal"].to_numpy()) & eligible
    candidates = np.flatnonzero(active_mask)

    long_arr = frame["long_signal"].to_numpy()
    lvl_low = frame["level_low"].to_numpy()
    lvl_high = frame["level_high"].to_numpy()
    ext_low = frame["extreme_low"].to_numpy()
    ext_high = frame["extreme_high"].to_numpy()

    signals: list[Signal] = []
    for pos in candidates:
        is_long = bool(long_arr[pos])
        signals.append(
            Signal(
                direction=Direction.LONG if is_long else Direction.SHORT,
                level_name="M5_SR2",
                level_price=float(lvl_low[pos] if is_long else lvl_high[pos]),
                pattern="m5_sweep_reject",
                extreme=float(ext_low[pos] if is_long else ext_high[pos]),
                entry_bar_time=entry_times_ist[pos],
            )
        )
    return signals
