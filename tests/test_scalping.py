from dataclasses import replace
import pandas as pd
import pytest

from sweepbot.config import Config, TZ_IST
from sweepbot.engine.scalping import run_scalping_backtest
from sweepbot.strategy import Direction
from sweepbot.strategy_scalp import latest_scalp_signal, scalp_signals


def _sweep_reject_m1_bars(
    start_ist: str = "2025-06-10 10:00:00",
    add_incomplete_tail: bool = False,
) -> pd.DataFrame:
    """
    Build synthetic M1 bars (41 M5 bars = 205 minutes) where:
      - Bars 0..37 consolidate between 1.1000 and 1.1020
      - M5 bar 38 sweeps below 1.1000 (low 1.0997, >= 1.5 pips) and closes at 1.0999
      - M5 bar 39 closes bullish back above 1.1000 (1.1003, > open) -> LONG signal!
      - M5 bar 40+ runs up to hit 2.5R TP
    """
    start_utc = pd.Timestamp(start_ist, tz=TZ_IST).tz_convert("UTC")
    rows = []

    def add_m5_bar(o: float, h: float, l: float, c: float, n_min: int = 5):
        for m in range(n_min):
            bar_o = o if m == 0 else c
            bar_h = h if m == 2 else max(o, c)
            bar_l = l if m == 1 else min(o, c)
            bar_c = c if m == n_min - 1 else (o + c) / 2.0
            rows.append({
                "open": bar_o,
                "high": bar_h,
                "low": bar_l,
                "close": bar_c,
                "tick_volume": 50,
            })

    # 38 consolidation M5 bars: rolling low = 1.1000, rolling high = 1.1020
    for i in range(38):
        if i % 2 == 0:
            add_m5_bar(1.1005, 1.1020, 1.1000, 1.1012)
        else:
            add_m5_bar(1.1012, 1.1018, 1.1002, 1.1008)

    # Bar 38 (sweep bar): low = 1.0996 (4 pips below 1.1000), close = 1.0999 (below 1.1000)
    add_m5_bar(1.1008, 1.1008, 1.0996, 1.0999)

    # Bar 39 (confirmation bar): bullish close back above 1.1000 -> entry at bar 40
    # Risk from ~1.1005 to (1.0996 - 0.0001) = 10 pips (inside [7, 20] pips)
    add_m5_bar(1.0999, 1.1006, 1.0998, 1.1005)

    # Bar 40+ (target hit up to 3.5R -> ~1.1043)
    add_m5_bar(1.1005, 1.1048, 1.1003, 1.1044)
    add_m5_bar(1.1044, 1.1050, 1.1040, 1.1048)

    if add_incomplete_tail:
        rows.append({
            "open": 1.1038,
            "high": 1.1039,
            "low": 1.1037,
            "close": 1.1038,
            "tick_volume": 10,
        })

    index = pd.date_range(start_utc, periods=len(rows), freq="min")
    return pd.DataFrame(rows, index=index)


class TestM5ScalpSignals:
    def test_detects_m5_two_candle_sweep_reject_for_next_bar(self):
        bars = _sweep_reject_m1_bars()
        cfg = Config(strategy_mode="scalping")

        # Up to end of bar 39 (40 M5 bars * 5 = 200 M1 bars)
        signal = latest_scalp_signal(bars.iloc[:200], cfg)

        assert signal is not None
        assert signal.direction == Direction.LONG
        assert signal.pattern == "m5_sweep_reject"
        assert signal.level_name == "M5_SR2"
        assert signal.extreme == pytest.approx(1.0996)
        assert signal.entry_bar_time == (bars.index[195] + pd.Timedelta(minutes=5)).tz_convert(TZ_IST)

    def test_does_not_signal_before_confirmation_bar_completes(self):
        bars = _sweep_reject_m1_bars()
        cfg = Config(strategy_mode="scalping")

        # 198 M1 bars leaves M5 bar 39 incomplete (only 3 minutes closed)
        signal = latest_scalp_signal(bars.iloc[:198], cfg)

        assert signal is None

    def test_blocks_entries_at_or_after_ny_open_when_configured(self):
        # Start so bar 40 opens at 17:30 IST (NY open on summer date 2025-06-10)
        bars = _sweep_reject_m1_bars(start_ist="2025-06-10 14:10:00")
        cfg_london_only = Config(strategy_mode="scalping", scalp_end_at_ny_open=True)
        cfg_full_session = Config(strategy_mode="scalping", scalp_end_at_ny_open=False)

        assert scalp_signals(bars, cfg_london_only) == []
        assert len(scalp_signals(bars, cfg_full_session)) == 1

    def test_backtest_uses_scalp_target_and_shared_cost_model(self, capsys):
        bars = _sweep_reject_m1_bars()
        cfg = Config(
            strategy_mode="scalping",
            risk_per_trade_pct=1.0,
            scalp_min_stop_pips=7.0,
            scalp_max_portfolio_trades_per_day=2,
        )

        trades, metrics = run_scalping_backtest(
            bars,
            cfg=cfg,
            print_log=False,
            title="Scalp test",
        )
        capsys.readouterr()

        assert len(trades) == 1
        assert trades[0].order.signal.pattern == "m5_sweep_reject"
        assert trades[0].exit_reason.name == "TARGET"
        assert trades[0].gross_r == pytest.approx(cfg.scalp_target_r)
        assert trades[0].net_r < trades[0].gross_r
        assert metrics.trade_count == 1

    def test_portfolio_daily_cap_and_defaults(self):
        from types import SimpleNamespace
        from sweepbot.engine.scalping import apply_portfolio_daily_cap

        cfg = Config(strategy_mode="scalping")
        assert cfg.risk_per_trade_pct == 1.0
        assert cfg.scalp_max_trades_per_day == 1
        assert cfg.scalp_max_portfolio_trades_per_day == 1
        assert cfg.scalp_sweep_min_pips == 2.5
        assert cfg.scalp_min_stop_pips == 11.0
        assert cfg.scalp_max_stop_pips == 25.0
        assert cfg.scalp_target_r == 3.5
        assert cfg.scalp_max_holding_minutes == 300
        assert cfg.max_spread_pips == 2.5
        assert cfg.scalp_min_rejection_ratio == 0.5

        day1 = pd.Timestamp("2025-06-10 13:00:00", tz=TZ_IST)
        day2 = pd.Timestamp("2025-06-11 13:00:00", tz=TZ_IST)
        mock_trades = [
            SimpleNamespace(entry_time=day1 + pd.Timedelta(minutes=10 * i)) for i in range(4)
        ] + [
            SimpleNamespace(entry_time=day2 + pd.Timedelta(minutes=10 * i)) for i in range(3)
        ]

        capped = apply_portfolio_daily_cap(mock_trades, max_trades_per_day=2)
        assert len(capped) == 4
        assert [t.entry_time.date() for t in capped].count(day1.date()) == 2
        assert [t.entry_time.date() for t in capped].count(day2.date()) == 2

    def test_shared_equity_portfolio_backtest_compounds_and_caps_in_time_order(self, capsys):
        from sweepbot.engine.scalping import run_scalping_portfolio_backtest

        bars_eur = _sweep_reject_m1_bars(start_ist="2025-06-10 10:00:00")
        bars_gbp = _sweep_reject_m1_bars(start_ist="2025-06-10 11:00:00")
        bars_aud = _sweep_reject_m1_bars(start_ist="2025-06-10 12:00:00")

        cfg = Config(
            strategy_mode="scalping",
            risk_per_trade_pct=1.0,
            scalp_min_stop_pips=7.0,
            scalp_max_portfolio_trades_per_day=2,
        )
        assert cfg.enable_breakeven is False

        results, metrics, summaries = run_scalping_portfolio_backtest(
            {"EURUSD": bars_eur, "GBPUSD": bars_gbp, "AUDUSD": bars_aud},
            account_balance=10_000.0,
            cfg=cfg,
            print_log=False,
        )
        capsys.readouterr()

        # Portfolio cap = 2 trades/day in time order (EURUSD then GBPUSD; 3rd AUDUSD skipped)
        assert len(results) == 2
        assert [r.order.symbol for r in results] == ["EURUSD", "GBPUSD"]
        # Second trade entered after first closed -> compounded account_balance > 10_000
        assert results[1].order.account_balance > 10_000.0
        assert metrics.trade_count == 2
        assert summaries["AUDUSD"][0] == 0

    def test_portfolio_backtest_respects_spread_and_commission_overrides(self, capsys):
        from dataclasses import replace
        from sweepbot.engine.scalping import run_scalping_portfolio_backtest

        bars_eur = _sweep_reject_m1_bars(start_ist="2025-06-10 10:00:00")
        bars_gbp = _sweep_reject_m1_bars(start_ist="2025-06-10 11:00:00")

        cfg_low = Config(
            strategy_mode="scalping",
            spread_pips=0.2,
            commission_usd_per_lot=3.0,
            scalp_min_stop_pips=7.0,
            scalp_max_portfolio_trades_per_day=2,
        )
        cfg_high = replace(cfg_low, spread_pips=1.5, commission_usd_per_lot=12.0)

        res_low, m_low, _ = run_scalping_portfolio_backtest(
            {"EURUSD": bars_eur, "GBPUSD": bars_gbp}, cfg=cfg_low, print_log=False
        )
        res_high, m_high, _ = run_scalping_portfolio_backtest(
            {"EURUSD": bars_eur, "GBPUSD": bars_gbp}, cfg=cfg_high, print_log=False
        )
        capsys.readouterr()

        assert len(res_low) == 2
        assert len(res_high) == 2
        assert m_high.commission_drag > m_low.commission_drag
        assert m_high.total_net_r < m_low.total_net_r

    def test_live_replay_signals_match_batch_scalp_signals(self):
        """Step-by-step live M5 replay via latest_scalp_signal matches batch scalp_signals."""
        bars_a = _sweep_reject_m1_bars(start_ist="2025-06-10 10:00:00")
        bars_b = _sweep_reject_m1_bars(start_ist="2025-06-10 13:35:00")
        # Stitch two non-overlapping windows inside the London session into one M1 series
        gap_idx = pd.date_range(
            bars_a.index[-1] + pd.Timedelta(minutes=1),
            bars_b.index[0] - pd.Timedelta(minutes=1),
            freq="min",
        )
        gap_df = pd.DataFrame(
            {
                "open": 1.1010,
                "high": 1.1012,
                "low": 1.1008,
                "close": 1.1010,
                "tick_volume": 20,
            },
            index=gap_idx,
        )
        m1_slice = pd.concat([bars_a, gap_df, bars_b])
        cfg = Config(strategy_mode="scalping", scalp_min_stop_pips=7.0)

        batch_signals = scalp_signals(m1_slice, cfg)
        assert len(batch_signals) == 2

        live_signals = []
        # Walk every M5 close boundary just as runner._run_scalp_session does
        m5_boundaries = m1_slice.index[m1_slice.index.minute % 5 == 0]
        for closed_before in m5_boundaries:
            closed_bars = m1_slice.loc[m1_slice.index < closed_before]
            if closed_bars.empty:
                continue
            sig = latest_scalp_signal(closed_bars, cfg)
            if sig is not None and sig.entry_bar_time.tz_convert("UTC") == closed_before:
                live_signals.append(sig)

        assert live_signals == batch_signals
