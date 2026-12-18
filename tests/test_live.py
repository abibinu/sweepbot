"""
tests/test_live.py
------------------
Unit tests for live/paper trading and MT5 adapter.
Verifies SDD §9 requirements:
  - PaperBroker: virtual execution, order placement, position tracking
  - MT5Broker State Recovery (CRITICAL):
      Detects existing open positions upon init/reconnection,
      blocks new entry orders to prevent double-firing after restart/network drop,
      resumes normal trading once recovered positions are closed.
  - Hard kill switch behavior when daily loss hits -1.5%
"""
from unittest.mock import MagicMock
import pytest
import pandas as pd
from zoneinfo import ZoneInfo

from sweepbot.config import CFG
from sweepbot.live.paper import PaperBroker
from sweepbot.live.mt5 import MT5Broker
from sweepbot.risk import OrderSpec
from sweepbot.strategy import Direction, Signal

TZ_IST = ZoneInfo("Asia/Kolkata")


def _make_dummy_order(
    direction=Direction.LONG,
    symbol: str = "EURUSD",
    entry_price: float = 1.0900,
    stop_price: float = 1.0880,
    target_price: float = 1.0940,
    risk_pips: float = 20.0,
    lot_size: float = 0.10,
) -> OrderSpec:
    sig = Signal(
        direction=direction,
        level_name="PDL",
        level_price=entry_price,
        pattern="one_candle",
        extreme=stop_price,
        entry_bar_time=pd.Timestamp("2025-06-10 18:00:00", tz=TZ_IST),
    )
    return OrderSpec(
        signal=sig,
        direction=direction,
        entry_price=entry_price,
        stop_price=stop_price,
        target_price=target_price,
        risk_pips=risk_pips,
        lot_size=lot_size,
        account_balance=10_000.0,
        risk_amount_usd=20.0,
        commission_usd=0.30,
        symbol=symbol,
    )


class TestPaperBroker:
    def test_place_and_close_order(self):
        broker = PaperBroker(cfg=CFG)
        order = _make_dummy_order(Direction.LONG)

        ticket = broker.place_order(order)
        assert ticket is not None

        positions = broker.get_open_positions("EURUSD")
        assert len(positions) == 1
        assert positions[0]["ticket"] == ticket
        assert positions[0]["direction"] == "LONG"
        assert positions[0]["lots"] == 0.10

        # Close position
        closed = broker.close_position(ticket)
        assert closed is True
        assert len(broker.get_open_positions("EURUSD")) == 0
        assert len(broker._closed_trades) == 1

    def test_scalping_live_execution_accepts_non_paper_broker(self, monkeypatch):
        from dataclasses import replace
        from sweepbot.live import runner

        called = {}
        monkeypatch.setattr(
            runner,
            "_run_scalping_live",
            lambda broker, symbols, cfg, dry_run, *args, **kwargs: called.update({
                "symbols": symbols,
                "dry_run": dry_run,
                "mode": cfg.strategy_mode,
            }),
        )

        runner.run_live(
            broker=MagicMock(),
            symbols=["EURUSD"],
            cfg=replace(CFG, strategy_mode="scalping"),
            dry_run=False,
            wait_for_arm=False,
        )

        assert called == {"symbols": ["EURUSD"], "dry_run": False, "mode": "scalping"}


class TestMT5StateRecovery:
    """CRITICAL requirement in SDD §9: State Recovery prevents double-firing."""

    def test_state_recovery_blocks_new_entries(self):
        # Create a mock MT5 module
        mock_mt5 = MagicMock()
        mock_mt5.initialize.return_value = True
        mock_mt5.terminal_info.return_value = "MockTerminal"

        # Simulate an existing active position on EURUSD before bot started
        mock_pos = MagicMock()
        mock_pos.ticket = 998877
        mock_pos.type = 0  # ORDER_TYPE_BUY
        mock_pos.volume = 0.50
        mock_pos.price_open = 1.0905
        mock_pos.sl = 1.0885
        mock_pos.tp = 1.0945
        mock_pos.time = 1749550000  # POSIX timestamp

        # positions_get returns this active position
        mock_mt5.positions_get.return_value = [mock_pos]

        broker = MT5Broker(cfg=CFG)
        broker._mt5 = mock_mt5
        broker._connected = True

        # Run state recovery
        broker._recover_state()

        assert "998877" in broker._recovered_tickets
        assert broker.has_recovered_positions is True

        # Now attempt to place a new order: it MUST be blocked!
        new_order = _make_dummy_order(Direction.LONG)
        ticket = broker.place_order(new_order)

        # Blocked: returns None, order_send never called
        assert ticket is None
        mock_mt5.order_send.assert_not_called()

    def test_state_recovery_unblocks_after_positions_close(self):
        mock_mt5 = MagicMock()
        mock_mt5.initialize.return_value = True

        # Initially active position
        mock_pos = MagicMock()
        mock_pos.ticket = 12345
        mock_pos.type = 0
        mock_pos.volume = 0.10
        mock_pos.price_open = 1.0900
        mock_pos.sl = 1.0880
        mock_pos.tp = 1.0940
        mock_pos.time = 1749550000

        mock_mt5.positions_get.return_value = [mock_pos]

        broker = MT5Broker(cfg=CFG)
        broker._mt5 = mock_mt5
        broker._connected = True
        broker._recover_state()

        assert broker.has_recovered_positions is True

        # Once position closes in MT5, positions_get returns []
        mock_mt5.positions_get.return_value = []
        assert broker.has_recovered_positions is False

        # Now placing an order is allowed
        mock_result = MagicMock()
        mock_result.retcode = mock_mt5.TRADE_RETCODE_DONE = 10009
        mock_result.order = 54321
        mock_result.price = 1.0900
        mock_mt5.order_send.return_value = mock_result

        # Mock tick data for ask
        mock_tick = MagicMock()
        mock_tick.ask = 1.0902
        mock_tick.bid = 1.0900
        mock_mt5.symbol_info_tick.return_value = mock_tick

        new_order = _make_dummy_order(Direction.LONG)
        ticket = broker.place_order(new_order)
        assert ticket == "54321"
        mock_mt5.order_send.assert_called_once()

    def test_clean_start_with_no_existing_positions(self):
        mock_mt5 = MagicMock()
        mock_mt5.initialize.return_value = True
        mock_mt5.positions_get.return_value = []

        broker = MT5Broker(cfg=CFG)
        broker._mt5 = mock_mt5
        broker._connected = True
        broker._recover_state()

        assert len(broker._recovered_tickets) == 0
        assert broker.has_recovered_positions is False


class TestPaperBrokerAdvanced:
    def test_balance_compounding_on_win_and_loss(self):
        broker = PaperBroker(cfg=CFG, initial_balance=10_000.0)
        order = _make_dummy_order(
            direction=Direction.LONG,
            symbol="EURUSD",
            entry_price=1.0900,
            stop_price=1.0880,
            target_price=1.0940,
            risk_pips=20.0,
            lot_size=0.10,
        )

        ticket = broker.place_order(order)
        # Commission ($0.30) deducted on open
        assert broker._balance == pytest.approx(9999.70)

        # Close at target (1.0940): +40 pips -> 40 * $10/pip * 0.10 = +$40.00 gross
        broker.close_position(ticket, exit_price=1.0940)
        assert broker._balance == pytest.approx(9999.70 + 40.0)
        assert len(broker._closed_trades) == 1

        tr = broker._closed_trades[0]
        assert tr["gross_pnl_usd"] == pytest.approx(40.0)
        assert tr["net_pnl_usd"] == pytest.approx(39.70)
        assert tr["net_r"] == pytest.approx(39.70 / 20.0, abs=0.01)

    def test_unrealized_pnl_in_equity(self):
        mock_mt5 = MagicMock()
        mock_tick = MagicMock()
        mock_tick.bid = 1.0920  # +20 pips floating profit
        mock_mt5.symbol_info_tick.return_value = mock_tick

        broker = PaperBroker(mt5_module=mock_mt5, cfg=CFG, initial_balance=10_000.0)
        order = _make_dummy_order(
            direction=Direction.LONG,
            symbol="EURUSD",
            entry_price=1.0900,
            stop_price=1.0880,
            target_price=1.0940,
            risk_pips=20.0,
            lot_size=0.10,
        )
        broker.place_order(order)

        # Realized balance is 9999.70
        # Floating unrealized = +20 pips * $10 * 0.10 lots = +$20.00
        # Equity should equal 10019.70
        equity = broker.get_account_balance()
        assert equity == pytest.approx(10_019.70)

    def test_dynamic_breakeven_trailing(self):
        mock_mt5 = MagicMock()
        mock_tick = MagicMock()
        mock_mt5.symbol_info_tick.return_value = mock_tick

        broker = PaperBroker(mt5_module=mock_mt5, cfg=CFG, initial_balance=10_000.0)
        order = _make_dummy_order(
            direction=Direction.LONG,
            symbol="EURUSD",
            entry_price=1.0900,
            stop_price=1.0880,
            target_price=1.0940,
            risk_pips=20.0,
            lot_size=0.10,
        )
        ticket = broker.place_order(order)
        pos = broker._positions[ticket]

        # 1. Price below trigger (+1.3R = 26 pips -> 1.0926)
        mock_tick.bid = 1.0915
        broker.check_sl_tp()
        assert pos.breakeven_active is False
        assert pos.sl == 1.0880

        # 2. Price reaches +1.35R (1.0927) -> breakeven triggered
        mock_tick.bid = 1.0927
        broker.check_sl_tp()
        assert pos.breakeven_active is True
        # SL moved to open + buffer (1.0900 + 0.2 pips = 1.09002)
        assert pos.sl == pytest.approx(1.09002, abs=1e-5)

        # 3. Price drops back to 1.0900 -> SL hit at 1.09002 (near scratch, protected profit)
        mock_tick.bid = 1.0900
        closed = broker.check_sl_tp()
        assert ticket in closed
        assert ticket not in broker._positions
        assert len(broker._closed_trades) == 1
        assert broker._closed_trades[0]["net_r"] >= -0.05  # near breakeven, not -1.0R!

    def test_multi_pair_pip_sizing_jpy(self):
        broker = PaperBroker(cfg=CFG, initial_balance=10_000.0)
        order = _make_dummy_order(
            direction=Direction.LONG,
            symbol="USDJPY",
            entry_price=150.00,
            stop_price=149.80,
            target_price=150.40,
            risk_pips=20.0,
            lot_size=0.10,
        )
        ticket = broker.place_order(order)
        assert broker._positions[ticket].symbol == "USDJPY"

        # Exit at TP 150.40 (+40 pips)
        # JPY pip = 0.01 -> 40 pips = 0.40 / 0.01. USD/pip/lot = 1000 / 150.40 = ~6.6489 USD.
        broker.close_position(ticket, exit_price=150.40)
        tr = broker._closed_trades[0]
        assert tr["gross_pnl_usd"] == pytest.approx(40.0 * (1000.0 / 150.40) * 0.10, abs=0.1)
        assert tr["net_r"] > 1.8  # close to +2R target

    def test_multi_pair_position_tracking(self):
        broker = PaperBroker(cfg=CFG)
        order_eur = _make_dummy_order(symbol="EURUSD", entry_price=1.0900, stop_price=1.0880)
        order_jpy = _make_dummy_order(symbol="USDJPY", entry_price=150.00, stop_price=149.80)

        t_eur = broker.place_order(order_eur)
        t_jpy = broker.place_order(order_jpy)

        all_open = broker.get_open_positions()
        assert len(all_open) == 2

        eur_open = broker.get_open_positions("EURUSD")
        assert len(eur_open) == 1
        assert eur_open[0]["ticket"] == t_eur

        jpy_open = broker.get_open_positions("USDJPY")
        assert len(jpy_open) == 1
        assert jpy_open[0]["ticket"] == t_jpy


class TestPortfolioLiveRunner:
    def test_print_portfolio_dashboard(self):
        from sweepbot.config import Config
        from sweepbot.levels import DayLevels
        from sweepbot.live.runner import print_portfolio_dashboard

        levels_eur = DayLevels(
            date=pd.Timestamp("2026-10-30").date(),
            pdh=1.0950,
            pdl=1.0850,
            asia_h=1.0920,
            asia_l=1.0880,
            lon_h=1.0930,
            lon_l=1.0870,
            asia_bar_count=400,
            lon_bar_count=300,
        )
        levels_map = {"EURUSD": levels_eur}
        cfg_map = {"EURUSD": Config.for_symbol("EURUSD")}

        # Verify running without exceptions
        print_portfolio_dashboard(
            levels_map=levels_map,
            cfg_map=cfg_map,
            start_balance=10_000.0,
            kill_threshold=9850.0,
            trade_date=pd.Timestamp("2026-10-30").date(),
        )

    def test_portfolio_runner_clean_single_bar_execution(self, monkeypatch):
        from dataclasses import replace
        from sweepbot.levels import DayLevels
        from sweepbot.live.runner import run_live

        mock_broker = MagicMock()
        mock_broker.get_account_balance.return_value = 10_000.0

        levels_valid = DayLevels(
            date=pd.Timestamp("2026-10-30").date(),
            pdh=1.0950,
            pdl=1.0850,
            asia_h=1.0920,
            asia_l=1.0880,
            lon_h=1.0930,
            lon_l=1.0870,
            asia_bar_count=400,
            lon_bar_count=300,
        )
        monkeypatch.setattr("sweepbot.live.runner.compute_levels", lambda m1, d: levels_valid)

        # Mock M1 bars for M15 processing
        idx_recent = pd.date_range("2026-10-30 11:30:00", periods=60, freq="1min", tz="UTC")
        df_recent = pd.DataFrame({
            "open": [1.0900] * 60,
            "high": [1.0910] * 60,
            "low": [1.0890] * 60,
            "close": [1.0905] * 60,
            "tick_volume": [50] * 60,
        }, index=idx_recent)
        df_recent.index.name = "timestamp"

        mock_broker.get_m1_bars.return_value = df_recent
        mock_broker.get_open_positions.return_value = []

        # Run with max_bars=1, dry_run=True, wait_for_arm=False
        run_live(
            broker=mock_broker,
            symbols=["EURUSD"],
            cfg=replace(CFG, telegram_bot_token="", telegram_chat_id=""),
            dry_run=True,
            wait_for_arm=False,
            max_bars=1,
            skip_bar_wait=True,
            poll_interval_sec=0.01,
        )

        assert mock_broker.get_account_balance.called

    def test_portfolio_runner_kill_switch(self, monkeypatch):
        from dataclasses import replace
        from sweepbot.levels import DayLevels
        from sweepbot.live.runner import run_live

        mock_broker = MagicMock()
        # Initial balance 10,000 -> kill threshold 9850; then balance drops to 9800 -> kill switch triggers
        mock_broker.get_account_balance.side_effect = [10_000.0, 9800.0]

        levels_valid = DayLevels(
            date=pd.Timestamp("2026-10-30").date(),
            pdh=1.0950,
            pdl=1.0850,
            asia_h=1.0920,
            asia_l=1.0880,
            lon_h=1.0930,
            lon_l=1.0870,
            asia_bar_count=400,
            lon_bar_count=300,
        )
        monkeypatch.setattr("sweepbot.live.runner.compute_levels", lambda m1, d: levels_valid)

        idx = pd.date_range("2026-10-28 00:00:00", periods=2880, freq="1min", tz="UTC")
        df_hist = pd.DataFrame({
            "open": [1.0900] * 2880,
            "high": [1.0950] * 2880,
            "low": [1.0850] * 2880,
            "close": [1.0900] * 2880,
            "tick_volume": [100] * 2880,
        }, index=idx)
        mock_broker.get_m1_bars.return_value = df_hist
        mock_broker.get_open_positions.return_value = []

        run_live(
            broker=mock_broker,
            symbols=["EURUSD"],
            cfg=replace(CFG, telegram_bot_token="", telegram_chat_id=""),
            dry_run=True,
            wait_for_arm=False,
            max_bars=1,
            skip_bar_wait=True,
            poll_interval_sec=0.01,
        )

        # close_all_positions should be called when kill switch triggers
        mock_broker.close_all_positions.assert_called_once()



class TestTelegramNotifier:
    def test_notifier_disabled_without_credentials(self):
        from sweepbot.live.notify import TelegramNotifier
        notifier = TelegramNotifier()
        assert notifier.is_enabled is False
        assert notifier.send_message("Test") is False

    def test_notifier_send_message_mock(self, monkeypatch):
        from sweepbot.live.notify import TelegramNotifier
        from unittest.mock import MagicMock

        notifier = TelegramNotifier(bot_token="dummy_token", chat_id="123456")
        assert notifier.is_enabled is True

        mock_resp = MagicMock()
        mock_resp.read.return_value = b'{"ok": true}'
        mock_urlopen = MagicMock()
        mock_urlopen.return_value.__enter__.return_value = mock_resp

        monkeypatch.setattr("urllib.request.urlopen", mock_urlopen)

        ok = notifier.send_message("Hello world")
        assert ok is True
        mock_urlopen.assert_called_once()


class TestMT5Breakeven:
    def test_check_sl_tp_trails_breakeven_with_resolved_symbol(self):
        mock_mt5 = MagicMock()
        mock_mt5.TRADE_RETCODE_DONE = 10009
        mock_mt5.TRADE_ACTION_SLTP = 6
        mock_mt5.SYMBOL_TRADE_MODE_FULL = 4
        mock_mt5.ORDER_TYPE_BUY = 0

        mock_sym = MagicMock()
        mock_sym.name = "EURUSD+"
        mock_sym.trade_mode = 4
        mock_mt5.symbol_info.return_value = MagicMock(trade_mode=0)
        mock_mt5.symbols_get.return_value = [mock_sym]

        mock_pos = MagicMock()
        mock_pos.ticket = 777111
        mock_pos.symbol = "EURUSD+"
        mock_pos.type = 0
        mock_pos.volume = 0.50
        mock_pos.price_open = 1.0900
        mock_pos.sl = 1.0880
        mock_pos.tp = 1.0950
        mock_pos.time = 1749550000
        mock_mt5.positions_get.return_value = [mock_pos]

        # +1.2R on 20p stop = +24 pips -> 1.0924 triggers breakeven
        mock_tick = MagicMock(bid=1.0925, ask=1.0926)
        mock_mt5.symbol_info_tick.return_value = mock_tick
        mock_mt5.order_send.return_value = MagicMock(retcode=10009)

        broker = MT5Broker(cfg=CFG)
        broker._mt5 = mock_mt5
        broker._connected = True
        broker._active_orders["777111"] = _make_dummy_order(
            direction=Direction.LONG,
            symbol="EURUSD",
            entry_price=1.0900,
            stop_price=1.0880,
            target_price=1.0950,
            risk_pips=20.0,
        )

        broker.check_sl_tp()

        assert "777111" in broker._breakeven_active
        req = mock_mt5.order_send.call_args[0][0]
        assert req["action"] == 6
        assert req["symbol"] == "EURUSD+"
        assert req["sl"] == pytest.approx(1.09002, abs=1e-5)

        positions = broker.get_open_positions("EURUSD")
        assert len(positions) == 1
        assert positions[0]["symbol"] == "EURUSD+"
        mock_mt5.positions_get.assert_called_with(symbol="EURUSD+")


class TestContinuousDaemonAndMT5Resilience:
    def test_next_trading_session_after_hours_and_weekend_rollover(self):
        from dataclasses import replace
        from sweepbot.live.runner import _next_trading_session

        scalp_cfg = replace(CFG, strategy_mode="scalping")

        # 21:43 IST Tuesday is past 18:30 IST winter entry cutoff -> rolls to Wednesday 12:30 IST
        tue_night = pd.Timestamp("2026-12-08 21:43:00", tz=TZ_IST)
        sess_date, start_ist, entry_end, _ = _next_trading_session(tue_night, "scalping", scalp_cfg)
        assert sess_date.isoformat() == "2026-12-09"
        assert start_ist == pd.Timestamp("2026-12-09 12:30:00", tz=TZ_IST)
        assert entry_end == pd.Timestamp("2026-12-09 18:30:00", tz=TZ_IST)

        # Friday night -> skips Sat/Sun to Monday 12:30 IST
        fri_night = pd.Timestamp("2026-12-11 19:00:00", tz=TZ_IST)
        sess_date_mon, start_mon, _, _ = _next_trading_session(fri_night, "scalping", scalp_cfg)
        assert sess_date_mon.isoformat() == "2026-12-14"
        assert sess_date_mon.weekday() == 0
        assert start_mon == pd.Timestamp("2026-12-14 12:30:00", tz=TZ_IST)

        # Kill switch at 14:30 IST with after_date=Tue must NOT re-arm on Tue
        tue_midday = pd.Timestamp("2026-12-08 14:30:00", tz=TZ_IST)
        sess_after_kill, _, _, _ = _next_trading_session(
            tue_midday, "scalping", scalp_cfg, after_date=tue_midday.date()
        )
        assert sess_after_kill.isoformat() == "2026-12-09"

        # Sweep mode after 22:30 IST winter exit -> rolls to next weekday 18:25 IST
        sweep_cfg = replace(CFG, strategy_mode="sweep")
        tue_late_sweep = pd.Timestamp("2026-12-08 22:45:00", tz=TZ_IST)
        sw_date, sw_start, _, sw_exit = _next_trading_session(tue_late_sweep, "sweep", sweep_cfg)
        assert sw_date.isoformat() == "2026-12-09"
        assert sw_start == pd.Timestamp("2026-12-09 18:25:00", tz=TZ_IST)
        assert sw_exit == pd.Timestamp("2026-12-09 22:30:00", tz=TZ_IST)

    def test_continuous_loop_sleeps_across_sessions_and_handles_transient_errors(self, monkeypatch):
        import datetime as dt
        from dataclasses import replace
        from sweepbot.live import runner

        cfg = replace(
            CFG,
            strategy_mode="scalping",
            telegram_bot_token="tok",
            telegram_chat_id="chat",
        )
        slept_targets = []
        sent_messages = []

        monkeypatch.setattr(runner, "_now_ist", lambda: pd.Timestamp("2026-12-08 21:45:00", tz=TZ_IST))
        monkeypatch.setattr(runner, "_sleep_until", lambda target, **kw: slept_targets.append(target))
        monkeypatch.setattr(runner.time, "sleep", lambda _sec: None)

        call_count = {"n": 0}

        def fake_session(broker, symbols, c, dry_run, poll, wait_arm, max_b, skip_bw, notifier):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise ConnectionError("Temporary MT5 glitch")
            if call_count["n"] == 2:
                return dt.date(2026, 12, 9), "entry-window-ended", 1, 10250.0
            raise KeyboardInterrupt("Stop test loop")

        class FakeNotifier:
            is_enabled = True

            def notify_connection(self, status, details=""):
                sent_messages.append(("conn", status, details))

            def notify_error(self, context, error_msg):
                sent_messages.append(("error", context, error_msg))

            def notify_session_end(self, **kwargs):
                sent_messages.append(("session_end", kwargs["reason"], kwargs["next_session_str"]))

        fake_broker = MagicMock()
        fake_broker.ensure_connected.return_value = True

        with pytest.raises(KeyboardInterrupt):
            runner._run_continuous_loop(
                broker=fake_broker,
                symbol_list=["EURUSD"],
                cfg=cfg,
                dry_run=False,
                poll_interval_sec=0.01,
                wait_for_arm=True,
                skip_bar_wait=True,
                strategy_mode="scalping",
                session_fn=fake_session,
                notifier=FakeNotifier(),
            )

        assert call_count["n"] == 3
        assert len(slept_targets) >= 2
        assert any(m[0] == "error" and "Temporary MT5 glitch" in m[2] for m in sent_messages)
        assert any(m[0] == "session_end" and m[1] == "entry-window-ended" for m in sent_messages)

    def test_mt5_ensure_connected_reconnects_without_locking_own_orders(self):
        from dataclasses import replace

        cfg = replace(CFG, mt5_login=111, mt5_password="pw", mt5_server="Srv", mt5_path=r"C:\MT5\terminal64.exe")
        mock_mt5 = MagicMock()
        # First terminal_info() check fails (dropped connection), then reconnect succeeds
        mock_mt5.terminal_info.side_effect = [
            None,
            MagicMock(connected=True, trade_allowed=True),
        ]
        mock_mt5.initialize.return_value = True

        # Active own order already open in MT5 should not be added to _recovered_tickets
        own_pos = MagicMock()
        own_pos.ticket = 555001
        own_pos.symbol = "EURUSD"
        own_pos.type = 0
        own_pos.volume = 0.10
        own_pos.price_open = 1.0900
        own_pos.sl = 1.0880
        own_pos.tp = 1.0950
        own_pos.time = 1749550000
        mock_mt5.positions_get.return_value = [own_pos]

        broker = MT5Broker(cfg=cfg)
        broker._mt5 = mock_mt5
        broker._connected = True
        broker._active_orders["555001"] = _make_dummy_order()

        ok = broker.ensure_connected(max_retries=2, retry_delay_sec=0.0)
        assert ok is True
        mock_mt5.shutdown.assert_called_once()
        mock_mt5.initialize.assert_called_with(
            path=r"C:\MT5\terminal64.exe",
            login=111,
            password="pw",
            server="Srv",
        )
        assert "555001" not in broker._recovered_tickets

    def test_mt5_close_position_rounds_price(self):
        mock_mt5 = MagicMock()
        mock_mt5.ORDER_TYPE_BUY = 0
        mock_mt5.ORDER_TYPE_SELL = 1
        mock_mt5.TRADE_ACTION_DEAL = 1
        mock_mt5.ORDER_TIME_GTC = 0
        mock_mt5.ORDER_FILLING_IOC = 1
        mock_mt5.TRADE_RETCODE_DONE = 10009

        pos = MagicMock(ticket=888, symbol="USDJPY", type=0, volume=0.25)
        mock_mt5.positions_get.return_value = [pos]
        mock_mt5.symbol_info.return_value = MagicMock(digits=3)
        mock_mt5.symbol_info_tick.return_value = MagicMock(bid=150.12349, ask=150.12549)
        mock_mt5.order_send.return_value = MagicMock(retcode=10009, price=150.123)

        broker = MT5Broker(cfg=CFG)
        broker._mt5 = mock_mt5
        broker._connected = True

        assert broker.close_position("888") is True
        sent_req = mock_mt5.order_send.call_args[0][0]
        assert sent_req["price"] == 150.123

    def test_telegram_lifecycle_notifications_escape_html(self, monkeypatch):
        from sweepbot.live.notify import TelegramNotifier
        import json

        payloads = []

        class Resp:
            def read(self):
                return b'{"ok": true}'
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=5):
            payloads.append(json.loads(req.data.decode("utf-8"))["text"])
            return Resp()

        monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

        notifier = TelegramNotifier(bot_token="tok", chat_id="123")
        notifier.notify_breakeven("EURUSD", "11", 1.09002, trigger_r=1.2)
        notifier.notify_session_end("2026-12-08", "scalping", 2, 10250.5, "entry-window-ended", "2026-12-09 12:30 IST")
        notifier.notify_error("Feed", "ValueError: <bad & broken>")
        notifier.notify_termination("Interrupted", "live", "scalping", details="<Ctrl+C>")

        assert len(payloads) == 4
        assert "+1.2R reached" in payloads[0]
        assert "2026-12-09 12:30 IST" in payloads[1]
        assert "&lt;bad &amp; broken&gt;" in payloads[2]
        assert "SWEEPBOT PROCESS TERMINATED" in payloads[3]
        assert "&lt;Ctrl+C&gt;" in payloads[3]

    def test_telegram_retries_with_certifi_on_windows_ssl_verify_failure(self, monkeypatch):
        from sweepbot.live.notify import TelegramNotifier
        import json
        import ssl
        import urllib.error

        notifier = TelegramNotifier(bot_token="tok", chat_id="123")
        calls = []

        class Resp:
            def read(self):
                return b'{"ok": true}'
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=5, context=None):
            calls.append(context)
            if context is None:
                raise urllib.error.URLError(ssl.SSLCertVerificationError("self-signed certificate in certificate chain"))
            return Resp()

        monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
        ok = notifier.send_message("Hello SSL retry")
        assert ok is True
        assert len(calls) == 2
        assert calls[0] is None
        assert calls[1] is not None

    def test_mt5_get_m1_bars_converts_server_time_and_resolves_filling_mode(self):
        import numpy as np

        mock_mt5 = MagicMock()
        mock_mt5.SYMBOL_TRADE_MODE_FULL = 4
        mock_mt5.ORDER_FILLING_FOK = 0
        mock_mt5.ORDER_FILLING_IOC = 1
        mock_mt5.ORDER_FILLING_RETURN = 2
        mock_mt5.TIMEFRAME_M1 = 1

        # Vantage EET winter time: 09:04 server wall clock = 07:04 UTC = 12:34 IST
        srv_epoch = int(pd.Timestamp("2026-12-16 09:04:00", tz="UTC").timestamp())
        rates = np.array(
            [(srv_epoch, 1.0500, 1.0510, 1.0490, 1.0505, 50)],
            dtype=[
                ("time", "i8"), ("open", "f8"), ("high", "f8"),
                ("low", "f8"), ("close", "f8"), ("tick_volume", "i8"),
            ],
        )
        mock_mt5.copy_rates_from_pos.return_value = rates
        mock_mt5.symbol_info.return_value = MagicMock(trade_mode=4, visible=True, filling_mode=1)

        broker = MT5Broker(cfg=CFG)
        broker._mt5 = mock_mt5
        broker._connected = True

        bars = broker.get_m1_bars("EURUSD", 1)
        assert bars.index[0] == pd.Timestamp("2026-12-16 07:04:00", tz="UTC")
        assert broker._resolve_filling_mode("EURUSD") == 0  # FOK when bit 1 is set

        mock_mt5.symbol_info.return_value = MagicMock(trade_mode=4, visible=True, filling_mode=2)
        assert broker._resolve_filling_mode("EURUSD") == 1  # IOC when bit 2 is set

    def test_mt5_get_m1_bars_retries_when_bars_lag_live_tick(self, monkeypatch):
        import numpy as np

        monkeypatch.setattr("sweepbot.live.mt5.time.sleep", lambda _s: None)
        mock_mt5 = MagicMock()
        mock_mt5.SYMBOL_TRADE_MODE_FULL = 4
        mock_mt5.TIMEFRAME_M1 = 1

        tick_epoch = int(pd.Timestamp("2026-12-16 06:34:30", tz="UTC").timestamp())
        stale_epoch = int(pd.Timestamp("2026-12-15 15:25:00", tz="UTC").timestamp())
        fresh_epoch = int(pd.Timestamp("2026-12-16 06:34:00", tz="UTC").timestamp())

        dtype = [
            ("time", "i8"), ("open", "f8"), ("high", "f8"),
            ("low", "f8"), ("close", "f8"), ("tick_volume", "i8"),
        ]
        stale_rates = np.array([(stale_epoch, 1.25, 1.26, 1.24, 1.25, 10)], dtype=dtype)
        fresh_rates = np.array([(fresh_epoch, 1.25, 1.26, 1.24, 1.25, 10)], dtype=dtype)

        mock_mt5.symbol_info.return_value = MagicMock(trade_mode=4, visible=True)
        mock_mt5.symbol_info_tick.return_value = MagicMock(time=tick_epoch)
        mock_mt5.copy_rates_from_pos.side_effect = [stale_rates, fresh_rates]
        mock_mt5.copy_rates_range.return_value = []

        broker = MT5Broker(cfg=CFG)
        broker._mt5 = mock_mt5
        broker._connected = True

        bars = broker.get_m1_bars("GBPUSD", 250)
        assert mock_mt5.copy_rates_from_pos.call_count == 2
        assert bars.index[0] == pd.Timestamp("2026-12-16 04:34:00", tz="UTC")

    def test_mt5_magic_number_filters_and_protects_manual_trades(self):
        mock_mt5 = MagicMock()
        manual_pos = MagicMock(
            ticket=101, symbol="EURUSD+", type=0, volume=1.0,
            price_open=1.08, sl=1.07, tp=1.10, magic=0, time=1749550000,
        )
        bot_pos = MagicMock(
            ticket=202, symbol="EURUSD+", type=0, volume=0.2,
            price_open=1.08, sl=1.07, tp=1.10, magic=MT5Broker.MAGIC, time=1749550000,
        )
        mock_mt5.positions_get.side_effect = lambda **kw: (
            [manual_pos] if kw.get("ticket") == 101 else [manual_pos, bot_pos]
        )

        broker = MT5Broker(cfg=CFG)
        broker._mt5 = mock_mt5
        broker._connected = True

        positions = broker.get_open_positions()
        assert [p["ticket"] for p in positions] == ["202"]
        assert broker.close_position("101") is False
        mock_mt5.order_send.assert_not_called()

    def test_mt5_get_m1_bars_drops_forming_current_minute_bar(self, monkeypatch):
        import numpy as np
        from dataclasses import replace

        cfg_utc = replace(CFG, mt5_server_tz="UTC")
        fixed_now = pd.Timestamp("2026-12-16 10:05:30", tz="UTC")
        orig_now = pd.Timestamp.now
        monkeypatch.setattr(
            "sweepbot.live.mt5.pd.Timestamp.now",
            classmethod(lambda cls, tz=None: fixed_now if tz else orig_now()),
        )

        closed_epoch = int(pd.Timestamp("2026-12-16 10:04:00", tz="UTC").timestamp())
        forming_epoch = int(pd.Timestamp("2026-12-16 10:05:00", tz="UTC").timestamp())
        dtype = [
            ("time", "i8"), ("open", "f8"), ("high", "f8"),
            ("low", "f8"), ("close", "f8"), ("tick_volume", "i8"),
        ]
        rates = np.array(
            [
                (closed_epoch, 1.05, 1.051, 1.049, 1.0505, 20),
                (forming_epoch, 1.0505, 1.052, 1.050, 1.051, 5),
            ],
            dtype=dtype,
        )

        mock_mt5 = MagicMock()
        mock_mt5.SYMBOL_TRADE_MODE_FULL = 4
        mock_mt5.symbol_info.return_value = MagicMock(trade_mode=4, visible=True)
        mock_mt5.copy_rates_from_pos.return_value = rates

        broker = MT5Broker(cfg=cfg_utc)
        broker._mt5 = mock_mt5
        broker._connected = True

        closed_bars = broker.get_m1_bars("EURUSD", 2, closed_only=True)
        assert list(closed_bars.index) == [pd.Timestamp("2026-12-16 10:04:00", tz="UTC")]
        all_bars = broker.get_m1_bars("EURUSD", 2, closed_only=False)
        assert len(all_bars) == 2

    def test_mt5_place_order_requote_partial_stops_level_and_deal_commission(self, monkeypatch):
        from dataclasses import replace

        monkeypatch.setattr("sweepbot.live.mt5.time.sleep", lambda _s: None)
        cfg = replace(CFG, mt5_deviation=12)
        mock_mt5 = MagicMock()
        mock_mt5.TRADE_RETCODE_DONE = 10009
        mock_mt5.TRADE_RETCODE_DONE_PARTIAL = 10010
        mock_mt5.TRADE_RETCODE_REQUOTE = 10004
        mock_mt5.ORDER_TYPE_BUY = 0
        mock_mt5.ORDER_TYPE_SELL = 1
        mock_mt5.TRADE_ACTION_DEAL = 1
        mock_mt5.ORDER_TIME_GTC = 0
        mock_mt5.ORDER_FILLING_IOC = 1
        mock_mt5.SYMBOL_TRADE_MODE_FULL = 4

        mock_mt5.symbol_info.return_value = MagicMock(
            trade_mode=4, visible=True, digits=5, filling_mode=2, trade_stops_level=10, point=0.00001
        )
        mock_mt5.symbol_info_tick.return_value = MagicMock(bid=1.0900, ask=1.0902)
        mock_mt5.positions_get.return_value = []

        # Stops violation check: SL within 10 points (0.00010) of entry is rejected
        broker = MT5Broker(cfg=cfg)
        broker._mt5 = mock_mt5
        broker._connected = True
        bad_order = _make_dummy_order(
            direction=Direction.LONG, entry_price=1.0902, stop_price=1.09015, target_price=1.0940, risk_pips=0.5
        )
        assert broker.place_order(bad_order) is None
        mock_mt5.order_send.assert_not_called()

        # Requote retries once and succeeds on DONE_PARTIAL with fill=1.0902, vol=0.05
        req_res = MagicMock(retcode=10004, comment="Requote")
        partial_res = MagicMock(retcode=10010, order=88801, price=1.0902, volume=0.05)
        mock_mt5.order_send.side_effect = [req_res, partial_res]

        ok_order = _make_dummy_order(
            direction=Direction.LONG, entry_price=1.0900, stop_price=1.0880, target_price=1.0940, risk_pips=20.0, lot_size=0.10
        )
        ticket = broker.place_order(ok_order)
        assert ticket == "88801"
        assert mock_mt5.order_send.call_count == 2
        assert mock_mt5.order_send.call_args[0][0]["deviation"] == 12
        tracked = broker._active_orders["88801"]
        assert tracked.entry_price == pytest.approx(1.0902)
        assert tracked.lot_size == pytest.approx(0.05)
        assert tracked.risk_pips == pytest.approx(22.0)

        # check_sl_tp uses real profit + swap + commission across deals
        entry_deal = MagicMock(profit=0.0, swap=0.0, commission=-0.15, price=1.0902)
        exit_deal = MagicMock(profit=22.0, swap=-0.05, commission=-0.15, price=1.0946)
        mock_mt5.history_deals_get.return_value = [entry_deal, exit_deal]
        mock_notifier = MagicMock()
        closed = broker.check_sl_tp(notifier=mock_notifier)
        assert closed == ["88801"]
        call_kw = mock_notifier.notify_close.call_args.kwargs
        assert call_kw["pnl_usd"] == pytest.approx(21.65)

    def test_runner_refuses_scalp_session_on_clock_mismatch(self, monkeypatch):
        from dataclasses import replace
        from sweepbot.live import runner

        cfg = replace(CFG, strategy_mode="scalping")
        monkeypatch.setattr(runner, "_now_ist", lambda: pd.Timestamp("2026-12-16 12:31:00", tz=TZ_IST))

        fake_broker = MagicMock()
        fake_broker.get_account_balance.return_value = 10_000.0
        fake_broker.get_m1_bars.return_value = pd.DataFrame()
        fake_broker.verify_server_clock.return_value = (False, "tick offset +0.0h != +2.0h")
        fake_notifier = MagicMock(is_enabled=True)

        _, reason, trades, _ = runner._run_scalp_session(
            broker=fake_broker, symbols=["EURUSD"], cfg=cfg, dry_run=False,
            poll_interval_sec=0.01, wait_for_arm=False, max_bars=None,
            skip_bar_wait=True, notifier=fake_notifier,
        )
        assert reason == "clock-mismatch"
        assert trades == 0
        fake_notifier.notify_error.assert_called_once()

    def test_loader_index_dedup_verify_tz_warn_and_current_year_refresh(self, monkeypatch, tmp_path):
        import datetime as dt
        import numpy as np
        from dataclasses import replace
        from sweepbot.data import loader

        cur_year = dt.datetime.now(loader.TZ_UTC).year

        # Identical OHLCV at two timestamps must BOTH survive; duplicate timestamp keeps last
        t1 = int(pd.Timestamp(f"{cur_year}-02-01 09:00:00", tz="UTC").timestamp())
        t2 = int(pd.Timestamp(f"{cur_year}-02-01 09:01:00", tz="UTC").timestamp())
        rates_m1 = np.array(
            [
                (t1, 1.05, 1.05, 1.05, 1.05, 10),
                (t1, 1.05, 1.05, 1.05, 1.05, 99),
                (t2, 1.05, 1.05, 1.05, 1.05, 10),
            ],
            dtype=[
                ("time", "i8"), ("open", "f8"), ("high", "f8"),
                ("low", "f8"), ("close", "f8"), ("tick_volume", "i8"),
            ],
        )

        mock_mt5 = MagicMock()
        mock_mt5.copy_rates_range.side_effect = [rates_m1] + [None] * 11
        monkeypatch.setattr(loader, "_get_mt5", lambda: mock_mt5)
        monkeypatch.setattr(loader, "_ensure_mt5_connected", lambda cfg: None)
        monkeypatch.setattr(loader, "verify_timezone", lambda df, verbose=False: True)

        cfg = replace(CFG, data_dir=str(tmp_path), mt5_server_tz="UTC")

        # Write stale parquet covering only Jan of current year
        stale_idx = pd.DatetimeIndex([pd.Timestamp(f"{cur_year}-01-02 00:00:00", tz="UTC")], name="timestamp")
        stale_df = pd.DataFrame({"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "tick_volume": [1]}, index=stale_idx)
        cache_path = tmp_path / f"EURUSD_M1_{cur_year}.parquet"
        stale_df.to_parquet(cache_path)

        # Request Feb 01 of current year -> cache max < utc_end_req triggers _download_year refresh
        loaded = loader.load_m1(f"{cur_year}-02-01", f"{cur_year}-02-01", force_download=False, cfg=cfg)
        assert len(loaded) == 2
        assert loaded.iloc[0]["tick_volume"] == 99

    def test_mt5_slippage_guard_skips_entry_over_0_1r_and_async_telegram_flushes(self, monkeypatch):
        import json
        from sweepbot.live.notify import TelegramNotifier

        mock_mt5 = MagicMock()
        mock_mt5.SYMBOL_TRADE_MODE_FULL = 4
        mock_mt5.ORDER_TYPE_BUY = 0
        mock_mt5.ORDER_FILLING_IOC = 1
        mock_mt5.symbol_info.return_value = MagicMock(
            trade_mode=4, visible=True, digits=5, filling_mode=2, trade_stops_level=0
        )
        # Live ask drifted +2.5 pips from planned entry (1.09025 vs 1.0900) on 20p risk = 0.125R > 0.10R
        mock_mt5.symbol_info_tick.return_value = MagicMock(bid=1.09005, ask=1.09025)
        mock_mt5.positions_get.return_value = []

        broker = MT5Broker(cfg=CFG)
        broker._mt5 = mock_mt5
        broker._connected = True

        drifted_order = _make_dummy_order(
            direction=Direction.LONG, entry_price=1.09000, stop_price=1.08800,
            target_price=1.09400, risk_pips=20.0,
        )
        assert broker.place_order(drifted_order) is None
        mock_mt5.order_send.assert_not_called()

        # Verify async Telegram background worker + flush delivers queued + termination alerts
        payloads = []

        class Resp:
            def read(self):
                return b'{"ok": true}'
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        monkeypatch.setattr(
            "urllib.request.urlopen",
            lambda req, timeout=5: (payloads.append(json.loads(req.data.decode("utf-8"))["text"]), Resp())[1],
        )

        notifier = TelegramNotifier(bot_token="tok", chat_id="123")
        notifier.notify_connection("ONLINE", "Background test")
        notifier.notify_termination("Done", "live", "scalping")
        assert len(payloads) == 2
        assert "ONLINE" in payloads[0]
        assert "TERMINATED" in payloads[1]

    def test_spread_guard_and_live_spread_symmetry(self):
        from dataclasses import replace
        from sweepbot.live.runner import _get_live_order_quote

        cfg = replace(CFG, strategy_mode="scalping", max_spread_pips=1.2)
        broker = MagicMock()
        # Wide 2.0-pip spread on EURUSD (> 1.2p max) -> blocked
        broker.get_current_bid.return_value = 1.09000
        broker.get_ask.return_value = 1.09020
        assert _get_live_order_quote(broker, "EURUSD", cfg) is None

        # Normal 0.6-pip spread -> allowed, adjusted spread_pips == 0.6
        broker.get_ask.return_value = 1.09006
        quote = _get_live_order_quote(broker, "EURUSD", cfg)
        assert quote is not None
        bid, adj_cfg = quote
        assert bid == pytest.approx(1.09000)
        assert adj_cfg.spread_pips == pytest.approx(0.6)

    def test_mt5_today_trade_summary_restores_caps_and_day_start_balance(self, monkeypatch, tmp_path):
        from dataclasses import replace
        from sweepbot.live import runner

        cfg_utc = replace(
            CFG,
            strategy_mode="scalping",
            mt5_server_tz="UTC",
            max_consecutive_losses=2,
            safety_state_path=str(tmp_path / "safety_state.json"),
        )
        day_start = pd.Timestamp("2026-12-16 02:30:00", tz=TZ_IST).tz_convert("UTC")
        t_in1 = int(pd.Timestamp("2026-12-16 07:10:00", tz="UTC").timestamp())
        t_out1 = int(pd.Timestamp("2026-12-16 07:40:00", tz="UTC").timestamp())
        t_in2 = int(pd.Timestamp("2026-12-16 08:10:00", tz="UTC").timestamp())
        t_out2 = int(pd.Timestamp("2026-12-16 08:40:00", tz="UTC").timestamp())

        # Two losing SweepBot deals today totaling -$180, plus an unrelated manual trade (magic=0)
        deals = [
            MagicMock(position_id=1, magic=MT5Broker.MAGIC, time=t_in1, symbol="GBPUSD+", profit=0.0, swap=0.0, commission=-3.0),
            MagicMock(position_id=1, magic=0, time=t_out1, symbol="GBPUSD+", profit=-97.0, swap=0.0, commission=0.0),
            MagicMock(position_id=2, magic=MT5Broker.MAGIC, time=t_in2, symbol="USDJPY+", profit=0.0, swap=0.0, commission=-3.0),
            MagicMock(position_id=2, magic=0, time=t_out2, symbol="USDJPY+", profit=-77.0, swap=0.0, commission=0.0),
            MagicMock(position_id=9, magic=0, time=t_in1, symbol="EURUSD+", profit=500.0, swap=0.0, commission=0.0),
        ]

        mock_mt5 = MagicMock()
        mock_mt5.history_deals_get.return_value = deals
        mock_mt5.account_info.return_value = MagicMock(balance=9820.0)

        broker = MT5Broker(cfg=cfg_utc)
        broker._mt5 = mock_mt5
        broker._connected = True

        summary = broker.get_today_trade_summary(day_start, symbols=["EURUSD", "GBPUSD", "USDJPY"])
        assert summary["trades_by_symbol"] == {"EURUSD": 0, "GBPUSD": 1, "USDJPY": 1}
        assert summary["total_trades"] == 2
        assert summary["realized_pnl"] == pytest.approx(-180.0)
        assert summary["day_start_balance"] == pytest.approx(10_000.0)
        assert summary["consecutive_losses"] == 2

        # Verify _run_scalp_session restores day_start_balance=$10,000 -> triggers restored kill-switch ($9,820 <= $9,850)
        monkeypatch.setattr(runner, "_now_ist", lambda: pd.Timestamp("2026-12-16 14:30:00", tz=TZ_IST))
        monkeypatch.setattr(broker, "get_account_balance", lambda: 9820.0)
        monkeypatch.setattr(broker, "get_m1_bars", lambda *a, **kw: pd.DataFrame())
        monkeypatch.setattr(broker, "verify_server_clock", lambda: (True, "ok"))

        _, reason_kill, trades_cnt, _ = runner._run_scalp_session(
            broker=broker,
            symbols=["EURUSD", "GBPUSD", "USDJPY"],
            cfg=replace(cfg_utc, telegram_bot_token="", telegram_chat_id=""),
            dry_run=False,
            poll_interval_sec=0.01,
            wait_for_arm=False,
            max_bars=None,
            skip_bar_wait=True,
            notifier=MagicMock(is_enabled=False),
        )
        assert reason_kill == "kill-switch"
        assert trades_cnt == 2

        # With wider daily kill limit, consecutive_losses=2 still halts cleanly
        _, reason_consec, _, _ = runner._run_scalp_session(
            broker=broker,
            symbols=["EURUSD", "GBPUSD", "USDJPY"],
            cfg=replace(cfg_utc, daily_loss_kill_pct=5.0, telegram_bot_token="", telegram_chat_id=""),
            dry_run=False,
            poll_interval_sec=0.01,
            wait_for_arm=False,
            max_bars=None,
            skip_bar_wait=True,
            notifier=MagicMock(is_enabled=False),
        )
        assert reason_consec == "consecutive-loss-halt"


class TestStage1AndStage2Safety:
    def test_adopts_orphaned_open_positions_and_enforces_max_hold_and_time_exit(self, monkeypatch, tmp_path):
        from dataclasses import replace
        from sweepbot.live import runner

        cfg = replace(
            CFG,
            strategy_mode="scalping",
            scalp_max_holding_minutes=180,
            safety_state_path=str(tmp_path / "safety.json"),
        )
        now_ist = pd.Timestamp("2026-12-16 16:30:00", tz=TZ_IST)
        opened_old = pd.Timestamp("2026-12-16 13:20:00", tz=TZ_IST)  # 190m old >= 180m limit

        closed_tickets = []
        open_list = [
            {
                "ticket": "9901",
                "symbol": "USDJPY",
                "direction": "LONG",
                "lots": 0.5,
                "open_price": 150.0,
                "sl": 149.85,
                "tp": 150.375,
                "open_time": opened_old,
            }
        ]

        broker = MagicMock()
        broker.get_account_balance.return_value = 10_000.0
        broker.verify_server_clock.return_value = (True, "ok")
        broker.get_m1_bars.return_value = pd.DataFrame()
        broker.get_open_positions.side_effect = lambda symbol=None: list(open_list)
        broker.check_sl_tp.return_value = []

        def fake_close(ticket):
            closed_tickets.append(ticket)
            open_list[:] = [p for p in open_list if p["ticket"] != ticket]
            return True

        broker.close_position.side_effect = fake_close
        monkeypatch.setattr(runner, "_now_ist", lambda: now_ist)

        runner._run_scalp_session(
            broker=broker,
            symbols=["EURUSD", "USDJPY"],
            cfg=cfg,
            dry_run=False,
            poll_interval_sec=0.01,
            wait_for_arm=False,
            max_bars=1,
            skip_bar_wait=True,
            notifier=MagicMock(is_enabled=False),
        )
        assert closed_tickets == ["9901"]

        # Starting after time_exit must still adopt and close open positions before returning
        open_list.append({
            "ticket": "9902",
            "symbol": "EURUSD",
            "direction": "LONG",
            "lots": 0.5,
            "open_price": 1.10,
            "sl": 1.0985,
            "tp": 1.10375,
            "open_time": pd.Timestamp("2026-12-16 17:00:00", tz=TZ_IST),
        })
        monkeypatch.setattr(runner, "_now_ist", lambda: pd.Timestamp("2026-12-16 23:00:00", tz=TZ_IST))
        _, reason, _, _ = runner._run_scalp_session(
            broker=broker,
            symbols=["EURUSD", "USDJPY"],
            cfg=cfg,
            dry_run=False,
            poll_interval_sec=0.01,
            wait_for_arm=False,
            max_bars=None,
            skip_bar_wait=True,
            notifier=MagicMock(is_enabled=False),
        )
        assert reason == "time-exit"
        assert "9902" in closed_tickets

    def test_persisted_prop_drawdown_halts_next_day_and_live_streak_updates(self, monkeypatch, tmp_path):
        from dataclasses import replace
        from sweepbot.live import runner

        state_file = str(tmp_path / "safety_state.json")
        cfg = replace(
            CFG,
            strategy_mode="scalping",
            mt5_login=777,
            prop_max_drawdown_pct=8.0,
            max_consecutive_losses=1,
            daily_loss_kill_pct=5.0,
            safety_state_path=state_file,
        )

        # Day 1 starts at $10,000, records live closed losing trade -> consec_losses=1 -> halts mid-session
        monkeypatch.setattr(runner, "_now_ist", lambda: pd.Timestamp("2026-12-16 14:00:00", tz=TZ_IST))
        broker = MagicMock()
        broker.verify_server_clock.return_value = (True, "ok")
        broker.get_m1_bars.return_value = pd.DataFrame()
        broker.get_open_positions.return_value = []
        broker.get_today_trade_summary.return_value = {
            "trades_by_symbol": {"EURUSD": 0, "USDJPY": 0},
            "total_trades": 0,
            "realized_pnl": 0.0,
            "day_start_balance": 10_000.0,
            "consecutive_losses": 0,
        }
        broker.get_account_balance.return_value = 10_000.0
        broker.check_sl_tp.return_value = ["501"]
        broker.get_last_closed_pnl.return_value = -100.0

        _, reason_streak, _, _ = runner._run_scalp_session(
            broker=broker,
            symbols=["EURUSD", "USDJPY"],
            cfg=cfg,
            dry_run=False,
            poll_interval_sec=0.01,
            wait_for_arm=False,
            max_bars=None,
            skip_bar_wait=True,
            notifier=MagicMock(is_enabled=False),
        )
        assert reason_streak == "consecutive-loss-halt"

        # Same-day restart (max_bars=None) remains halted cleanly so streak limits aren't bypassed mid-day
        broker.check_sl_tp.return_value = []
        _, reason_same_day, _, _ = runner._run_scalp_session(
            broker=broker,
            symbols=["EURUSD", "USDJPY"],
            cfg=cfg,
            dry_run=False,
            poll_interval_sec=0.01,
            wait_for_arm=False,
            max_bars=None,
            skip_bar_wait=True,
            notifier=MagicMock(is_enabled=False),
        )
        assert reason_same_day == "consecutive-loss-halt"

        # Next trading day at healthy $10,000 must reset consec_losses -> no permanent lockout
        monkeypatch.setattr(runner, "_now_ist", lambda: pd.Timestamp("2026-12-17 18:35:00", tz=TZ_IST))
        broker.get_today_trade_summary.return_value = {
            "trades_by_symbol": {"EURUSD": 0, "USDJPY": 0},
            "total_trades": 0,
            "realized_pnl": 0.0,
            "day_start_balance": 10_000.0,
            "consecutive_losses": 0,
        }
        _, reason_next_day_ok, _, _ = runner._run_scalp_session(
            broker=broker,
            symbols=["EURUSD", "USDJPY"],
            cfg=cfg,
            dry_run=False,
            poll_interval_sec=0.01,
            wait_for_arm=False,
            max_bars=None,
            skip_bar_wait=True,
            notifier=MagicMock(is_enabled=False),
        )
        assert reason_next_day_ok == "entry-window-ended"

        # Day 3 starts at $9,000 (-10% below persisted $10,000 peak) -> prop DD floor still halts!
        cfg_day3 = replace(cfg, max_consecutive_losses=0)
        monkeypatch.setattr(runner, "_now_ist", lambda: pd.Timestamp("2026-12-18 14:00:00", tz=TZ_IST))
        broker.get_account_balance.return_value = 9_000.0
        broker.get_today_trade_summary.return_value = {
            "trades_by_symbol": {"EURUSD": 0, "USDJPY": 0},
            "total_trades": 0,
            "realized_pnl": 0.0,
            "day_start_balance": 9_000.0,
            "consecutive_losses": 0,
        }
        _, reason_dd, _, _ = runner._run_scalp_session(
            broker=broker,
            symbols=["EURUSD", "USDJPY"],
            cfg=cfg_day3,
            dry_run=False,
            poll_interval_sec=0.01,
            wait_for_arm=False,
            max_bars=None,
            skip_bar_wait=True,
            notifier=MagicMock(is_enabled=False),
        )
        assert reason_dd == "prop-drawdown-halt"

    def test_scalping_wakes_one_minute_early_for_0700_utc_bar_and_news_blackout(self, monkeypatch, tmp_path):
        import json
        from dataclasses import replace
        from sweepbot.data.news import active_news_blackout, load_news_events, refresh_news_calendar_cache
        from sweepbot.live import runner

        cache_file = str(tmp_path / "news_cache.json")
        cfg = replace(CFG, strategy_mode="scalping", enable_news_filter=False, news_calendar_cache_path=cache_file)
        slept_targets = []
        monkeypatch.setattr(runner, "_now_ist", lambda: pd.Timestamp("2026-12-16 10:00:00", tz=TZ_IST))
        monkeypatch.setattr(runner, "_sleep_until", lambda target, **kw: slept_targets.append(target))
        fake_broker = MagicMock()
        fake_broker.ensure_connected.return_value = True

        with pytest.raises(KeyboardInterrupt):
            runner._run_continuous_loop(
                broker=fake_broker,
                symbol_list=["EURUSD", "USDJPY"],
                cfg=cfg,
                dry_run=False,
                poll_interval_sec=0.01,
                wait_for_arm=True,
                skip_bar_wait=True,
                strategy_mode="scalping",
                session_fn=lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt("done")),
                notifier=MagicMock(is_enabled=False),
            )
        assert slept_targets[0] == pd.Timestamp("2026-12-16 12:29:00", tz=TZ_IST)

        # Mock ForexFactory JSON feed -> filters High impact only, matches currency-specific windows
        ff_payload = json.dumps([
            {"date": "2026-12-16T08:30:00-05:00", "country": "USD", "impact": "High", "title": "USD CPI m/m"},
            {"date": "2026-12-16T07:00:00-05:00", "country": "EUR", "impact": "High", "title": "ECB Press Conf"},
            {"date": "2026-12-16T07:00:00-05:00", "country": "GBP", "impact": "Medium", "title": "Minor UK Data"},
        ]).encode("utf-8")

        class Resp:
            def read(self):
                return ff_payload
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=5, context=None: Resp())
        cached = refresh_news_calendar_cache(cache_file, max_age_hours=0.0)
        assert len(cached) == 2

        events = load_news_events(cache_path=cache_file, years=[2026], include_nfp=True)
        # EUR event at 12:00 UTC hits EURUSD, does NOT hit USDJPY
        eur_evt_ts = pd.Timestamp("2026-12-16 12:03:00", tz="UTC")
        assert active_news_blackout(eur_evt_ts, "EURUSD", events, 5) is not None
        assert active_news_blackout(eur_evt_ts, "USDJPY", events, 5) is None
        # First Friday 08:30 NY (2026-12-04 13:30 UTC) deterministic NFP fallback hits USD pairs
        nfp_ts = pd.Timestamp("2026-12-04 13:32:00", tz="UTC")
        assert active_news_blackout(nfp_ts, "USDJPY", events, 5) is not None
        assert active_news_blackout(pd.Timestamp("2026-12-16 13:36:00", tz="UTC"), "EURUSD", events, 5) is None

    def test_scalp_session_defers_max_hold_exit_inside_news_blackout(self, monkeypatch, tmp_path):
        from dataclasses import replace
        from sweepbot.live import runner

        news_csv = tmp_path / "news.csv"
        news_csv.write_text(
            "timestamp,currency,title\n2026-12-16 11:00:00+00:00,USD,FOMC Early Alert\n",
            encoding="utf-8",
        )
        cfg = replace(
            CFG,
            strategy_mode="scalping",
            scalp_max_holding_minutes=180,
            enable_news_filter=True,
            news_blackout_csv=str(news_csv),
            news_blackout_minutes=5,
            news_calendar_cache_path=str(tmp_path / "empty_cache.json"),
            safety_state_path=str(tmp_path / "safety.json"),
        )
        opened = pd.Timestamp("2026-12-16 07:50:00", tz="UTC").tz_convert(TZ_IST)
        # 11:02 UTC is 192 min after entry (>= 180m) AND within +/-5m of 11:00 UTC news -> must defer!
        during_news = pd.Timestamp("2026-12-16 11:02:00", tz="UTC").tz_convert(TZ_IST)
        after_news = pd.Timestamp("2026-12-16 11:06:00", tz="UTC").tz_convert(TZ_IST)

        closed_tickets = []
        open_list = [{
            "ticket": "8801", "symbol": "USDJPY", "direction": "LONG",
            "lots": 0.5, "open_price": 150.0, "sl": 149.85, "tp": 150.375, "open_time": opened,
        }]
        broker = MagicMock()
        broker.get_account_balance.return_value = 10_000.0
        broker.verify_server_clock.return_value = (True, "ok")
        broker.get_m1_bars.return_value = pd.DataFrame()
        broker.get_open_positions.side_effect = lambda symbol=None: list(open_list)
        broker.check_sl_tp.return_value = []
        broker.close_position.side_effect = lambda t: (closed_tickets.append(t), open_list.clear(), True)[2]

        monkeypatch.setattr(runner, "_now_ist", lambda: during_news)
        runner._run_scalp_session(
            broker=broker, symbols=["USDJPY"], cfg=cfg, dry_run=False,
            poll_interval_sec=0.01, wait_for_arm=False, max_bars=1, skip_bar_wait=True,
            notifier=MagicMock(is_enabled=False),
        )
        assert closed_tickets == []

        # Once outside +/-5m window (11:06 UTC), 180m max-hold closes normally
        monkeypatch.setattr(runner, "_now_ist", lambda: after_news)
        runner._run_scalp_session(
            broker=broker, symbols=["USDJPY"], cfg=cfg, dry_run=False,
            poll_interval_sec=0.01, wait_for_arm=False, max_bars=1, skip_bar_wait=True,
            notifier=MagicMock(is_enabled=False),
        )
        assert closed_tickets == ["8801"]

    def test_paper_broker_uses_live_mt5_spread_and_persists_positions(self, tmp_path):
        state_file = str(tmp_path / "paper_state.json")
        mock_mt5 = MagicMock()
        mock_mt5.symbols_get.return_value = []
        mock_mt5.symbol_info.return_value = None
        # Live spread = 1.4 pips (1.10014 - 1.10000)
        mock_mt5.symbol_info_tick.return_value = MagicMock(bid=1.10000, ask=1.10014)

        pb = PaperBroker(mt5_module=mock_mt5, cfg=CFG, initial_balance=10_000.0, state_path=state_file)
        assert pb.get_ask("EURUSD") == pytest.approx(1.10014)
        assert pb._live_spread_pips("EURUSD") == pytest.approx(1.4)

        order = _make_dummy_order(
            direction=Direction.LONG, symbol="EURUSD",
            entry_price=1.10014, stop_price=1.09850, target_price=1.10424,
            risk_pips=16.4, lot_size=0.60,
        )
        ticket = pb.place_order(order)
        assert ticket is not None

        # Restart PaperBroker pointing to same state_path -> restores balance and open position
        pb_restarted = PaperBroker(mt5_module=mock_mt5, cfg=CFG, initial_balance=10_000.0, state_path=state_file)
        restarted_open = pb_restarted.get_open_positions()
        assert len(restarted_open) == 1
        assert restarted_open[0]["ticket"] == ticket
        assert pb_restarted._balance == pytest.approx(pb._balance)

    def test_log_effective_config_redacts_secrets(self, caplog):
        import logging
        from dataclasses import replace
        from sweepbot.live.runner import _log_effective_config

        cfg = replace(
            CFG,
            strategy_mode="scalping",
            mt5_password="super_secret_pw",
            telegram_bot_token="secret_tg_tok",
        )
        with caplog.at_level(logging.INFO, logger="sweepbot.live.runner"):
            _log_effective_config(cfg, ["EURUSD", "USDJPY"], dry_run=False)

        joined = "\n".join(rec.message for rec in caplog.records)
        assert "[EFFECTIVE CONFIG]" in joined
        assert "scalp_target_r=3.5" in joined
        assert "scalp_max_hold_min=300" in joined
        assert "max_spread_pips=2.5" in joined
        assert "super_secret_pw" not in joined
        assert "secret_tg_tok" not in joined
