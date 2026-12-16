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
            dry_run=True,
            wait_for_arm=False,
            max_bars=1,
            skip_bar_wait=True,
            poll_interval_sec=0.01,
        )

        assert mock_broker.get_account_balance.called

    def test_portfolio_runner_kill_switch(self, monkeypatch):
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
