"""
tests/test_cli.py
-----------------
Unit tests for cli.py commands using Click's CliRunner.
Verifies:
  - backtest command options and execution with CSV input
  - verify-tz command with valid/invalid data
  - CLI help and options
"""
import tempfile
from pathlib import Path
import pytest
from click.testing import CliRunner
import pandas as pd
from zoneinfo import ZoneInfo

from sweepbot.cli import main
from tests.test_backtest import _generate_synthetic_day

TZ_UTC = ZoneInfo("UTC")


class TestCli:
    def test_cli_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "SweepBot" in result.output
        assert "backtest" in result.output
        assert "live" in result.output
        assert "verify-tz" in result.output

    def test_scalping_live_orders_allowed(self, monkeypatch):
        captured = {}

        class DummyBroker:
            def __init__(self, cfg):
                captured["cfg"] = cfg
            def connect(self):
                return True
            def disconnect(self):
                pass

        monkeypatch.setattr("sweepbot.data.news.refresh_news_calendar_cache", lambda *a, **kw: [])
        monkeypatch.setattr("sweepbot.live.mt5.MT5Broker", DummyBroker)
        monkeypatch.setattr(
            "sweepbot.live.runner.run_live",
            lambda broker, symbols, cfg, dry_run, wait_for_arm: captured.update({
                "symbols": symbols,
                "dry_run": dry_run,
                "strategy_mode": cfg.strategy_mode,
            }),
        )

        result = CliRunner().invoke(main, [
            "live",
            "--strategy", "scalping",
            "--mode", "live",
            "--symbol", "EURUSD,GBPUSD,USDJPY",
            "--skip-wait",
        ])

        assert result.exit_code == 0
        assert captured["strategy_mode"] == "scalping"
        assert captured["dry_run"] is False
        assert captured["symbols"] == ["EURUSD", "GBPUSD", "USDJPY"]

    def test_backtest_with_csv(self):
        # Generate synthetic day data and save as CSV
        rows = _generate_synthetic_day("2025-06-10")
        df = pd.DataFrame(rows).set_index("timestamp").sort_index()

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "test_m1.csv"
            out_csv = Path(tmpdir) / "out_trades.csv"

            # Save in format expected by load_m1_from_csv
            df_to_save = df.reset_index()
            df_to_save.rename(columns={"timestamp": "Timestamp"}, inplace=True)
            df_to_save.to_csv(csv_path, index=False)

            runner = CliRunner()
            result = runner.invoke(main, [
                "backtest",
                "--csv", str(csv_path),
                "--start", "2025-06-10",
                "--end", "2025-06-10",
                "--out-csv", str(out_csv),
            ])

            assert result.exit_code == 0
            assert "Running backtest" in result.output
            assert out_csv.exists()

    def test_verify_tz_command(self):
        # Create CSV with valid tz data
        start = pd.Timestamp("2025-01-02 10:00:00", tz=TZ_UTC)
        df = pd.DataFrame([{
            "Timestamp": start,
            "Open": 1.1000, "High": 1.1010, "Low": 1.0990, "Close": 1.1000,
            "Volume": 100
        }])

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "nfp.csv"
            df.to_csv(csv_path, index=False)

            runner = CliRunner()
            result = runner.invoke(main, ["verify-tz", "--csv", str(csv_path)])
            assert result.exit_code == 0
            assert "PASSED" in result.output

    def test_portfolio_backtest_with_multiple_symbols(self, monkeypatch):
        rows = _generate_synthetic_day("2025-06-10")
        df = pd.DataFrame(rows).set_index("timestamp").sort_index()

        import sweepbot.data.loader
        monkeypatch.setattr(sweepbot.data.loader, "load_m1", lambda start, end, cfg: df)

        runner = CliRunner()
        result = runner.invoke(main, [
            "backtest",
            "--start", "2025-06-10",
            "--end", "2025-06-10",
            "--symbol", "EURUSD,GBPUSD",
            "--no-log",
        ])

        assert result.exit_code == 0
        assert "Running multi-pair portfolio backtest" in result.output
        assert "EURUSD" in result.output
        assert "GBPUSD" in result.output

    def test_live_once_flag_and_mt5_path_notifies_termination(self, monkeypatch):
        captured = {}
        term_calls = []

        class DummyBroker:
            def __init__(self, cfg):
                captured["cfg"] = cfg
            def connect(self):
                return True
            def disconnect(self):
                captured["disconnected"] = True

        monkeypatch.setattr("sweepbot.data.news.refresh_news_calendar_cache", lambda *a, **kw: [])
        monkeypatch.setattr("sweepbot.live.mt5.MT5Broker", DummyBroker)
        monkeypatch.setattr(
            "sweepbot.live.runner.run_live",
            lambda broker, symbols, cfg, dry_run, wait_for_arm, continuous=True: captured.update({
                "continuous": continuous,
                "mt5_path": cfg.mt5_path,
            }),
        )
        monkeypatch.setattr(
            "sweepbot.live.notify.TelegramNotifier.notify_termination",
            lambda self, reason, mode, strategy, details="": term_calls.append((reason, mode, strategy, details)),
        )

        result = CliRunner().invoke(main, [
            "live",
            "--strategy", "scalping",
            "--mode", "live",
            "--symbol", "EURUSD",
            "--once",
            "--mt5-path", r"C:\MT5\terminal64.exe",
            "--tg-token", "tok",
            "--tg-chat-id", "chat",
        ])

        assert result.exit_code == 0
        assert captured["continuous"] is False
        assert captured["mt5_path"] == r"C:\MT5\terminal64.exe"
        assert captured["disconnected"] is True
        assert term_calls == [("Session finished normally (--once)", "live", "scalping", "")]

    def test_live_connect_failure_and_interrupt_notify_termination(self, monkeypatch):
        term_calls = []
        monkeypatch.setattr(
            "sweepbot.live.notify.TelegramNotifier.notify_termination",
            lambda self, reason, mode, strategy, details="": term_calls.append((reason, mode, strategy)),
        )

        class FailConnectBroker:
            def __init__(self, cfg):
                pass
            def connect(self):
                return False

        monkeypatch.setattr("sweepbot.data.news.refresh_news_calendar_cache", lambda *a, **kw: [])
        monkeypatch.setattr("sweepbot.live.mt5.MT5Broker", FailConnectBroker)
        res_fail = CliRunner().invoke(main, [
            "live", "--mode", "live", "--strategy", "scalping",
            "--tg-token", "tok", "--tg-chat-id", "chat",
        ])
        assert res_fail.exit_code == 1
        assert ("MT5 initialization failed", "live", "scalping") in term_calls

        class OkBroker:
            def __init__(self, cfg):
                pass
            def connect(self):
                return True
            def disconnect(self):
                pass

        monkeypatch.setattr("sweepbot.live.mt5.MT5Broker", OkBroker)
        monkeypatch.setattr(
            "sweepbot.live.runner.run_live",
            lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt("Ctrl+C")),
        )
        res_int = CliRunner().invoke(main, [
            "live", "--mode", "live", "--strategy", "sweep",
            "--tg-token", "tok", "--tg-chat-id", "chat",
        ])
        assert res_int.exit_code == 0
        assert any("Interrupted" in r for r, _, _ in term_calls)

    def test_live_defaults_to_scalping_eu_uj_and_prop_flags(self, monkeypatch):
        captured = {}

        class OkBroker:
            def __init__(self, cfg):
                captured["cfg"] = cfg
            def connect(self):
                return True
            def disconnect(self):
                pass

        monkeypatch.setattr("sweepbot.live.mt5.MT5Broker", OkBroker)
        monkeypatch.setattr(
            "sweepbot.live.runner.run_live",
            lambda broker, symbols, cfg, dry_run, wait_for_arm, continuous=True: captured.update({
                "symbols": symbols,
                "strategy_mode": cfg.strategy_mode,
            }),
        )

        monkeypatch.setattr("sweepbot.data.news.refresh_news_calendar_cache", lambda *a, **kw: [])
        res = CliRunner().invoke(main, [
            "live", "--mode", "live", "--once", "--skip-wait",
            "--prop-max-dd", "8.0", "--max-consec-losses", "3",
            "--news-blackout-min", "7",
        ])
        assert res.exit_code == 0
        assert captured["strategy_mode"] == "scalping"
        assert captured["symbols"] == ["EURUSD", "USDJPY"]
        assert captured["cfg"].prop_max_drawdown_pct == 8.0
        assert captured["cfg"].max_consecutive_losses == 3
        assert captured["cfg"].enable_news_filter is True
        assert captured["cfg"].news_blackout_minutes == 7
