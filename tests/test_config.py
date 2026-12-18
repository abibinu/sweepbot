"""
tests/test_config.py
--------------------
Unit tests for Config symbol calibration profiles and post_init behavior.
"""
from sweepbot.config import Config, SYMBOL_PROFILES


class TestConfigSymbolProfiles:
    def test_optimized_exit_defaults(self):
        cfg = Config()
        assert cfg.target_r == 2.5
        assert cfg.allowed_patterns == ("two_candle",)
        assert cfg.breakeven_trigger_r == 1.2
        assert cfg.spread_pips == 0.5
        assert cfg.commission_usd_per_lot == 6.0

    def test_eurusd_defaults(self):
        cfg = Config()
        assert cfg.symbol == "EURUSD"
        assert cfg.sweep_min_pips == 2.0
        assert cfg.min_stop_pips == 5.0
        assert cfg.max_stop_pips == 20.0
        assert cfg.excluded_levels == ("LonL",)

    def test_gbpusd_calibrated_defaults(self):
        cfg = Config(symbol="GBPUSD")
        assert cfg.symbol == "GBPUSD"
        assert cfg.sweep_min_pips == 2.5
        assert cfg.min_stop_pips == 8.0
        assert cfg.max_stop_pips == 20.0
        assert cfg.excluded_levels == ("LonL", "LonH")

    def test_explicit_overrides_respected(self):
        cfg = Config(symbol="GBPUSD", min_stop_pips=10.0, excluded_levels=("LonL",))
        assert cfg.symbol == "GBPUSD"
        assert cfg.sweep_min_pips == 2.5
        assert cfg.min_stop_pips == 10.0
        assert cfg.excluded_levels == ("LonL",)

    def test_usdjpy_calibrated_defaults(self):
        cfg = Config(symbol="USDJPY")
        assert cfg.symbol == "USDJPY"
        assert cfg.sweep_min_pips == 2.0
        assert cfg.min_stop_pips == 5.0
        assert cfg.max_stop_pips == 20.0
        assert cfg.excluded_levels == ("LonL", "LonH")
        assert cfg.pip == 0.01

    def test_audusd_calibrated_defaults(self):
        cfg = Config(symbol="AUDUSD")
        assert cfg.symbol == "AUDUSD"
        assert cfg.sweep_min_pips == 1.5
        assert cfg.min_stop_pips == 6.0
        assert cfg.max_stop_pips == 15.0
        assert cfg.excluded_levels == ()
        assert cfg.pip == 0.0001

    def test_usdcad_calibrated_defaults(self):
        cfg = Config(symbol="USDCAD")
        assert cfg.symbol == "USDCAD"
        assert cfg.sweep_min_pips == 2.0
        assert cfg.min_stop_pips == 7.0
        assert cfg.max_stop_pips == 20.0
        assert cfg.excluded_levels == ()
        assert cfg.pip == 0.0001

    def test_for_symbol_helper(self):
        cfg = Config.for_symbol("GBPUSD", min_stop_pips=9.0)
        assert cfg.symbol == "GBPUSD"
        assert cfg.sweep_min_pips == 2.5
        assert cfg.min_stop_pips == 9.0
        assert cfg.excluded_levels == ("LonL", "LonH")


class TestConfigCredentialLoading:
    def test_loads_mt5_and_telegram_from_local_config_and_env(self, monkeypatch):
        monkeypatch.delenv("MT5_LOGIN", raising=False)
        monkeypatch.delenv("MT5_PASSWORD", raising=False)
        monkeypatch.delenv("MT5_SERVER", raising=False)
        monkeypatch.delenv("MT5_PATH", raising=False)
        monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
        monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

        monkeypatch.setattr(
            "sweepbot.config.load_local_config",
            lambda: {
                "mt5_login": "1234567",
                "mt5_password": "secret_json_pw",
                "mt5_server": "VantageInternational-Demo",
                "mt5_path": r"C:\MT5\terminal64.exe",
                "telegram_bot_token": "tok_json",
                "telegram_chat_id": 998877,
            },
        )
        cfg = Config()
        assert cfg.mt5_login == 1234567
        assert cfg.mt5_password == "secret_json_pw"
        assert cfg.mt5_server == "VantageInternational-Demo"
        assert cfg.mt5_path == r"C:\MT5\terminal64.exe"
        assert cfg.telegram_bot_token == "tok_json"
        assert cfg.telegram_chat_id == "998877"
        assert cfg.mt5_deviation == 5
        assert cfg.mt5_server_tz == "US_EET"
        assert cfg.max_entry_slippage_r == 0.10
        assert Config(strategy_mode="scalping").enable_breakeven is False

        # Environment variables take precedence over config.json, and explicit args override both
        monkeypatch.setenv("MT5_LOGIN", "7654321")
        monkeypatch.setenv("MT5_SERVER", "Env-Server")
        monkeypatch.setenv("MT5_DEVIATION", "8")
        cfg_env = Config(mt5_password="explicit_pw")
        assert cfg_env.mt5_login == 7654321
        assert cfg_env.mt5_server == "Env-Server"
        assert cfg_env.mt5_password == "explicit_pw"
        assert cfg_env.mt5_deviation == 8

    def test_with_symbol_profile_preserves_cost_and_prop_overrides(self):
        cfg = Config(
            strategy_mode="scalping",
            spread_pips=0.9,
            commission_usd_per_lot=6.5,
            max_spread_pips=1.2,
            prop_max_drawdown_pct=8.0,
            max_consecutive_losses=3,
            mt5_deviation=4,
            risk_per_trade_pct=0.5,
        )
        gbp_cfg = cfg.with_symbol_profile("GBPUSD")
        assert gbp_cfg.symbol == "GBPUSD"
        assert gbp_cfg.min_stop_pips == 8.0
        assert gbp_cfg.excluded_levels == ("LonL", "LonH")
        assert gbp_cfg.spread_pips == 0.9
        assert gbp_cfg.commission_usd_per_lot == 6.5
        assert gbp_cfg.max_spread_pips == 1.2
        assert gbp_cfg.prop_max_drawdown_pct == 8.0
        assert gbp_cfg.max_consecutive_losses == 3
        assert gbp_cfg.mt5_deviation == 4
        assert gbp_cfg.risk_per_trade_pct == 0.5
        assert gbp_cfg.enable_breakeven is False

    def test_loads_risk_cost_and_prop_settings_from_local_config(self, monkeypatch, tmp_path):
        monkeypatch.delenv("SWEEPBOT_RISK_PCT", raising=False)
        monkeypatch.delenv("PROP_MAX_DRAWDOWN_PCT", raising=False)
        monkeypatch.delenv("MAX_CONSECUTIVE_LOSSES", raising=False)
        monkeypatch.delenv("SWEEPBOT_MAX_SPREAD_PIPS", raising=False)
        monkeypatch.delenv("SWEEPBOT_COMMISSION_USD", raising=False)
        monkeypatch.delenv("SWEEPBOT_DAILY_KILL_PCT", raising=False)

        state_file = str(tmp_path / "safety_state.json")
        monkeypatch.setattr(
            "sweepbot.config.load_local_config",
            lambda: {
                "risk_per_trade_pct": 0.5,
                "prop_max_drawdown_pct": 8.0,
                "max_consecutive_losses": 4,
                "max_spread_pips": 2.2,
                "commission_usd_per_lot": 6.0,
                "daily_loss_kill_pct": 2.0,
                "prop_initial_balance": 100000.0,
                "safety_state_path": state_file,
            },
        )
        cfg = Config(strategy_mode="scalping")
        assert cfg.risk_per_trade_pct == 0.5
        assert cfg.prop_max_drawdown_pct == 8.0
        assert cfg.max_consecutive_losses == 4
        assert cfg.max_spread_pips == 2.2
        assert cfg.commission_usd_per_lot == 6.0
        assert cfg.daily_loss_kill_pct == 2.0
        assert cfg.prop_initial_balance == 100000.0
        assert cfg.safety_state_path == state_file

        monkeypatch.setenv("PROP_MAX_DRAWDOWN_PCT", "6.5")
        assert Config().prop_max_drawdown_pct == 6.5

    def test_malformed_config_raises_instead_of_silent_fallback(self, monkeypatch):
        import pytest

        monkeypatch.setattr("sweepbot.config.load_local_config", lambda: {"risk_per_trade_pct": "bad_num"})
        with pytest.raises(ValueError, match="risk_per_trade_pct"):
            Config()

        monkeypatch.setattr("sweepbot.config.load_local_config", lambda: {"enable_news_filter": "maybe"})
        with pytest.raises(ValueError, match="enable_news_filter"):
            Config()
