
"""
sweepbot/config.py
------------------
Single source of truth for all strategy parameters.
All times expressed in IST (Asia/Kolkata). The engine
handles the DST-aware shift to NY time internally via timeutil.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Optional
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

# ── Canonical timezones ─────────────────────────────────────────────────────
TZ_IST = ZoneInfo("Asia/Kolkata")
TZ_NY = ZoneInfo("America/New_York")
TZ_UTC = ZoneInfo("UTC")

def load_local_config() -> dict:
    """Load config.json from project root if present."""
    import json
    from pathlib import Path
    cfg_file = Path("config.json")
    if cfg_file.exists():
        try:
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Failed to parse config.json: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("config.json must contain a JSON object")
        return data
    return {}

# ── 1 pip in price terms ────────────────────────────────────────────────────
PIP = 0.0001  # Default (EURUSD, GBPUSD)


_FX_CURRENCIES = frozenset({"EUR", "USD", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD"})


def pip_size(symbol: str) -> float:
    """Return pip size for supported FX pairs; raise on uncalibrated symbols."""
    import re

    sym = symbol.upper().strip()
    if len(sym) >= 6:
        base, quote, suffix = sym[:3], sym[3:6], sym[6:]
        if (
            base in _FX_CURRENCIES
            and quote in _FX_CURRENCIES
            and base != quote
            and re.fullmatch(r"(?:[.+_-].*|[MCR]|PRO|ECN|RAW)?", suffix)
        ):
            return 0.01 if quote == "JPY" else 0.0001
    raise ValueError(
        f"Unsupported symbol {symbol!r} for pip_size(): configure explicit pip contract sizing first."
    )


# ── Calibrated parameters per asset ──────────────────────────────────────────
SYMBOL_PROFILES: dict[str, dict] = {
    "EURUSD": {
        "sweep_min_pips": 2.0,
        "min_stop_pips": 5.0,
        "max_stop_pips": 20.0,
        "excluded_levels": ("LonL",),
    },
    "GBPUSD": {
        "sweep_min_pips": 2.5,
        "min_stop_pips": 8.0,
        "max_stop_pips": 20.0,
        "excluded_levels": ("LonL", "LonH"),
    },
    "USDJPY": {
        "sweep_min_pips": 2.0,
        "min_stop_pips": 5.0,
        "max_stop_pips": 20.0,
        "excluded_levels": ("LonL", "LonH"),
    },
    "AUDUSD": {
        "sweep_min_pips": 1.5,
        "min_stop_pips": 6.0,
        "max_stop_pips": 15.0,
        "excluded_levels": (),
    },
    "USDCAD": {
        "sweep_min_pips": 2.0,
        "min_stop_pips": 7.0,
        "max_stop_pips": 20.0,
        "excluded_levels": (),
    },
}


@dataclass(frozen=True)
class Config:
    # ── Symbol ───────────────────────────────────────────────────────────────
    symbol: str = "EURUSD"
    strategy_mode: str = "sweep"

    @property
    def pip(self) -> float:
        return pip_size(self.symbol)


    # ── Session windows (IST hours, minutes) ─────────────────────────────────
    # Entry window: bars whose *start* time is in [17:30, 19:15] IST
    entry_window_start_h: int = 17
    entry_window_start_m: int = 30
    entry_window_last_bar_h: int = 19   # Last bar that may enter is 19:15
    entry_window_last_bar_m: int = 15

    # Hard time exit (IST)
    time_exit_h: int = 21
    time_exit_m: int = 30

    # Asia session for level computation (M1 bars from 04:30 to 12:29 IST)
    asia_start_h: int = 4
    asia_start_m: int = 30
    asia_end_h: int = 12
    asia_end_m: int = 29

    # London session for level computation (M1 bars from 12:30 to 17:29 IST)
    london_start_h: int = 12
    london_start_m: int = 30
    london_end_h: int = 17
    london_end_m: int = 29

    # Trading day rollover at 02:30 IST
    day_roll_h: int = 2
    day_roll_m: int = 30

    # Minimum bars required (skip day if fewer)
    min_asia_bars: int = 200
    min_london_bars: int = 150

    # ── Signal timeframe ─────────────────────────────────────────────────────
    signal_tf_minutes: int = 15  # M15 bars built from M1

    # ── Strategy parameters (in pips) ────────────────────────────────────────
    sweep_min_pips: Optional[float] = None
    stop_buffer_pips: float = 1.0
    min_stop_pips: Optional[float] = None
    max_stop_pips: Optional[float] = None
    target_r: float = 2.5
    max_trades_per_day: int = 2
    max_holding_minutes: Optional[int] = None

    # ── M5 London sweep-and-reject scalping profile ────────────────────────────
    scalp_tf_minutes: int = 5
    scalp_lookback_bars: int = 36
    scalp_sweep_min_pips: float = 2.5
    scalp_stop_buffer_pips: float = 1.0
    scalp_min_stop_pips: float = 11.0
    scalp_max_stop_pips: float = 25.0
    scalp_target_r: Optional[float] = None
    scalp_max_holding_minutes: Optional[int] = None
    scalp_max_trades_per_day: int = 1
    scalp_max_portfolio_trades_per_day: int = 1
    scalp_session_start_h: int = 12
    scalp_session_start_m: int = 30
    scalp_end_at_ny_open: bool = True
    scalp_min_rejection_ratio: float = 0.5

    # ── Strategy fine-tuning (SDD Section 8 refinement) ──────────────────────
    # Require rejection candle to close in trade direction (bullish for LONG, bearish for SHORT)
    require_rejection_color: bool = True
    # Favorable candle range ratio (0.0 to disable, 0.5 = close in favorable half)
    min_rejection_ratio: float = 0.0
    # Allowed patterns: ("one_candle", "two_candle") or ("two_candle",)
    allowed_patterns: tuple[str, ...] = ("two_candle",)
    # Excluded levels to avoid low-expectancy continuation traps (e.g. LonL, LonH)
    excluded_levels: Optional[tuple[str, ...]] = None
    # Restrict entries strictly before US cash equity open (19:00 IST summer / 20:00 IST winter)
    early_entries_only: bool = True

    # ── Dynamic Breakeven ────────────────────────────────────────────────────
    enable_breakeven: bool = True
    breakeven_trigger_r: float = 1.2
    breakeven_buffer_pips: float = 0.2

    # ── Opening Bar (Bar 0) Seeding ──────────────────────────────────────────
    enable_bar_zero_seed: bool = True

    def __post_init__(self) -> None:
        if self.strategy_mode not in {"sweep", "scalping"}:
            raise ValueError("strategy_mode must be 'sweep' or 'scalping'")
        if self.strategy_mode == "scalping":
            object.__setattr__(self, "enable_breakeven", False)
        profile = SYMBOL_PROFILES.get(self.symbol.upper(), SYMBOL_PROFILES["EURUSD"])
        if self.sweep_min_pips is None:
            object.__setattr__(self, "sweep_min_pips", profile["sweep_min_pips"])
        if self.min_stop_pips is None:
            object.__setattr__(self, "min_stop_pips", profile["min_stop_pips"])
        if self.max_stop_pips is None:
            object.__setattr__(self, "max_stop_pips", profile["max_stop_pips"])
        if self.excluded_levels is None:
            object.__setattr__(self, "excluded_levels", profile["excluded_levels"])

        if self.max_entry_slippage_r is None:
            object.__setattr__(self, "max_entry_slippage_r", 0.10)

        import os
        local_cfg = load_local_config()

        def _pick(field_val, env_key: Optional[str], json_key: str, cast, default):
            if field_val is not None:
                return field_val
            raw = (os.environ.get(env_key) if env_key else None)
            if raw in (None, ""):
                raw = local_cfg.get(json_key)
            if raw not in (None, ""):
                try:
                    return cast(raw)
                except (TypeError, ValueError) as exc:
                    src = f"{env_key} / {json_key}" if env_key else json_key
                    raise ValueError(f"Invalid configuration value for {src}: {raw!r}") from exc
            return default

        def _as_bool(v) -> bool:
            if isinstance(v, bool):
                return v
            norm = str(v).strip().lower()
            if norm in ("1", "true", "yes", "on"):
                return True
            if norm in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"Expected boolean value, got {v!r}")

        object.__setattr__(self, "scalp_target_r", _pick(self.scalp_target_r, None, "scalp_target_r", float, 3.5))
        object.__setattr__(self, "scalp_max_holding_minutes", _pick(self.scalp_max_holding_minutes, None, "scalp_max_holding_minutes", int, 300))
        object.__setattr__(self, "risk_per_trade_pct", _pick(self.risk_per_trade_pct, "SWEEPBOT_RISK_PCT", "risk_per_trade_pct", float, 1.0))
        object.__setattr__(self, "spread_pips", _pick(self.spread_pips, "SWEEPBOT_SPREAD_PIPS", "spread_pips", float, 0.5))
        object.__setattr__(self, "commission_usd_per_lot", _pick(self.commission_usd_per_lot, "SWEEPBOT_COMMISSION_USD", "commission_usd_per_lot", float, 6.0))
        object.__setattr__(self, "daily_loss_kill_pct", _pick(self.daily_loss_kill_pct, "SWEEPBOT_DAILY_KILL_PCT", "daily_loss_kill_pct", float, 1.5))
        object.__setattr__(self, "max_open_positions", _pick(self.max_open_positions, "SWEEPBOT_MAX_POSITIONS", "max_open_positions", int, 3))
        object.__setattr__(self, "max_spread_pips", _pick(self.max_spread_pips, "SWEEPBOT_MAX_SPREAD_PIPS", "max_spread_pips", float, 2.5))
        object.__setattr__(self, "prop_max_drawdown_pct", _pick(self.prop_max_drawdown_pct, "PROP_MAX_DRAWDOWN_PCT", "prop_max_drawdown_pct", float, None))
        object.__setattr__(self, "max_consecutive_losses", _pick(self.max_consecutive_losses, "MAX_CONSECUTIVE_LOSSES", "max_consecutive_losses", int, 0))
        object.__setattr__(self, "prop_initial_balance", _pick(self.prop_initial_balance, "PROP_INITIAL_BALANCE", "prop_initial_balance", float, None))
        object.__setattr__(self, "safety_state_path", _pick(self.safety_state_path, "SWEEPBOT_SAFETY_STATE_PATH", "safety_state_path", str, "logs/safety_state.json"))
        object.__setattr__(self, "enable_news_filter", _pick(self.enable_news_filter, "SWEEPBOT_NEWS_FILTER", "enable_news_filter", _as_bool, True))
        object.__setattr__(self, "news_blackout_csv", _pick(self.news_blackout_csv, "SWEEPBOT_NEWS_CSV", "news_blackout_csv", str, None))
        object.__setattr__(self, "news_blackout_minutes", _pick(self.news_blackout_minutes, "SWEEPBOT_NEWS_MINUTES", "news_blackout_minutes", int, 5))
        object.__setattr__(self, "news_calendar_cache_path", _pick(self.news_calendar_cache_path, "SWEEPBOT_NEWS_CACHE", "news_calendar_cache_path", str, "logs/news_calendar_cache.json"))

        if self.telegram_bot_token is None:
            token = os.environ.get("TELEGRAM_BOT_TOKEN") or local_cfg.get("telegram_bot_token")
            if token:
                object.__setattr__(self, "telegram_bot_token", str(token))

        if self.telegram_chat_id is None:
            chat_id = os.environ.get("TELEGRAM_CHAT_ID") or local_cfg.get("telegram_chat_id")
            if chat_id:
                object.__setattr__(self, "telegram_chat_id", str(chat_id))

        if self.mt5_login is None:
            object.__setattr__(self, "mt5_login", _pick(None, "MT5_LOGIN", "mt5_login", int, None))

        if self.mt5_password is None:
            pwd = os.environ.get("MT5_PASSWORD") or local_cfg.get("mt5_password")
            if pwd:
                object.__setattr__(self, "mt5_password", str(pwd))

        if self.mt5_server is None:
            srv = os.environ.get("MT5_SERVER") or local_cfg.get("mt5_server")
            if srv:
                object.__setattr__(self, "mt5_server", str(srv))

        if self.mt5_path is None:
            mt5_p = os.environ.get("MT5_PATH") or local_cfg.get("mt5_path")
            if mt5_p:
                object.__setattr__(self, "mt5_path", str(mt5_p))

        if self.mt5_server_tz is None:
            srv_tz = os.environ.get("MT5_SERVER_TZ") or local_cfg.get("mt5_server_tz") or "US_EET"
            object.__setattr__(self, "mt5_server_tz", str(srv_tz))

        if self.mt5_deviation is None:
            object.__setattr__(self, "mt5_deviation", _pick(None, "MT5_DEVIATION", "mt5_deviation", int, 5))

        if self.strategy_mode == "scalping" and 0 < int(self.max_consecutive_losses or 0) < 8:
            log.warning(
                "[CONFIG WARNING] max_consecutive_losses=%d is tight for %.1fR scalping "
                "(simulated losing streaks reach 10); consider 0 (off) or >= 8.",
                self.max_consecutive_losses, self.scalp_target_r,
            )

    @classmethod
    def for_symbol(cls, symbol: str, **overrides) -> "Config":
        """Instantiate Config with calibrated defaults for the given symbol."""
        profile = SYMBOL_PROFILES.get(symbol.upper(), SYMBOL_PROFILES["EURUSD"]).copy()
        profile["symbol"] = symbol.upper()
        profile.update(overrides)
        return cls(**profile)

    def with_symbol_profile(self, symbol: str) -> "Config":
        """
        Return a copy of *self* with SYMBOL_PROFILES applied for *symbol*,
        preserving all cost, risk, prop-limit, and MT5 execution overrides.
        """
        from dataclasses import replace
        sym = symbol.upper()
        profile = SYMBOL_PROFILES.get(sym, SYMBOL_PROFILES["EURUSD"])
        return replace(
            self,
            symbol=sym,
            sweep_min_pips=profile["sweep_min_pips"],
            min_stop_pips=profile["min_stop_pips"],
            max_stop_pips=profile["max_stop_pips"],
            excluded_levels=profile["excluded_levels"],
        )

    # ── Risk ─────────────────────────────────────────────────────────────────
    risk_per_trade_pct: Optional[float] = None

    # ── Cost model ───────────────────────────────────────────────────────────
    spread_pips: Optional[float] = None          # Half-spread applied to entry/exit
    commission_usd_per_lot: Optional[float] = None  # Per standard lot (round-trip)

    # ── Daily safety limits ───────────────────────────────────────────────────
    daily_loss_kill_pct: Optional[float] = None  # Hard kill at -1.5% daily loss
    max_open_positions: Optional[int] = None       # Max concurrent open positions in portfolio
    max_spread_pips: Optional[float] = None      # Reject live entries when spread exceeds this
    prop_max_drawdown_pct: Optional[float] = None  # Optional peak-to-trough equity halt
    max_consecutive_losses: Optional[int] = None   # Optional consecutive-loss daily halt (0 = off)
    prop_initial_balance: Optional[float] = None   # Optional fixed prop floor start equity
    safety_state_path: Optional[str] = None        # Persisted equity peak / streak state file
    enable_news_filter: Optional[bool] = None      # Block entries & defer exits inside +/- news window
    news_blackout_csv: Optional[str] = None        # Optional CSV of UTC high-impact news timestamps
    news_blackout_minutes: Optional[int] = None    # +/- minutes around high-impact news to block entries
    news_calendar_cache_path: Optional[str] = None  # Cached ForexFactory high-impact calendar JSON

    # ── Data cache directory (relative to project root) ──────────────────────
    data_dir: str = "data/cache"

    # ── Lot size constraints ──────────────────────────────────────────────────
    min_lot: float = 0.01
    lot_step: float = 0.01

    # ── MT5 connection ───────────────────────────────────────────────────────
    mt5_login: int | None = None       # Filled from env / config.json / CLI
    mt5_password: str | None = None
    mt5_server: str | None = None
    mt5_path: Optional[str] = None     # Optional terminal64.exe path on Windows VM
    mt5_server_tz: Optional[str] = None  # Broker server TZ (US_EET / NY+7 matches Vantage 17:00 NY rollover)
    mt5_deviation: Optional[int] = None  # Max slippage in broker points (default 5 = 0.5 pips)
    max_entry_slippage_r: float = 0.10   # Skip entry if live fill quote drifts > 0.10R from planned entry

    # ── Telegram notifications ───────────────────────────────────────────────
    telegram_bot_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None


# Module-level default instance (import and use directly)
CFG = Config()
