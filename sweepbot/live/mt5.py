"""
sweepbot/live/mt5.py
---------------------
Real MetaTrader5 broker adapter with State Recovery (SDD §9 CRITICAL).

State Recovery:
  Upon init or reconnect, queries MT5 for open EURUSD positions.
  If found, reconstructs SL/TP state and SKIPS new entries to prevent
  double-firing after a laptop restart or network drop.

Runner loop (called externally from cli.py):
  - At 17:25 IST: load levels, arm state machine.
  - Every 15 min: call on_m15_close, process signals.
  - At 21:30 IST: hard close all open positions.
  - Daily loss kill: if equity drops > 1.5%, stop all trading.
"""
from __future__ import annotations

from dataclasses import replace
import datetime as dt
import logging
import time
from typing import Optional

import pandas as pd

from sweepbot.config import CFG, PIP, TZ_IST, TZ_NY, TZ_UTC, pip_size
from sweepbot.data.timeutil import broker_epoch_series_to_utc, broker_epoch_to_utc
from sweepbot.live.broker_base import BrokerBase
from sweepbot.risk import OrderSpec, pip_value_usd_per_lot
from sweepbot.strategy import Direction

log = logging.getLogger(__name__)


def resolve_mt5_symbol(mt5_module, symbol: str) -> str:
    """Resolve base symbol (e.g. 'EURUSD') to broker tradable symbol (e.g. 'EURUSD+')."""
    if mt5_module is None:
        return symbol
    try:
        info = mt5_module.symbol_info(symbol)
        full_mode = getattr(mt5_module, "SYMBOL_TRADE_MODE_FULL", 4)
        if info and getattr(info, "trade_mode", None) == full_mode:
            if not getattr(info, "visible", True):
                mt5_module.symbol_select(symbol, True)
            return symbol

        all_syms = mt5_module.symbols_get()
        if isinstance(all_syms, (list, tuple)):
            base = symbol.strip().upper()
            candidates = [
                s.name for s in all_syms
                if getattr(s, "trade_mode", None) == full_mode
                and isinstance(getattr(s, "name", None), str)
                and (s.name == base or s.name.startswith(base) or base in s.name)
            ]
            if candidates:
                best = min(candidates, key=lambda name: len(name))
                mt5_module.symbol_select(best, True)
                return best
    except Exception:
        pass
    return symbol


class MT5Broker(BrokerBase):
    """
    Live MetaTrader5 broker adapter.

    Usage:
        broker = MT5Broker(cfg=CFG)
        broker.connect()
        # … use via live runner …
        broker.disconnect()
    """

    MAGIC = 20261026

    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self._mt5 = None
        self._connected = False
        # State recovery: positions reconstructed on init
        self._recovered_tickets: set[str] = set()
        self._active_orders: dict[str, OrderSpec] = {}
        self._breakeven_active: set[str] = set()
        self._last_closed_pnls: dict[str, float] = {}

    # ── Connection lifecycle ──────────────────────────────────────────────────

    def _mt5_init_kwargs(self) -> dict:
        kwargs = {}
        if getattr(self.cfg, "mt5_path", None):
            kwargs["path"] = self.cfg.mt5_path
        if self.cfg.mt5_login:
            kwargs["login"] = self.cfg.mt5_login
        if self.cfg.mt5_password:
            kwargs["password"] = self.cfg.mt5_password
        if self.cfg.mt5_server:
            kwargs["server"] = self.cfg.mt5_server
        return kwargs

    def connect(self) -> bool:
        """Initialize MT5 connection. Returns True if successful."""
        try:
            import MetaTrader5 as mt5
            self._mt5 = mt5
        except ImportError as e:
            raise ImportError("MetaTrader5 package not installed") from e

        kwargs = self._mt5_init_kwargs()
        if not self._mt5.initialize(**kwargs):
            log.error("MT5 initialize() failed: %s", self._mt5.last_error())
            return False

        self._connected = True
        terminal_info = self._mt5.terminal_info()
        server_tz = getattr(self.cfg, "mt5_server_tz", "US_EET") or "US_EET"
        log.info("MT5 connected (server_tz=%s): %s", server_tz, terminal_info)
        self.verify_server_clock()
        if terminal_info and not terminal_info.trade_allowed:
            log.warning(
                "\n====================================================================\n"
                "[ALGO TRADING DISABLED] Automated trading is turned OFF in MT5 terminal!\n"
                "Orders cannot be sent until you click 'Algo Trading' (Ctrl+E) in MT5.\n"
                "===================================================================="
            )

        # ── State Recovery (SDD §9 CRITICAL) ────────────────────────────────
        self._recover_state()
        return True

    def verify_server_clock(self) -> tuple[bool, str]:
        """
        Compare live MT5 tick clock against UTC to validate *mt5_server_tz*.
        Returns (True, info) when consistent or market is closed on weekend,
        and (False, mismatch_msg) when offset differs by >= 0.5h.
        """
        server_tz = getattr(self.cfg, "mt5_server_tz", "US_EET") or "US_EET"
        try:
            now_utc = dt.datetime.now(TZ_UTC)
            if now_utc.weekday() >= 5:
                return True, "weekend"
            actual_sym = self.resolve_symbol(self.cfg.symbol)
            self._mt5.symbol_select(actual_sym, True)
            tick = self._mt5.symbol_info_tick(actual_sym)
            tick_epoch = getattr(tick, "time", None)
            if not isinstance(tick_epoch, (int, float)) or tick_epoch <= 0:
                return True, "no-tick"

            tz_upper = server_tz.strip().upper()
            if tz_upper == "UTC":
                expected_offset_h = 0.0
            elif tz_upper in ("US_EET", "NY+7"):
                ny_off = round(now_utc.astimezone(TZ_NY).utcoffset().total_seconds() / 1800) / 2.0
                expected_offset_h = 7.0 + ny_off
            else:
                from zoneinfo import ZoneInfo
                expected_offset_h = round(
                    now_utc.astimezone(ZoneInfo(server_tz)).utcoffset().total_seconds() / 1800
                ) / 2.0

            diff_sec = float(tick_epoch) - now_utc.timestamp()
            if abs(diff_sec) <= 14 * 3600:
                detected_offset_h = round(diff_sec / 1800) / 2.0
                if abs(detected_offset_h - expected_offset_h) >= 0.5:
                    # Wait briefly after symbol_select in case Market Watch held a cold tick
                    time.sleep(0.8)
                    tick = self._mt5.symbol_info_tick(actual_sym)
                    tick_epoch = getattr(tick, "time", None)
                    if isinstance(tick_epoch, (int, float)) and tick_epoch > 0:
                        diff_sec = float(tick_epoch) - now_utc.timestamp()

            if abs(diff_sec) > 14 * 3600:
                return True, "stale-tick"
            detected_offset_h = round(diff_sec / 1800) / 2.0
            if abs(detected_offset_h - expected_offset_h) >= 0.5:
                msg = (
                    f"MT5 tick offset is UTC{detected_offset_h:+.1f}h, but "
                    f"mt5_server_tz={server_tz} is UTC{expected_offset_h:+.1f}h"
                )
                log.warning(
                    "[CLOCK MISMATCH] %s! Set mt5_server_tz in config.json or MT5_SERVER_TZ to match your broker server.",
                    msg,
                )
                return False, msg
            msg = f"UTC{detected_offset_h:+.1f}h (matches {server_tz})"
            log.info("MT5 broker server offset verified: %s", msg)
            return True, msg
        except Exception as exc:
            return True, f"check-skipped:{exc}"

    def ensure_connected(self, max_retries: int = 3, retry_delay_sec: float = 5.0) -> bool:
        """
        Verify MT5 terminal IPC + broker link is healthy; reconnect if dropped.
        Returns True if connected cleanly, False if all reconnect attempts failed.
        """
        if self._mt5 is None:
            return self.connect()

        if self._connected:
            try:
                t_info = self._mt5.terminal_info()
                a_info = self._mt5.account_info()
                if t_info is not None and getattr(t_info, "connected", True) and a_info is not None:
                    return True
            except Exception as exc:
                log.warning("MT5 health check failed: %s", exc)

        log.warning("MT5 connection lost or stale; attempting reconnect...")
        try:
            self._mt5.shutdown()
        except Exception:
            pass
        self._connected = False

        kwargs = self._mt5_init_kwargs()
        for attempt in range(1, max_retries + 1):
            try:
                if self._mt5.initialize(**kwargs):
                    self._connected = True
                    t_info = self._mt5.terminal_info()
                    log.info("MT5 reconnected on attempt %d/%d", attempt, max_retries)
                    if t_info and not getattr(t_info, "trade_allowed", True):
                        log.warning("[ALGO TRADING DISABLED] Algo Trading is OFF in MT5 terminal!")
                    self._recover_state()
                    return True
            except Exception as exc:
                log.warning("MT5 reconnect attempt %d/%d raised: %s", attempt, max_retries, exc)

            if attempt < max_retries and retry_delay_sec > 0:
                time.sleep(retry_delay_sec)

        log.error("MT5 reconnect failed after %d attempt(s)", max_retries)
        return False

    def disconnect(self) -> None:
        if self._mt5 and self._connected:
            self._mt5.shutdown()
            self._connected = False
            log.info("MT5 disconnected")

    def _require_connection(self) -> None:
        if not self._connected or self._mt5 is None:
            raise RuntimeError("MT5 not connected. Call connect() first.")

    # ── State Recovery ────────────────────────────────────────────────────────

    def _recover_state(self, symbol: Optional[str] = None) -> None:
        """
        SDD §9 State Recovery:
        Query existing open positions. If any are found,
        record their tickets so the runner skips new entry signals
        to prevent double-firing after restart.
        """
        positions = self.get_open_positions(symbol)
        untracked = [p for p in positions if str(p["ticket"]) not in self._active_orders]
        if untracked:
            log.warning(
                "[STATE RECOVERY] Found %d open position(s) — "
                "new entries will be BLOCKED until all positions are closed.",
                len(untracked),
            )
            for pos in untracked:
                ticket = str(pos["ticket"])
                self._recovered_tickets.add(ticket)
                log.warning(
                    "  Recovered: ticket=%s sym=%s dir=%s lots=%.2f SL=%.5f TP=%.5f",
                    ticket, pos.get("symbol", self.cfg.symbol), pos["direction"],
                    pos["lots"], pos["sl"], pos["tp"],
                )
        else:
            log.info("[STATE RECOVERY] No open positions found — clean start.")

    @property
    def has_recovered_positions(self) -> bool:
        """True if there are unresolved positions from state recovery."""
        open_tickets = {str(p["ticket"]) for p in self.get_open_positions()}
        return bool(self._recovered_tickets & open_tickets)

    def has_recovered_positions_for(self, symbol: Optional[str] = None) -> bool:
        """True if there are unresolved positions for a specific symbol."""
        open_tickets = {str(p["ticket"]) for p in self.get_open_positions(symbol)}
        return bool(self._recovered_tickets & open_tickets)

    # ── BrokerBase implementation ─────────────────────────────────────────────

    def resolve_symbol(self, symbol: str) -> str:
        """Resolve base symbol (e.g. 'EURUSD') to broker tradable symbol (e.g. 'EURUSD+')."""
        if not self._connected or self._mt5 is None:
            return symbol
        return resolve_mt5_symbol(self._mt5, symbol)

    def get_account_balance(self) -> float:
        self._require_connection()
        info = self._mt5.account_info()
        if info is None:
            raise RuntimeError(f"MT5 account_info() failed: {self._mt5.last_error()}")
        return float(info.equity)

    def get_current_bid(self, symbol: str) -> float:
        self._require_connection()
        actual_sym = self.resolve_symbol(symbol)
        tick = self._mt5.symbol_info_tick(actual_sym)
        if tick is None:
            raise RuntimeError(f"No tick data for {symbol}: {self._mt5.last_error()}")
        return float(tick.bid)

    def get_ask(self, symbol: str) -> float:
        self._require_connection()
        actual_sym = self.resolve_symbol(symbol)
        tick = self._mt5.symbol_info_tick(actual_sym)
        if tick is None:
            raise RuntimeError(f"No tick data for {symbol}: {self._mt5.last_error()}")
        return float(tick.ask)

    def place_order(self, order: OrderSpec) -> Optional[str]:
        self._require_connection()
        raw_symbol = getattr(order, "symbol", self.cfg.symbol)
        symbol = self.resolve_symbol(raw_symbol)

        # Block if state recovery has unresolved positions for this symbol
        if self.has_recovered_positions_for(symbol):
            log.warning(
                "[SAFETY] Blocking new order on %s — recovered position still open. "
                "Order: %s", symbol, order
            )
            return None

        mt5 = self._mt5
        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        partial_code = getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)
        requote_codes = {
            getattr(mt5, "TRADE_RETCODE_REQUOTE", 10004),
            getattr(mt5, "TRADE_RETCODE_PRICE_CHANGED", 10020),
            getattr(mt5, "TRADE_RETCODE_PRICE_OFF", 10021),
        }
        deviation = int(getattr(self.cfg, "mt5_deviation", 5) or 5)
        max_slip_r = float(getattr(self.cfg, "max_entry_slippage_r", 0.10) or 0.10)
        pip = pip_size(raw_symbol)
        filling = self._resolve_filling_mode(symbol)

        result = None
        request: dict = {}
        for attempt in range(2):
            if order.direction == Direction.LONG:
                order_type = mt5.ORDER_TYPE_BUY
                price = self.get_ask(symbol)
            else:
                order_type = mt5.ORDER_TYPE_SELL
                price = self.get_current_bid(symbol)

            rounded_price = self._round_price(symbol, price)
            rounded_sl = self._round_price(symbol, order.stop_price)
            rounded_tp = self._round_price(symbol, order.target_price)

            if order.risk_pips > 0 and pip > 0 and max_slip_r > 0:
                slip_pips = abs(rounded_price - order.entry_price) / pip
                if slip_pips > (max_slip_r * order.risk_pips + 1e-6):
                    log.warning(
                        "[SLIPPAGE GUARD] Skipping %s %s: live price %.5f drifted %.2fp (%.2fR > %.2fR limit) from planned %.5f",
                        symbol, order.direction.name, rounded_price, slip_pips,
                        slip_pips / order.risk_pips, max_slip_r, order.entry_price,
                    )
                    return None

            if not self._check_stops_level(symbol, order.direction, rounded_price, rounded_sl, rounded_tp):
                return None

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": order.lot_size,
                "type": order_type,
                "price": rounded_price,
                "sl": rounded_sl,
                "tp": rounded_tp,
                "deviation": deviation,
                "magic": self.MAGIC,
                "comment": f"sweepbot {order.signal.level_name}",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": filling,
            }

            result = mt5.order_send(request)
            retcode = getattr(result, "retcode", None) if result is not None else None
            if retcode in (done_code, partial_code):
                break
            if attempt == 0 and retcode in requote_codes:
                log.warning(
                    "MT5 requote/price-change (retcode=%s) for %s — refreshing quote and retrying once...",
                    retcode, symbol,
                )
                time.sleep(0.1)
                continue
            log.error(
                "MT5 order_send failed: retcode=%s %s | request=%s",
                retcode, getattr(result, "comment", mt5.last_error()), request,
            )
            return None

        if result is None:
            return None

        retcode = getattr(result, "retcode", None)
        ticket = str(result.order)
        res_price = getattr(result, "price", None)
        actual_fill = float(res_price) if isinstance(res_price, (int, float)) and res_price > 0 else order.entry_price
        res_vol = getattr(result, "volume", None)
        actual_vol = (
            float(res_vol)
            if retcode == partial_code and isinstance(res_vol, (int, float)) and res_vol > 0
            else order.lot_size
        )
        pip = pip_size(raw_symbol)
        actual_risk_pips = (
            abs(actual_fill - order.stop_price) / pip
            if actual_fill != order.entry_price and pip > 0
            else order.risk_pips
        )
        if actual_risk_pips <= 0:
            actual_risk_pips = order.risk_pips

        tracked_order = replace(
            order,
            entry_price=actual_fill,
            lot_size=actual_vol,
            risk_pips=actual_risk_pips,
        )
        self._active_orders[ticket] = tracked_order
        if retcode == partial_code:
            log.warning(
                "[MT5] Partial fill accepted: ticket=%s %s %s %.2f/%.2fL @ %.5f",
                ticket, symbol, order.direction.name, actual_vol, order.lot_size, actual_fill,
            )
        else:
            log.info(
                "[MT5] Order filled: ticket=%s %s %s %.2fL @ %.5f SL=%.5f TP=%.5f",
                ticket, symbol, order.direction.name, actual_vol,
                actual_fill, rounded_sl, rounded_tp,
            )
        return ticket

    def close_position(self, ticket: str) -> bool:
        self._require_connection()
        mt5 = self._mt5

        positions = mt5.positions_get(ticket=int(ticket))
        if not positions:
            log.warning("No position found for ticket %s", ticket)
            return False

        pos = positions[0]
        pos_magic = getattr(pos, "magic", None)
        if isinstance(pos_magic, int) and pos_magic != self.MAGIC:
            log.warning("Refusing to close non-SweepBot position ticket=%s (magic=%s)", ticket, pos_magic)
            return False

        pos_sym = getattr(pos, "symbol", None)
        symbol = pos_sym if isinstance(pos_sym, str) else self.cfg.symbol
        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        partial_code = getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)
        requote_codes = {
            getattr(mt5, "TRADE_RETCODE_REQUOTE", 10004),
            getattr(mt5, "TRADE_RETCODE_PRICE_CHANGED", 10020),
            getattr(mt5, "TRADE_RETCODE_PRICE_OFF", 10021),
        }
        deviation = int(getattr(self.cfg, "mt5_deviation", 5) or 5)
        filling = self._resolve_filling_mode(symbol)

        result = None
        for attempt in range(2):
            if pos.type == mt5.ORDER_TYPE_BUY:
                close_type = mt5.ORDER_TYPE_SELL
                price = self.get_current_bid(symbol)
            else:
                close_type = mt5.ORDER_TYPE_BUY
                price = self.get_ask(symbol)

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": pos.volume,
                "type": close_type,
                "position": pos.ticket,
                "price": self._round_price(symbol, price),
                "deviation": deviation,
                "magic": self.MAGIC,
                "comment": "sweepbot time-exit",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": filling,
            }

            result = mt5.order_send(request)
            retcode = getattr(result, "retcode", None) if result is not None else None
            if retcode in (done_code, partial_code):
                log.info("[MT5] Closed position ticket=%s (%s) @ %.5f", ticket, symbol, getattr(result, "price", price))
                self._recovered_tickets.discard(ticket)
                return True
            if attempt == 0 and retcode in requote_codes:
                log.warning("MT5 close_position requote (retcode=%s) for %s — retrying...", retcode, ticket)
                time.sleep(0.1)
                continue
            log.error(
                "MT5 close_position failed: ticket=%s retcode=%s %s",
                ticket, retcode, getattr(result, "comment", mt5.last_error()),
            )
            return False

        return False

    def _min_stops_distance(self, symbol: str) -> float:
        """Return broker's minimum stop distance in price units (0.0 if unavailable/none)."""
        try:
            info = self._mt5.symbol_info(symbol)
            stops_pts = getattr(info, "trade_stops_level", 0)
            point = getattr(info, "point", 0.0)
            if isinstance(stops_pts, (int, float)) and isinstance(point, (int, float)) and stops_pts > 0 and point > 0:
                return float(stops_pts) * float(point)
        except Exception:
            pass
        return 0.0

    def _check_stops_level(
        self,
        symbol: str,
        direction: Direction,
        price: float,
        sl: float,
        tp: float,
    ) -> bool:
        """Verify SL/TP respect symbol's trade_stops_level."""
        min_dist = self._min_stops_distance(symbol)
        if min_dist <= 0:
            return True
        if sl > 0:
            sl_dist = (price - sl) if direction == Direction.LONG else (sl - price)
            if sl_dist < min_dist:
                log.warning(
                    "[STOPS_LEVEL] %s SL=%.5f too close to %.5f (dist=%.5f < min=%.5f)",
                    symbol, sl, price, sl_dist, min_dist,
                )
                return False
        if tp > 0:
            tp_dist = (tp - price) if direction == Direction.LONG else (price - tp)
            if tp_dist < min_dist:
                log.warning(
                    "[STOPS_LEVEL] %s TP=%.5f too close to %.5f (dist=%.5f < min=%.5f)",
                    symbol, tp, price, tp_dist, min_dist,
                )
                return False
        return True

    def _resolve_filling_mode(self, symbol: str) -> int:
        """Select supported MT5 order filling mode (IOC / FOK / RETURN) for *symbol*."""
        mt5 = self._mt5
        ioc = getattr(mt5, "ORDER_FILLING_IOC", 1)
        fok = getattr(mt5, "ORDER_FILLING_FOK", 0)
        ret = getattr(mt5, "ORDER_FILLING_RETURN", 2)
        try:
            info = mt5.symbol_info(symbol)
            mode_mask = getattr(info, "filling_mode", None)
            if isinstance(mode_mask, int) and mode_mask > 0:
                if mode_mask & 2:
                    return ioc
                if mode_mask & 1:
                    return fok
                return ret
        except Exception:
            pass
        return ioc

    def _round_price(self, symbol: str, price: float) -> float:
        """Round price/SL/TP to the broker symbol's configured decimal digits."""
        digits = 3 if "JPY" in symbol.upper() else 5
        try:
            info = self._mt5.symbol_info(symbol)
            if info is not None and isinstance(getattr(info, "digits", None), int):
                digits = info.digits
        except Exception:
            pass
        return round(float(price), digits)

    def get_open_positions(self, symbol: Optional[str] = None) -> list[dict]:
        self._require_connection()
        mt5 = self._mt5
        if symbol is not None:
            actual_sym = self.resolve_symbol(symbol)
            positions = mt5.positions_get(symbol=actual_sym)
        else:
            positions = mt5.positions_get()
        if positions is None:
            return []
        server_tz = getattr(self.cfg, "mt5_server_tz", None) or "US_EET"
        result = []
        for p in positions:
            pos_magic = getattr(p, "magic", None)
            if isinstance(pos_magic, int) and pos_magic != self.MAGIC:
                continue
            pos_sym = getattr(p, "symbol", None)
            sym_str = pos_sym if isinstance(pos_sym, str) else (symbol or self.cfg.symbol)
            result.append({
                "ticket": str(p.ticket),
                "symbol": sym_str,
                "direction": "LONG" if p.type == mt5.ORDER_TYPE_BUY else "SHORT",
                "lots": p.volume,
                "open_price": p.price_open,
                "sl": p.sl,
                "tp": p.tp,
                "magic": pos_magic if isinstance(pos_magic, int) else self.MAGIC,
                "open_time": broker_epoch_to_utc(p.time, server_tz).tz_convert(TZ_IST),
            })
        return result

    def get_m1_bars(self, symbol: str, count: int, closed_only: bool = True) -> pd.DataFrame:
        self._require_connection()
        symbol = self.resolve_symbol(symbol)
        mt5 = self._mt5
        mt5.symbol_select(symbol, True)

        rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, count)
        retries = 10
        while retries > 0:
            tick_time = None
            try:
                tick = mt5.symbol_info_tick(symbol)
                raw_t = getattr(tick, "time", None)
                if isinstance(raw_t, (int, float)) and raw_t > 0:
                    tick_time = float(raw_t)
            except Exception:
                tick_time = None

            has_rates = rates is not None and len(rates) > 0
            is_stale = (
                has_rates
                and tick_time is not None
                and (tick_time - float(rates[-1]["time"])) > 180
            )
            if has_rates and not is_stale:
                break

            if is_stale and tick_time is not None:
                try:
                    # Trigger MT5 History Manager to fetch missing recent M1 bars
                    ranged = mt5.copy_rates_range(
                        symbol,
                        mt5.TIMEFRAME_M1,
                        int(tick_time) - count * 60,
                        int(tick_time) + 60,
                    )
                    if ranged is not None and len(ranged) > 0 and float(ranged[-1]["time"]) > float(rates[-1]["time"]):
                        rates = ranged
                        if (tick_time - float(rates[-1]["time"])) <= 180:
                            break
                except Exception:
                    pass

            time.sleep(0.5)
            rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, count)
            retries -= 1

        if rates is None or len(rates) == 0:
            return pd.DataFrame()

        server_tz = getattr(self.cfg, "mt5_server_tz", None) or "US_EET"
        df = pd.DataFrame(rates)
        df["time"] = broker_epoch_series_to_utc(df["time"], server_tz)
        df = df.set_index("time").rename_axis("timestamp")
        df = df[["open", "high", "low", "close", "tick_volume"]].sort_index()
        if closed_only:
            current_min_utc = pd.Timestamp.now(tz=TZ_UTC).floor("min")
            df = df.loc[df.index < current_min_utc]
        return df

    def get_today_trade_summary(
        self,
        day_start_utc: pd.Timestamp,
        symbols: Optional[list[str]] = None,
    ) -> dict:
        """
        Reconstruct today's SweepBot trade count, realized PnL, consecutive losses,
        and pre-loss day_start_balance from MT5 history + open positions (MAGIC-filtered).
        """
        self._require_connection()
        mt5 = self._mt5
        server_tz = getattr(self.cfg, "mt5_server_tz", None) or "US_EET"
        base_symbols = [s.strip().upper() for s in (symbols or [self.cfg.symbol])]

        def _to_base_sym(raw_sym: str) -> str:
            u = raw_sym.strip().upper()
            for b in base_symbols:
                if u == b or u.startswith(b):
                    return b
            return u

        from_dt = day_start_utc.to_pydatetime() - dt.timedelta(days=1)
        to_dt = dt.datetime.now(TZ_UTC) + dt.timedelta(hours=14)
        deals = None
        try:
            deals = mt5.history_deals_get(from_dt, to_dt)
        except Exception:
            deals = None

        trades_by_symbol: dict[str, int] = {b: 0 for b in base_symbols}
        realized_pnl = 0.0
        consecutive_losses = 0

        if isinstance(deals, (list, tuple)) and deals:
            by_pos: dict[int, list] = {}
            for d in deals:
                pos_id = getattr(d, "position_id", None)
                if isinstance(pos_id, int) and pos_id > 0:
                    by_pos.setdefault(pos_id, []).append(d)

            closed_pnls: list[tuple[pd.Timestamp, float]] = []
            for pos_id, pos_deals in by_pos.items():
                if not any(
                    isinstance(getattr(d, "magic", None), int) and d.magic == self.MAGIC
                    for d in pos_deals
                ):
                    continue
                pos_deals_sorted = sorted(
                    pos_deals, key=lambda d: int(getattr(d, "time", 0) or 0)
                )
                first_t = getattr(pos_deals_sorted[0], "time", None)
                if not isinstance(first_t, (int, float)):
                    continue
                open_utc = broker_epoch_to_utc(first_t, server_tz)
                if open_utc < day_start_utc:
                    continue

                raw_s = getattr(pos_deals_sorted[0], "symbol", self.cfg.symbol)
                base_s = _to_base_sym(raw_s if isinstance(raw_s, str) else self.cfg.symbol)
                trades_by_symbol[base_s] = trades_by_symbol.get(base_s, 0) + 1

                pos_pnl = 0.0
                for d in pos_deals_sorted:
                    for fld in ("profit", "swap", "commission"):
                        val = getattr(d, fld, None)
                        if isinstance(val, (int, float)):
                            pos_pnl += float(val)
                if len(pos_deals_sorted) >= 2:
                    last_t = getattr(pos_deals_sorted[-1], "time", first_t)
                    close_utc = broker_epoch_to_utc(last_t, server_tz) if isinstance(last_t, (int, float)) else open_utc
                    realized_pnl += pos_pnl
                    closed_pnls.append((close_utc, pos_pnl))

            for _, pnl in sorted(closed_pnls, key=lambda x: x[0]):
                if pnl < 0:
                    consecutive_losses += 1
                else:
                    consecutive_losses = 0
        else:
            # Fallback to currently open SweepBot positions if history_deals_get returned none
            for pos in self.get_open_positions():
                open_t = pos.get("open_time")
                if open_t is not None and pd.Timestamp(open_t).tz_convert(TZ_UTC) >= day_start_utc:
                    base_s = _to_base_sym(pos["symbol"])
                    trades_by_symbol[base_s] = trades_by_symbol.get(base_s, 0) + 1

        day_start_balance = 0.0
        try:
            acc = mt5.account_info()
            bal = getattr(acc, "balance", None)
            if isinstance(bal, (int, float)) and bal > 0:
                day_start_balance = float(bal) - realized_pnl
        except Exception:
            day_start_balance = 0.0

        return {
            "trades_by_symbol": trades_by_symbol,
            "total_trades": sum(trades_by_symbol.values()),
            "realized_pnl": realized_pnl,
            "day_start_balance": day_start_balance,
            "consecutive_losses": consecutive_losses,
        }

    # ── Safety: close all positions ───────────────────────────────────────────

    def close_all_positions(self, symbol: Optional[str] = None, reason: str = "time-exit") -> None:
        """Close all open positions (filtered by symbol if provided)."""
        positions = self.get_open_positions(symbol)
        if not positions:
            log.info("[MT5] No positions to close at %s", reason)
            return
        for pos in positions:
            self.close_position(pos["ticket"])
        log.info("[MT5] All positions closed at %s", reason)

    def get_last_closed_pnl(self, ticket: str) -> Optional[float]:
        """Return realized net USD P&L recorded when *ticket* closed, if known."""
        return self._last_closed_pnls.get(str(ticket))

    def _deal_summary_for_position(
        self,
        ticket: str,
        default_price: float,
        fallback_comm: float = 0.0,
    ) -> tuple[float, float, float]:
        """Compute (gross_profit, net_usd, exit_price) from MT5 position deal history."""
        deals = self._mt5.history_deals_get(position=int(ticket))
        gross_profit = 0.0
        total_swap = 0.0
        total_comm = 0.0
        has_real_comm = False
        exit_price = default_price
        if deals:
            for d in deals:
                p_val = getattr(d, "profit", None)
                if isinstance(p_val, (int, float)):
                    gross_profit += float(p_val)
                s_val = getattr(d, "swap", None)
                if isinstance(s_val, (int, float)):
                    total_swap += float(s_val)
                c_val = getattr(d, "commission", None)
                if isinstance(c_val, (int, float)):
                    has_real_comm = True
                    total_comm += float(c_val)
            last_price = getattr(deals[-1], "price", None)
            if isinstance(last_price, (int, float)) and last_price > 0:
                exit_price = float(last_price)
        net_usd = (
            gross_profit + total_swap + total_comm
            if has_real_comm
            else gross_profit - fallback_comm
        )
        return gross_profit, net_usd, exit_price

    def check_sl_tp(self, symbol: Optional[str] = None, notifier: Optional[any] = None) -> list[str]:
        """
        Check open MT5 positions for dynamic breakeven (+1.3R) and track closed positions.
        Returns list of closed tickets.
        """
        if not self._connected or self._mt5 is None:
            return []

        mt5 = self._mt5
        open_positions = {str(p["ticket"]): p for p in self.get_open_positions(symbol)}
        closed_tickets = []

        # 1. Detect closed positions (tracked in-session and recovered pre-restart)
        tracked_tickets = list(self._active_orders.keys())
        for ticket in tracked_tickets:
            if symbol is not None and self._active_orders[ticket].symbol != symbol:
                continue
            if ticket not in open_positions:
                order = self._active_orders.pop(ticket)
                self._breakeven_active.discard(ticket)
                self._recovered_tickets.discard(ticket)
                closed_tickets.append(ticket)

                gross_profit, net_usd, exit_price = self._deal_summary_for_position(
                    ticket, order.entry_price, fallback_comm=order.commission_usd
                )
                self._last_closed_pnls[ticket] = net_usd
                usd_per_pip_lot = pip_value_usd_per_lot(order.symbol, exit_price)
                risk_usd = order.risk_pips * usd_per_pip_lot * order.lot_size
                net_r = net_usd / risk_usd if risk_usd > 0 else 0.0

                log.info(
                    "[MT5] Position %s (%s) closed @ %.5f | Gross: %+.2f USD | Net: %+.2f USD (%+.2fR)",
                    ticket, order.symbol, exit_price, gross_profit, net_usd, net_r,
                )
                if notifier and hasattr(notifier, "notify_close"):
                    notifier.notify_close(
                        ticket=ticket,
                        symbol=order.symbol,
                        reason="Broker SL/TP Exit",
                        net_r=net_r,
                        pnl_usd=net_usd,
                        exit_price=exit_price,
                    )

        if symbol is None:
            for ticket in list(self._recovered_tickets):
                if ticket not in open_positions:
                    self._recovered_tickets.discard(ticket)
                    closed_tickets.append(ticket)
                    gross_profit, net_usd, exit_price = self._deal_summary_for_position(ticket, 0.0)
                    self._last_closed_pnls[ticket] = net_usd
                    log.info(
                        "[MT5] Recovered position %s closed @ %.5f | Net: %+.2f USD",
                        ticket, exit_price, net_usd,
                    )
                    if notifier and hasattr(notifier, "notify_close"):
                        notifier.notify_close(
                            ticket=ticket,
                            symbol=self.cfg.symbol,
                            reason="Broker SL/TP Exit",
                            net_r=0.0,
                            pnl_usd=net_usd,
                            exit_price=exit_price,
                        )

        # 2. Dynamic Breakeven Trailing (+1.3R)
        if getattr(self.cfg, "enable_breakeven", True):
            for ticket, order in list(self._active_orders.items()):
                if ticket in self._breakeven_active or ticket not in open_positions:
                    continue
                pos = open_positions[ticket]
                sym = order.symbol
                pip = pip_size(sym)
                trigger_dist = self.cfg.breakeven_trigger_r * order.risk_pips * pip
                buf = self.cfg.breakeven_buffer_pips * pip

                try:
                    bid = self.get_current_bid(sym)
                    ask = self.get_ask(sym)
                except Exception:
                    continue

                new_sl = None
                if order.direction == Direction.LONG:
                    if bid >= order.entry_price + trigger_dist:
                        new_sl = order.entry_price + buf
                else:  # SHORT
                    if ask <= order.entry_price - trigger_dist:
                        new_sl = order.entry_price - buf

                if new_sl is not None:
                    actual_sym = self.resolve_symbol(sym)
                    rounded_sl = self._round_price(actual_sym, new_sl)
                    market_px = bid if order.direction == Direction.LONG else ask
                    if not self._check_stops_level(actual_sym, order.direction, market_px, rounded_sl, 0.0):
                        continue
                    request = {
                        "action": mt5.TRADE_ACTION_SLTP,
                        "position": int(ticket),
                        "symbol": actual_sym,
                        "sl": rounded_sl,
                        "tp": pos["tp"],
                    }
                    result = mt5.order_send(request)
                    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                        self._breakeven_active.add(ticket)
                        log.info("[BREAKEVEN] MT5 position %s (%s) SL trailed to %.5f", ticket, sym, new_sl)
                        if notifier and hasattr(notifier, "notify_breakeven"):
                            notifier.notify_breakeven(
                                sym, ticket, new_sl,
                                trigger_r=getattr(self.cfg, "breakeven_trigger_r", None),
                            )
                    else:
                        log.warning("[BREAKEVEN] Failed to update SL for %s: %s", ticket, getattr(result, "comment", mt5.last_error()))

        return closed_tickets
