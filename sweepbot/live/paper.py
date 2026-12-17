"""
sweepbot/live/paper.py
-----------------------
Paper trading broker — simulates execution using live MT5 price feed
but does NOT send real orders. Tracks positions in memory.

Uses the same M1 fill and dynamic breakeven logic as the backtest for consistency.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from sweepbot.config import CFG, TZ_IST, pip_size
from sweepbot.live.broker_base import BrokerBase
from sweepbot.risk import OrderSpec, pip_value_usd_per_lot
from sweepbot.strategy import Direction

log = logging.getLogger(__name__)


@dataclass
class _PaperPosition:
    ticket: str
    direction: Direction
    lots: float
    open_price: float
    sl: float
    tp: float
    open_time: pd.Timestamp
    symbol: str
    risk_pips: float = 0.0
    initial_sl: float = 0.0
    breakeven_active: bool = False
    commission_usd: float = 0.0


class PaperBroker(BrokerBase):
    """
    Paper broker backed by a live MT5 price feed for tick data.
    Positions are held in memory with multi-pair support and realized P&L tracking.
    """

    def __init__(
        self,
        mt5_module=None,
        cfg=CFG,
        initial_balance: float = 10_000.0,
        state_path: Optional[str] = None,
    ):
        self.cfg = cfg
        self._positions: dict[str, _PaperPosition] = {}
        self._closed_trades: list[dict] = []
        self._last_closed_pnls: dict[str, float] = {}
        self._mt5 = mt5_module  # optional real MT5 for price feed
        self._balance: float = initial_balance
        self._initial_balance: float = initial_balance
        self._state_path: Optional[Path] = Path(state_path) if state_path else None
        if self._state_path is not None:
            self._load_state()

    def _save_state(self) -> None:
        if self._state_path is None:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "balance": self._balance,
                "initial_balance": self._initial_balance,
                "positions": [
                    {
                        "ticket": p.ticket,
                        "direction": p.direction.name,
                        "lots": p.lots,
                        "open_price": p.open_price,
                        "sl": p.sl,
                        "tp": p.tp,
                        "open_time": p.open_time.isoformat(),
                        "symbol": p.symbol,
                        "risk_pips": p.risk_pips,
                        "initial_sl": p.initial_sl,
                        "breakeven_active": p.breakeven_active,
                        "commission_usd": p.commission_usd,
                    }
                    for p in self._positions.values()
                ],
                "closed_trades": self._closed_trades[-200:],
            }
            self._state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            log.warning("[PAPER] Failed to save state to %s: %s", self._state_path, exc)

    def _load_state(self) -> None:
        if self._state_path is None or not self._state_path.exists():
            return
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(data.get("balance"), (int, float)):
                self._balance = float(data["balance"])
            if isinstance(data.get("initial_balance"), (int, float)):
                self._initial_balance = float(data["initial_balance"])
            for raw in data.get("positions", []):
                pos = _PaperPosition(
                    ticket=str(raw["ticket"]),
                    direction=Direction[str(raw["direction"])],
                    lots=float(raw["lots"]),
                    open_price=float(raw["open_price"]),
                    sl=float(raw["sl"]),
                    tp=float(raw["tp"]),
                    open_time=pd.Timestamp(raw["open_time"]),
                    symbol=str(raw["symbol"]),
                    risk_pips=float(raw.get("risk_pips", 0.0)),
                    initial_sl=float(raw.get("initial_sl", raw["sl"])),
                    breakeven_active=bool(raw.get("breakeven_active", False)),
                    commission_usd=float(raw.get("commission_usd", 0.0)),
                )
                self._positions[pos.ticket] = pos
            if isinstance(data.get("closed_trades"), list):
                self._closed_trades = list(data["closed_trades"])
            if self._positions:
                log.warning(
                    "[PAPER STATE RECOVERY] Restored %d open position(s), balance=$%.2f",
                    len(self._positions), self._balance,
                )
        except Exception as exc:
            log.warning("[PAPER] Failed to load state from %s: %s", self._state_path, exc)

    def get_last_closed_pnl(self, ticket: str) -> Optional[float]:
        return self._last_closed_pnls.get(str(ticket))

    def _live_spread_pips(self, symbol: str) -> float:
        pip = pip_size(symbol)
        if self._mt5 is not None and pip > 0:
            try:
                from sweepbot.live.mt5 import resolve_mt5_symbol
                actual_sym = resolve_mt5_symbol(self._mt5, symbol)
                tick = self._mt5.symbol_info_tick(actual_sym)
                if tick and getattr(tick, "ask", 0) > 0 and getattr(tick, "bid", 0) > 0:
                    return max(0.0, (float(tick.ask) - float(tick.bid)) / pip)
            except Exception:
                pass
        return float(self.cfg.spread_pips)

    def get_ask(self, symbol: str) -> float:
        if self._mt5 is not None:
            from sweepbot.live.mt5 import resolve_mt5_symbol
            actual_sym = resolve_mt5_symbol(self._mt5, symbol)
            tick = self._mt5.symbol_info_tick(actual_sym)
            if tick and getattr(tick, "ask", 0) > 0:
                return float(tick.ask)
        return self.get_current_bid(symbol) + float(self.cfg.spread_pips) * pip_size(symbol)

    def ensure_connected(self, max_retries: int = 3, retry_delay_sec: float = 5.0) -> bool:
        """Verify underlying MT5 price feed connection when available."""
        if self._mt5 is None:
            return True
        try:
            t_info = self._mt5.terminal_info()
            if t_info is not None and getattr(t_info, "connected", True):
                return True
        except Exception:
            pass
        import time
        from sweepbot.live.mt5 import MT5Broker
        tmp = MT5Broker(cfg=self.cfg)
        tmp._mt5 = self._mt5
        return tmp.ensure_connected(max_retries=max_retries, retry_delay_sec=retry_delay_sec)

    # ── BrokerBase implementation ─────────────────────────────────────────────

    def get_account_balance(self) -> float:
        """Paper equity: realized balance + unrealized floating PnL."""
        return self._balance + self._get_unrealized_pnl()

    def _get_unrealized_pnl(self) -> float:
        """Calculate floating unrealized P&L in USD across all open positions."""
        total_unrealized = 0.0
        for pos in self._positions.values():
            try:
                bid = self.get_current_bid(pos.symbol)
                pip = pip_size(pos.symbol)
                usd_per_pip_lot = pip_value_usd_per_lot(pos.symbol, bid)
                if pos.direction == Direction.LONG:
                    pips = (bid - pos.open_price) / pip
                else:
                    ask = bid + self._live_spread_pips(pos.symbol) * pip
                    pips = (pos.open_price - ask) / pip
                total_unrealized += pips * usd_per_pip_lot * pos.lots
            except Exception:
                continue
        return total_unrealized

    def get_current_bid(self, symbol: str) -> float:
        if self._mt5 is not None:
            from sweepbot.live.mt5 import resolve_mt5_symbol
            actual_sym = resolve_mt5_symbol(self._mt5, symbol)
            tick = self._mt5.symbol_info_tick(actual_sym)
            if tick:
                return float(tick.bid)
        raise RuntimeError(f"No MT5 price feed available for {symbol}")

    def place_order(self, order: OrderSpec) -> Optional[str]:
        ticket = str(uuid.uuid4())[:8].upper()
        sym = getattr(order, "symbol", self.cfg.symbol)
        pos = _PaperPosition(
            ticket=ticket,
            direction=order.direction,
            lots=order.lot_size,
            open_price=order.entry_price,
            sl=order.stop_price,
            tp=order.target_price,
            open_time=pd.Timestamp.now(tz=TZ_IST),
            symbol=sym,
            risk_pips=order.risk_pips,
            initial_sl=order.stop_price,
            commission_usd=order.commission_usd,
        )
        self._positions[ticket] = pos
        self._balance -= order.commission_usd
        self._save_state()
        log.info(
            "[PAPER] Order placed: %s %s %.2fL @ %.5f SL=%.5f TP=%.5f ticket=%s (comm: $%.2f)",
            order.direction.name, sym,
            order.lot_size, order.entry_price,
            order.stop_price, order.target_price, ticket,
            order.commission_usd,
        )
        return ticket

    def close_position(self, ticket: str, exit_price: Optional[float] = None) -> bool:
        pos = self._positions.pop(ticket, None)
        if pos is None:
            log.warning("[PAPER] Tried to close unknown ticket: %s", ticket)
            return False

        pip = pip_size(pos.symbol)
        if exit_price is None:
            try:
                bid = self.get_current_bid(pos.symbol)
                if pos.direction == Direction.LONG:
                    exit_price = bid
                else:
                    exit_price = bid + self._live_spread_pips(pos.symbol) * pip
            except Exception:
                exit_price = pos.open_price

        # Calculate realized P&L
        if pos.direction == Direction.LONG:
            pips = (exit_price - pos.open_price) / pip
        else:
            pips = (pos.open_price - exit_price) / pip

        usd_per_pip_lot = pip_value_usd_per_lot(pos.symbol, exit_price)
        gross_usd = pips * usd_per_pip_lot * pos.lots
        self._balance += gross_usd

        net_r = (gross_usd - pos.commission_usd) / (pos.lots * pos.risk_pips * usd_per_pip_lot) if (pos.lots * pos.risk_pips * usd_per_pip_lot) > 0 else 0.0

        log.info(
            "[PAPER] Closed %s %s @ %.5f (open: %.5f | PnL: %+.2f USD | %+.2fR)",
            ticket, pos.symbol, exit_price, pos.open_price, gross_usd, net_r,
        )
        net_pnl = gross_usd - pos.commission_usd
        self._last_closed_pnls[ticket] = net_pnl
        self._closed_trades.append({
            "ticket": ticket,
            "symbol": pos.symbol,
            "direction": pos.direction.name,
            "lots": pos.lots,
            "open_price": pos.open_price,
            "close_price": exit_price,
            "sl": pos.sl,
            "tp": pos.tp,
            "gross_pnl_usd": gross_usd,
            "commission_usd": pos.commission_usd,
            "net_pnl_usd": net_pnl,
            "net_r": net_r,
        })
        self._save_state()
        return True

    def get_open_positions(self, symbol: Optional[str] = None) -> list[dict]:
        positions = self._positions.values()
        if symbol is not None:
            positions = [p for p in positions if p.symbol == symbol]
        return [
            {
                "ticket": p.ticket,
                "symbol": p.symbol,
                "direction": p.direction.name,
                "lots": p.lots,
                "open_price": p.open_price,
                "sl": p.sl,
                "tp": p.tp,
                "open_time": p.open_time,
                "breakeven_active": p.breakeven_active,
            }
            for p in positions
        ]

    def get_m1_bars(self, symbol: str, count: int, closed_only: bool = True) -> pd.DataFrame:
        if self._mt5 is None:
            raise RuntimeError("No MT5 module available")
        from sweepbot.config import TZ_UTC
        from sweepbot.live.mt5 import resolve_mt5_symbol
        mt5 = self._mt5
        actual_sym = resolve_mt5_symbol(mt5, symbol)
        rates = mt5.copy_rates_from_pos(actual_sym, mt5.TIMEFRAME_M1, 0, count)
        if rates is None:
            return pd.DataFrame()
        from sweepbot.data.timeutil import broker_epoch_series_to_utc
        server_tz = getattr(self.cfg, "mt5_server_tz", None) or "US_EET"
        df = pd.DataFrame(rates)
        df["time"] = broker_epoch_series_to_utc(df["time"], server_tz)
        df = df.set_index("time").rename_axis("timestamp")
        df = df[["open", "high", "low", "close", "tick_volume"]].sort_index()
        if closed_only:
            cur_min_utc = pd.Timestamp.now(tz=TZ_UTC).floor("min")
            df = df.loc[df.index < cur_min_utc]
        return df

    # ── Paper-specific helpers ────────────────────────────────────────────────

    def check_sl_tp(self, symbol: Optional[str] = None, notifier: Optional[any] = None) -> list[str]:
        """
        Check open positions against current price.
        Applies dynamic breakeven trailing (SDD §2.7) and closes any that hit SL or TP.
        Returns list of tickets closed.
        """
        closed = []
        for ticket, pos in list(self._positions.items()):
            if symbol is not None and pos.symbol != symbol:
                continue

            try:
                bid = self.get_current_bid(pos.symbol)
            except Exception:
                continue

            pip = pip_size(pos.symbol)
            ask = bid + self._live_spread_pips(pos.symbol) * pip

            # 1. Dynamic Breakeven Trailing (trigger at +1.3R)
            if getattr(self.cfg, "enable_breakeven", True) and not pos.breakeven_active and pos.risk_pips > 0:
                trigger_dist = self.cfg.breakeven_trigger_r * pos.risk_pips * pip
                buf = self.cfg.breakeven_buffer_pips * pip

                if pos.direction == Direction.LONG:
                    if bid >= pos.open_price + trigger_dist:
                        pos.sl = pos.open_price + buf
                        pos.breakeven_active = True
                        self._save_state()
                        log.info("[BREAKEVEN] %s %s moved to %.5f", pos.symbol, ticket, pos.sl)
                        if notifier and hasattr(notifier, "notify_breakeven"):
                            notifier.notify_breakeven(
                                pos.symbol, ticket, pos.sl,
                                trigger_r=getattr(self.cfg, "breakeven_trigger_r", None),
                            )
                else:  # SHORT
                    if ask <= pos.open_price - trigger_dist:
                        pos.sl = pos.open_price - buf
                        pos.breakeven_active = True
                        self._save_state()
                        log.info("[BREAKEVEN] %s %s moved to %.5f", pos.symbol, ticket, pos.sl)
                        if notifier and hasattr(notifier, "notify_breakeven"):
                            notifier.notify_breakeven(
                                pos.symbol, ticket, pos.sl,
                                trigger_r=getattr(self.cfg, "breakeven_trigger_r", None),
                            )

            # 2. Check SL / TP Hit
            if pos.direction == Direction.LONG:
                if bid <= pos.sl:
                    self.close_position(ticket, exit_price=pos.sl)
                    closed.append(ticket)
                    if notifier and hasattr(notifier, "notify_close") and self._closed_trades:
                        tr = self._closed_trades[-1]
                        notifier.notify_close(ticket, pos.symbol, "SL", tr["net_r"], tr["net_pnl_usd"], pos.sl)
                elif bid >= pos.tp:
                    self.close_position(ticket, exit_price=pos.tp)
                    closed.append(ticket)
                    if notifier and hasattr(notifier, "notify_close") and self._closed_trades:
                        tr = self._closed_trades[-1]
                        notifier.notify_close(ticket, pos.symbol, "TP", tr["net_r"], tr["net_pnl_usd"], pos.tp)
            else:  # SHORT
                if ask >= pos.sl:
                    self.close_position(ticket, exit_price=pos.sl)
                    closed.append(ticket)
                    if notifier and hasattr(notifier, "notify_close") and self._closed_trades:
                        tr = self._closed_trades[-1]
                        notifier.notify_close(ticket, pos.symbol, "SL", tr["net_r"], tr["net_pnl_usd"], pos.sl)
                elif ask <= pos.tp:
                    self.close_position(ticket, exit_price=pos.tp)
                    closed.append(ticket)
                    if notifier and hasattr(notifier, "notify_close") and self._closed_trades:
                        tr = self._closed_trades[-1]
                        notifier.notify_close(ticket, pos.symbol, "TP", tr["net_r"], tr["net_pnl_usd"], pos.tp)

        return closed
