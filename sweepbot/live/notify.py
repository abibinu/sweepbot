"""
sweepbot/live/notify.py
-----------------------
Telegram notifications for live/paper trading events.

Sends instant updates for:
  - Session startup & armed symbols
  - Order entry / fill confirmation
  - Dynamic breakeven trailing trigger
  - Trade close (TP, SL, Time Exit, P&L in USD and R)
  - Daily loss kill switch alert
  - Session standby / next wake time
  - MT5 connection health & recovery
  - Program errors & termination alerts
"""
from __future__ import annotations

import html
import json
import logging
import queue
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

from sweepbot.config import Config
from sweepbot.risk import OrderSpec

log = logging.getLogger(__name__)


def _certifi_ssl_context() -> Optional[ssl.SSLContext]:
    """Return an SSLContext backed by Mozilla CA bundle for fresh Windows Server VMs."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass
    try:
        from pip._vendor import certifi as pip_certifi  # type: ignore[import-not-found]
        return ssl.create_default_context(cafile=pip_certifi.where())
    except Exception:
        return None


class TelegramNotifier:
    """Sends trading notifications to a Telegram chat (non-blocking worker + flush)."""

    def __init__(self, bot_token: Optional[str] = None, chat_id: Optional[str] = None):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self._enabled = bool(bot_token and chat_id)
        self._queue: queue.Queue[str] = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._worker_lock = threading.Lock()

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._drain_loop, name="telegram-notifier", daemon=True
                )
                self._worker.start()

    def _drain_loop(self) -> None:
        while True:
            text = self._queue.get()
            try:
                self._post_message(text)
            except Exception as exc:
                log.warning("[TELEGRAM] Background worker error: %s", exc)
            finally:
                self._queue.task_done()

    def _enqueue(self, text: str) -> None:
        if not self._enabled:
            return
        self._ensure_worker()
        self._queue.put(text)

    def flush(self, timeout: float = 5.0) -> None:
        """Wait briefly for queued background notifications to finish sending."""
        if not self._enabled or self._worker is None:
            return
        import time as _time
        ev = threading.Event()
        end = _time.monotonic() + timeout
        while self._queue.unfinished_tasks > 0 and _time.monotonic() < end:
            ev.wait(0.02)

    def _post_message(self, text: str) -> bool:
        if not self._enabled:
            return False

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "HTML",
        }

        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json", "User-Agent": "SweepBot/1.0"},
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    res = json.loads(resp.read().decode())
                    return bool(res.get("ok"))
            except urllib.error.URLError as ssl_err:
                if isinstance(getattr(ssl_err, "reason", None), ssl.SSLError):
                    ctx = _certifi_ssl_context()
                    if ctx is not None:
                        with urllib.request.urlopen(req, timeout=5, context=ctx) as resp:
                            res = json.loads(resp.read().decode())
                            return bool(res.get("ok"))
                raise
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            log.warning("[TELEGRAM] HTTP Error %d: %s", e.code, err_body)
            return False
        except Exception as e:
            log.warning("[TELEGRAM] Notification failed: %s", e)
            return False

    def send_message(self, text: str, async_send: bool = False) -> bool:
        """Send a Telegram message synchronously by default, or enqueue if async_send=True."""
        if not self._enabled:
            return False
        if async_send:
            self._enqueue(text)
            return True
        return self._post_message(text)

    def notify_startup(
        self,
        date_str: str,
        symbols: list[str],
        equity: float,
        kill_threshold: float,
        mode: str,
    ) -> None:
        msg = (
            f"<b>SweepBot Session Started</b>\n"
            f"<b>Date:</b> {date_str}\n"
            f"<b>Mode:</b> {mode.upper()}\n"
            f"<b>Symbols:</b> {', '.join(symbols)}\n"
            f"<b>Starting Equity:</b> ${equity:,.2f}\n"
            f"<b>Kill Switch (-1.5%):</b> ${kill_threshold:,.2f}"
        )
        self._enqueue(msg)

    def notify_order(self, order: OrderSpec, ticket: str) -> None:
        direction = "BUY" if order.direction.name == "LONG" else "SELL"
        msg = (
            f"<b>SweepBot Order Placed</b>\n"
            f"<b>Symbol:</b> {order.symbol}\n"
            f"<b>Direction:</b> {direction}\n"
            f"<b>Lot Size:</b> {order.lot_size:.2f}L\n"
            f"<b>Entry Price:</b> {order.entry_price:.5f}\n"
            f"<b>Stop Loss:</b> {order.stop_price:.5f} ({order.risk_pips:.1f} pips)\n"
            f"<b>Take Profit:</b> {order.target_price:.5f}\n"
            f"<b>Risk Amount:</b> ${order.risk_amount_usd:,.2f}\n"
            f"<b>Ticket:</b> {ticket}"
        )
        self._enqueue(msg)

    def notify_breakeven(
        self,
        symbol: str,
        ticket: str,
        new_sl: float,
        trigger_r: Optional[float] = None,
    ) -> None:
        trig_text = f"+{trigger_r:.1f}R reached" if trigger_r is not None else "breakeven reached"
        msg = (
            f"<b>Dynamic Breakeven Trailed</b>\n"
            f"<b>Symbol:</b> {html.escape(symbol)}\n"
            f"<b>Ticket:</b> {html.escape(str(ticket))}\n"
            f"<b>New SL:</b> {new_sl:.5f} ({trig_text}, risk removed)"
        )
        self._enqueue(msg)

    def notify_close(
        self,
        ticket: str,
        symbol: str,
        reason: str,
        net_r: float,
        pnl_usd: float,
        exit_price: float,
    ) -> None:
        outcome = "WIN" if pnl_usd > 0 else ("SCRATCH" if abs(pnl_usd) < 1.0 else "LOSS")
        msg = (
            f"<b>SweepBot Position Closed [{outcome}]</b>\n"
            f"<b>Symbol:</b> {symbol}\n"
            f"<b>Ticket:</b> {ticket}\n"
            f"<b>Reason:</b> {reason}\n"
            f"<b>Exit Price:</b> {exit_price:.5f}\n"
            f"<b>P&L:</b> {pnl_usd:+.2f} USD ({net_r:+.2f}R)"
        )
        self._enqueue(msg)

    def notify_kill_switch(self, current_balance: float, threshold: float) -> None:
        msg = (
            f"<b>KILL SWITCH TRIGGERED</b>\n"
            f"Current Balance: ${current_balance:,.2f} <= ${threshold:,.2f}\n"
            f"All positions closed. Standing by until next trading day."
        )
        self._enqueue(msg)

    def notify_session_end(
        self,
        date_str: str,
        strategy: str,
        trades_taken: int,
        equity: float,
        reason: str,
        next_session_str: Optional[str] = None,
    ) -> None:
        next_line = (
            f"\n<b>Next Session Wake:</b> {html.escape(next_session_str)}"
            if next_session_str
            else ""
        )
        msg = (
            f"<b>SweepBot Session Standby</b>\n"
            f"<b>Date:</b> {html.escape(date_str)}\n"
            f"<b>Strategy:</b> {html.escape(strategy.upper())}\n"
            f"<b>Reason:</b> {html.escape(reason)}\n"
            f"<b>Trades Taken:</b> {trades_taken}\n"
            f"<b>Current Equity:</b> ${equity:,.2f}"
            f"{next_line}"
        )
        self._enqueue(msg)

    def notify_connection(self, status: str, details: str = "") -> None:
        det_line = f"\n<b>Details:</b> {html.escape(details)}" if details else ""
        msg = (
            f"<b>MT5 Connection Status</b>\n"
            f"<b>Status:</b> {html.escape(status)}"
            f"{det_line}"
        )
        self._enqueue(msg)

    def notify_error(self, context: str, error_msg: str) -> None:
        msg = (
            f"<b>SweepBot Warning / Recoverable Error</b>\n"
            f"<b>Context:</b> {html.escape(context)}\n"
            f"<b>Error:</b> {html.escape(error_msg)}"
        )
        self._enqueue(msg)

    def notify_termination(
        self,
        reason: str,
        mode: str,
        strategy: str,
        details: str = "",
    ) -> None:
        det_line = f"\n<b>Details:</b> {html.escape(details)}" if details else ""
        msg = (
            f"<b>SWEEPBOT PROCESS TERMINATED</b>\n"
            f"<b>Mode:</b> {html.escape(mode.upper())} / {html.escape(strategy.upper())}\n"
            f"<b>Reason:</b> {html.escape(reason)}"
            f"{det_line}"
        )
        self.flush(timeout=5.0)
        self._post_message(msg)
