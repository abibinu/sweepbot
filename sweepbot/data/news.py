"""High-impact economic news calendar loading and FundingPips ±5-min blackout checks."""
from __future__ import annotations

import datetime as dt
import json
import logging
import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from sweepbot.config import TZ_NY, TZ_UTC

log = logging.getLogger(__name__)

FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"


@dataclass(frozen=True)
class NewsEvent:
    """Single high-impact scheduled macroeconomic release."""
    timestamp_utc: pd.Timestamp
    currency: str
    title: str
    impact: str = "High"


def symbol_currencies(symbol: str) -> tuple[str, ...]:
    """Extract 3-letter base/quote currencies from a forex symbol like 'EURUSD+'."""
    cleaned = "".join(ch for ch in symbol.upper() if ch.isalpha())
    if len(cleaned) >= 6:
        return (cleaned[:3], cleaned[3:6])
    return (cleaned,) if cleaned else ("USD",)


def generate_nfp_events(years: list[int] | tuple[int, ...]) -> list[NewsEvent]:
    """Generate deterministic US Non-Farm Payrolls timestamps (1st Friday, 08:30 NY)."""
    events: list[NewsEvent] = []
    for yr in sorted(set(years)):
        for month in range(1, 13):
            d = dt.date(yr, month, 1)
            while d.weekday() != 4:  # Friday
                d += dt.timedelta(days=1)
            ny_dt = dt.datetime(d.year, d.month, d.day, 8, 30, tzinfo=TZ_NY)
            ts_utc = pd.Timestamp(ny_dt).tz_convert(TZ_UTC)
            events.append(
                NewsEvent(
                    timestamp_utc=ts_utc,
                    currency="USD",
                    title="US Non-Farm Payrolls (NFP)",
                    impact="High",
                )
            )
    return events


def refresh_news_calendar_cache(
    cache_path: str | Path,
    url: str = FF_CALENDAR_URL,
    timeout: float = 5.0,
    max_age_hours: float = 6.0,
) -> list[NewsEvent]:
    """Fetch weekly ForexFactory High-impact events and cache to JSON (with certifi fallback)."""
    path = Path(cache_path)
    if path.exists() and max_age_hours > 0:
        try:
            age_sec = dt.datetime.now(dt.timezone.utc).timestamp() - path.stat().st_mtime
            if age_sec < max_age_hours * 3600.0:
                return _read_cached_json(path)
        except OSError:
            pass

    req = urllib.request.Request(url, headers={"User-Agent": "SweepBot/1.0"})
    raw_bytes: Optional[bytes] = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
    except Exception as exc:
        if "CERTIFICATE_VERIFY_FAILED" in str(exc):
            try:
                import certifi
                ctx = ssl.create_default_context(cafile=certifi.where())
                with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                    raw_bytes = resp.read()
            except Exception as exc2:
                log.warning("[NEWS] Calendar fetch failed (SSL fallback): %s", exc2)
        else:
            log.warning("[NEWS] Calendar fetch failed (%s); using local cache/NFP fallback.", exc)

    if raw_bytes is None:
        return _read_cached_json(path) if path.exists() else []

    try:
        items = json.loads(raw_bytes.decode("utf-8"))
        events: list[NewsEvent] = []
        serialized = []
        for item in items:
            if str(item.get("impact", "")).strip().lower() != "high":
                continue
            raw_date = item.get("date")
            if not raw_date:
                continue
            ts = pd.to_datetime(raw_date, utc=True, errors="coerce")
            if pd.isna(ts):
                continue
            ccy = str(item.get("country", "ALL")).strip().upper() or "ALL"
            title = str(item.get("title", "High-Impact News")).strip()
            events.append(NewsEvent(timestamp_utc=pd.Timestamp(ts), currency=ccy, title=title, impact="High"))
            serialized.append({
                "timestamp_utc": pd.Timestamp(ts).isoformat(),
                "currency": ccy,
                "title": title,
                "impact": "High",
            })

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
        log.info("[NEWS] Refreshed calendar cache (%d high-impact events) -> %s", len(events), path)
        return events
    except Exception as exc:
        log.warning("[NEWS] Failed parsing calendar JSON: %s", exc)
        return _read_cached_json(path) if path.exists() else []


def _read_cached_json(path: Path) -> list[NewsEvent]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        events: list[NewsEvent] = []
        for row in data:
            ts = pd.to_datetime(row.get("timestamp_utc"), utc=True, errors="coerce")
            if pd.isna(ts):
                continue
            events.append(
                NewsEvent(
                    timestamp_utc=pd.Timestamp(ts),
                    currency=str(row.get("currency", "ALL")).strip().upper() or "ALL",
                    title=str(row.get("title", "High-Impact News")).strip(),
                    impact=str(row.get("impact", "High")),
                )
            )
        return events
    except Exception as exc:
        log.warning("[NEWS] Failed to read cache %s: %s", path, exc)
        return []


def _read_news_csv(csv_path: Path) -> list[NewsEvent]:
    try:
        df = pd.read_csv(csv_path)
        ts_col = next((c for c in ("timestamp", "datetime", "time", "date") if c in df.columns), df.columns[0])
        ccy_col = next((c for c in ("currency", "country", "ccy") if c in df.columns), None)
        title_col = next((c for c in ("title", "event", "name") if c in df.columns), None)
        imp_col = next((c for c in ("impact",) if c in df.columns), None)

        events: list[NewsEvent] = []
        for _, row in df.iterrows():
            if imp_col and str(row[imp_col]).strip().lower() not in ("high", "red", "3", ""):
                continue
            ts = pd.to_datetime(row[ts_col], utc=True, errors="coerce")
            if pd.isna(ts):
                continue
            ccy = str(row[ccy_col]).strip().upper() if ccy_col else "ALL"
            title = str(row[title_col]).strip() if title_col else "Scheduled News"
            events.append(NewsEvent(timestamp_utc=pd.Timestamp(ts), currency=ccy, title=title, impact="High"))
        return events
    except Exception as exc:
        log.warning("[NEWS BLACKOUT] Failed to read CSV %s: %s", csv_path, exc)
        return []


def load_news_events(
    news_csv: Optional[str] = None,
    cache_path: Optional[str] = None,
    years: Optional[list[int]] = None,
    include_nfp: bool = True,
) -> list[NewsEvent]:
    """Load merged high-impact news events from local CSV, cached FF JSON, and optional NFP schedule."""
    events: list[NewsEvent] = []
    if cache_path:
        cp = Path(cache_path)
        if cp.exists():
            events.extend(_read_cached_json(cp))
    if news_csv:
        nc = Path(news_csv)
        if nc.exists():
            events.extend(_read_news_csv(nc))
        else:
            log.warning("[NEWS BLACKOUT] File not found: %s", nc)
    if include_nfp:
        yrs = years or [dt.datetime.now(TZ_UTC).year]
        events.extend(generate_nfp_events(yrs))

    # Deduplicate by (minute-rounded UTC timestamp, currency)
    deduped: dict[tuple[pd.Timestamp, str], NewsEvent] = {}
    for ev in events:
        key = (ev.timestamp_utc.floor("min"), ev.currency)
        deduped.setdefault(key, ev)
    return sorted(deduped.values(), key=lambda e: e.timestamp_utc)


def active_news_blackout(
    now_ts: pd.Timestamp,
    symbol: str,
    events: list[NewsEvent],
    window_min: int = 5,
) -> Optional[NewsEvent]:
    """Return matching NewsEvent if *now_ts* is within +/- *window_min* for *symbol*'s currencies."""
    if not events or window_min <= 0:
        return None
    now_utc = now_ts.tz_convert(TZ_UTC) if now_ts.tzinfo else now_ts.tz_localize(TZ_UTC)
    sym_ccys = set(symbol_currencies(symbol))
    limit_sec = float(window_min) * 60.0
    for ev in events:
        if ev.currency != "ALL" and ev.currency not in sym_ccys:
            continue
        if abs((now_utc - ev.timestamp_utc).total_seconds()) <= limit_sec:
            return ev
    return None
