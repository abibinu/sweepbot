# SweepBot Optimization Context (for Claude Chat / Offline Research)

This folder (`data/exports/`) contains everything needed to reproduce SweepBot's M5 scalping backtests and run new walk-forward optimization experiments outside MT5 (e.g., in Claude Analysis / Jupyter / Python).

## 1. Files Included
- **UTC M1 Bar CSVs** (converted from Vantage `US_EET` (`NY+7`) broker timestamps into **true UTC**):
  - `EURUSD_M1_2024_UTC.csv`, `EURUSD_M1_2025_UTC.csv`, `EURUSD_M1_2026_UTC.csv`
  - `USDJPY_M1_2024_UTC.csv`, `USDJPY_M1_2025_UTC.csv`, `USDJPY_M1_2026_UTC.csv`
  - `GBPUSD_M1_2024_UTC.csv`, `GBPUSD_M1_2025_UTC.csv`, `GBPUSD_M1_2026_UTC.csv`
  - `AUDUSD_M1_2024_UTC.csv`, `AUDUSD_M1_2025_UTC.csv`, `AUDUSD_M1_2026_UTC.csv`
  - `USDCAD_M1_2024_UTC.csv`, `USDCAD_M1_2025_UTC.csv`, `USDCAD_M1_2026_UTC.csv`
  - `EURJPY_M1_2026_UTC.csv`, `GBPJPY_M1_2026_UTC.csv`, `XAUUSD_M1_2026_UTC.csv` (`2026-09-08/11 -> 2026-12-18`)
  - **UTC M5 Bar CSVs (`2025-08-15 -> 2026-12-18`, `~6.5 MB` each)** — retrieved via MT5 `TIMEFRAME_M5` after unlocking `maxbars = Unlimited` (fills `Jan–Jul 2026 EURUSD` gap; calibrated to match M1 on `USDJPY Aug25–Dec26`: `50` trades, `+16.97R` vs `+16.95R` on M1):
    - `EURUSD_M5_2025_2026_UTC.csv`, `USDJPY_M5_2025_2026_UTC.csv`, `EURJPY_M5_2025_2026_UTC.csv`, `GBPJPY_M5_2025_2026_UTC.csv`, `XAUUSD_M5_2025_2026_UTC.csv`
  - Columns: `timestamp` (ISO UTC), `open`, `high`, `low`, `close`, `tick_volume`, `spread` (MT5 points: e.g., `5` points = `0.5` pips on 5-digit pairs and 3-digit JPY pairs).
  - **Coverage Caveat**: `USDJPY`, `GBPUSD`, `AUDUSD`, and `USDCAD` M1 span `2024-01-01 22:00 UTC -> 2026-12-18 01:55 UTC`. `EURUSD_M1_2026_UTC.csv` begins at `2026-07-20`, while `EURUSD_M5_2025_2026_UTC.csv` covers `Jan–Jul 2026`. Vantage's MT5 server hard-caps API pulls per request history batch at `~100,000` bars (`~3.2` mo M1, `~16` mo M5, `~4` yr M15, `~6` yr H1) even with `maxbars=Unlimited`, so `2018–2023` M1 requires interactive MT5 History Center `.hcc` sync or external historical CSVs.
- **Reference Trade Exports** (`$6.00/lot` round-turn commission + `0.5` pip spread, updated through `2026-12-18`):
  - `trades_ref_35R_300m_EURUSD_USDJPY.csv` — Current **`3.5R / 300m`** profile (`192` trades, `38.5%` WR, `+78.26R` net, `9.11R` max DD, `95% CI [+0.141, +0.682]`).
  - `trades_ref_11_EURUSD_USDJPY.csv` — Prior **`#11` (`2.5R / 180m`)** baseline (`192` trades, `45.3%` WR, `+43.72R` net, `8.10R` max DD).
  - `trades_ref_candB_3pairs.csv` — Prior 3-pair **`Candidate B`** baseline on `2024–2026-10-29` (`323` trades, `+62.51R` net, `20.24R` max DD).

Verify your backtester reproduces `trades_ref_35R_300m_EURUSD_USDJPY.csv` (`192` trades, `+78.26R`, `9.11R` max DD) before testing new instruments.

## 2. Current Strategy Rules (`sweepbot/strategy_scalp.py`, `sweepbot/config.py`)
- **Pairs**: `EURUSD`, `USDJPY` (`pip = 0.0001` for `EURUSD`/`GBPUSD`, `0.01` for `USDJPY`). (`AUDUSD` `-2.86R` and `USDCAD` `-13.78R` failed `2024–2026` unchanged.)
- **Bar Resampling**: Resample M1 into completed `5min` bars (`label='left', closed='left'`). Entry occurs at the open of the **next** M5 bar after the confirmation bar closes (zero look-ahead).
- **Rolling Levels & Signal (Two-Candle Sweep-and-Reject)**:
  - `prior_high` = max high over previous `36` completed M5 bars; `prior_low` = min low over previous `36` completed M5 bars.
  - **LONG**: Bar `t-2` closed `> prior_low`, Bar `t-1` swept `<= prior_low - 2.5 pips` and closed `<= prior_low`, Bar `t` closed bullish (`close > open`) back `> prior_low` with `(close - low) / (high - low) >= 0.5`, extreme = `min(low[t], low[t-1])`.
  - **SHORT**: Mirror (`high[t-1] >= prior_high + 2.5 pips`, close back `< prior_high`, `close < open`, `(high - close) / (high - low) >= 0.5`), extreme = `max(high[t], high[t-1])`.
- **Entry Window**: `12:30 IST` (`07:00 UTC`) up to `08:00 America/New_York` (`17:30 IST` US summer / `18:30 IST` US winter).
- **Orders, Sizing & Exits (`sweepbot/risk.py`, `sweepbot/engine/fills.py`)**:
  - Long entry fills at `bid + spread` (or full `spread_pips` ask model consistent with `build_order`: `entry = bid + spread` for LONG, `bid` for SHORT; long stop checked against bid `low`, short stop checked against `high + spread`).
  - Stop = `extreme - 1.0 pip` (LONG) or `extreme + 1.0 pip` (SHORT); filter out trades outside `11.0 <= stop_pips <= 25.0`.
  - Target = `3.5R`; `enable_breakeven = False`; hard time exit after `300` minutes (`M1` precision). Conservative tie-break: if SL and TP touch on the same M1 bar, count **STOP**.
  - Portfolio cap: **`1` trade/day** across the portfolio (`scalp_max_portfolio_trades_per_day = 1`), daily loss kill-switch `1.5%`, sequential shared compounding equity.

## 3. Realistic Cost & Prop-Firm Constraints
- **Broker Costs (Vantage Raw ECN)**: `$6.00/lot` round-turn commission (`$3/side`) + minimum `0.5` pip spread (also stress-test at `$8.00/lot + 0.8p` spread).
- **Walk-Forward Note**: `2024–2026-10-29` was used to select `3.5R / 300m` (`2025–2026` validation period reused). `Oct 30 – Dec 18, 2026` (`5` trades, `-3.72R`) is an additional unseen end-of-year slice; true multi-year holdout (`2018–2023`) is still required.
- **FundingPips Prop Limits**: `5%` max daily drawdown, `10%` max overall drawdown (`8%` Phase 1 / `5%` Phase 2 profit targets). Use `0.5%` risk/trade on prop accounts (`max_spread_pips = 2.0` Raw ECN or `2.5` Standard).
