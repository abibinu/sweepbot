# SweepBot Optimization Context (for Claude Chat / Offline Research)

This folder (`data/exports/`) contains everything needed to reproduce SweepBot's M5 scalping backtests and run new walk-forward optimization experiments outside MT5 (e.g., in Claude Analysis / Jupyter / Python).

## 1. Files Included
- **UTC M1 Bar CSVs** (converted from Vantage `US_EET` (`NY+7`) broker timestamps into **true UTC**):
  - `EURUSD_M1_2024_UTC.csv`, `EURUSD_M1_2025_UTC.csv`, `EURUSD_M1_2026_UTC.csv`
  - `USDJPY_M1_2024_UTC.csv`, `USDJPY_M1_2025_UTC.csv`, `USDJPY_M1_2026_UTC.csv`
  - `GBPUSD_M1_2024_UTC.csv`, `GBPUSD_M1_2025_UTC.csv`, `GBPUSD_M1_2026_UTC.csv`
  - Columns: `timestamp` (ISO UTC), `open`, `high`, `low`, `close`, `tick_volume`, `spread` (MT5 points: e.g., `5` points = `0.5` pips on 5-digit EURUSD/GBPUSD and 3-digit USDJPY).
  - **Coverage Caveat**: `USDJPY` and `GBPUSD` span `2024-01-01 22:00 UTC -> 2026-10-29`. `EURUSD_M1_2026_UTC.csv` begins at **`2026-07-20 12:55 UTC`** (`2024` and `2025` `EURUSD` are full-year).
- **Reference Trade Exports** (`$6.00/lot` round-turn commission + `0.5` pip spread):
  - `trades_ref_11_EURUSD_USDJPY.csv` — Locked **`#11`** baseline (`187` trades, `46.5%` WR, `+47.85R` net, `8.10R` max DD).
  - `trades_ref_candB_3pairs.csv` — Prior 3-pair **`Candidate B`** baseline on continuous `2024–2026` data (`323` trades, `+62.51R` net, `20.24R` max DD).

Verify your backtester reproduces `trades_ref_11_EURUSD_USDJPY.csv` (`187` trades, `+47.85R`, `8.10R` max DD) before tuning new parameters.

## 2. Locked `#11` Strategy Rules (`sweepbot/strategy_scalp.py`, `sweepbot/config.py`)
- **Pairs**: `EURUSD`, `USDJPY` (`pip = 0.0001` for `EURUSD`/`GBPUSD`, `0.01` for `USDJPY`).
- **Bar Resampling**: Resample M1 into completed `5min` bars (`label='left', closed='left'`). Entry occurs at the open of the **next** M5 bar after the confirmation bar closes (zero look-ahead).
- **Rolling Levels & Signal (Two-Candle Sweep-and-Reject)**:
  - `prior_high` = max high over previous `36` completed M5 bars; `prior_low` = min low over previous `36` completed M5 bars.
  - **LONG**: Bar `t-2` closed `> prior_low`, Bar `t-1` swept `<= prior_low - 2.5 pips` and closed `<= prior_low`, Bar `t` closed bullish (`close > open`) back `> prior_low` with `(close - low) / (high - low) >= 0.5`, extreme = `min(low[t], low[t-1])`.
  - **SHORT**: Mirror (`high[t-1] >= prior_high + 2.5 pips`, close back `< prior_high`, `close < open`, `(high - close) / (high - low) >= 0.5`), extreme = `max(high[t], high[t-1])`.
- **Entry Window**: `12:30 IST` (`07:00 UTC`) up to `08:00 America/New_York` (`17:30 IST` US summer / `18:30 IST` US winter).
- **Orders, Sizing & Exits (`sweepbot/risk.py`, `sweepbot/engine/fills.py`)**:
  - Long entry fills at `bid + spread` (or full `spread_pips` ask model consistent with `build_order`: `entry = bid + spread` for LONG, `bid` for SHORT; long stop checked against bid `low`, short stop checked against `high + spread`).
  - Stop = `extreme - 1.0 pip` (LONG) or `extreme + 1.0 pip` (SHORT); filter out trades outside `11.0 <= stop_pips <= 25.0`.
  - Target = `2.5R`; `enable_breakeven = False`; hard time exit after `180` minutes (`M1` precision). Conservative tie-break: if SL and TP touch on the same M1 bar, count **STOP**.
  - Portfolio cap: **`1` trade/day** across the portfolio (`scalp_max_portfolio_trades_per_day = 1`), daily loss kill-switch `1.5%`, sequential shared compounding equity.

## 3. Realistic Cost & Prop-Firm Constraints
- **Broker Costs (Vantage Raw ECN)**: `$6.00/lot` round-turn commission (`$3/side`) + minimum `0.5` pip spread (also stress-test at `$8.00/lot + 0.8p` spread).
- **Walk-Forward Hygiene**: Screen/optimize strictly on **`2024` (In-Sample)** and validate blindly on **`2025` & `2026` (Out-of-Sample)**. Keep bootstrap 95% CI lower bound `> 0`.
- **FundingPips Prop Limits**: `5%` max daily drawdown, `10%` max overall drawdown (`8%` Phase 1 / `5%` Phase 2 profit targets). At `0.75%` risk/trade, `#11` yields `+41.5%` historical compounded return with `5.92%` max drawdown and ~`-0.8%` worst day (~`6.5` trades/month across `2024–2025`).
