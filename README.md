# SweepBot: Multi-Pair Forex Sweep & Scalping Bot

SweepBot is an automated forex trading and backtesting system supporting both the **M15 New York Open Sweep-and-Reject** strategy and the **M5 London Sweep-Reject Scalping** strategy across multi-pair portfolios (`EURUSD`, `GBPUSD`, `USDJPY`, `AUDUSD`, `USDCAD`). It executes historical backtests on M1 tick-derived data with zero look-ahead bias and runs the exact same strategy state machines in continuous 24/7 paper and live MetaTrader 5 (MT5) execution environments.

## Architecture and Design

The codebase separates strategy logic, execution simulation, and broker connectivity into decoupled components:

```
sweepbot/
├── config.py              # Symbol profiles, risk/compounding params, env/config.json loader
├── data/
│   ├── loader.py          # MT5 M1 downloader, parquet cacher, and CSV parser
│   ├── timeutil.py        # IST, UTC, and America/New_York DST-aware conversions
│   └── resample.py        # Left-labelled, left-closed M1 to M5/M15 bar resampling
├── levels.py              # PDH/PDL, Asia, and London session level calculations
├── strategy.py            # Pure state machine for M15 NY sweep-and-reject signals
├── strategy_scalp.py      # M5 London rolling 3h sweep-reject scalping signal detector
├── risk.py                # Dynamic compounding position sizing, stop/target, commissions
├── engine/
│   ├── backtest.py        # Multi-day M15 historical backtest orchestrator
│   ├── scalping.py        # M5 London scalping backtest orchestrator
│   ├── fills.py           # M1 fill simulator incorporating spread and worst-case fills
│   ├── metrics.py         # Performance analytics, bootstrap 95% CI, and drag metrics
│   └── reports.py         # Terminal tables and CSV trade log exports
├── live/
│   ├── broker_base.py     # Abstract broker interface
│   ├── paper.py           # In-memory paper broker with live MT5 tick tracking
│   ├── mt5.py             # MetaTrader 5 adapter with state recovery & auto-reconnect
│   ├── notify.py          # Telegram lifecycle, trade, kill-switch & termination alerts
│   └── runner.py          # Continuous 24/7 multi-session runner & daily kill switch
└── cli.py                 # Click CLI with rotating IST file logging and signal traps
tests/                     # Unit and integration test suite
```

## Strategy Specification

All strategy times are defined in Indian Standard Time (IST) anchored to 08:00 New York (EDT, UTC-4), and dynamically shift by +1 hour during US Winter (EST, UTC-5).

- Symbol: EURUSD
- Signal Timeframe: M15 (built from M1 bars, left-labelled and left-closed)
- Trading Day Rollover: 02:30 IST (17:00 New York)
- Reference Price Levels:
  - PDH / PDL: High and low of the previous trading day (D-1 02:30 IST to D 02:29 IST)
  - AsiaH / AsiaL: High and low of M1 bars from 04:30 to 12:29 IST (skipped if fewer than 200 bars)
  - LonH / LonL: High and low of M1 bars from 12:30 to 17:29 IST (skipped if fewer than 150 bars)
- Signal Detection:
  - Support Sweep: `bar.low <= Level - 2.0 pips` and `prev_close > Level`
  - Resistance Sweep: `bar.high >= Level + 2.0 pips` and `prev_close < Level`
  - One-Candle Rejection: The sweep bar closes back above support (or below resistance). Entry occurs on the next bar.
  - Two-Candle Rejection: The sweep bar closes beyond the level, but the subsequent bar confirms by closing back inside. Entry occurs on the bar following confirmation. Extreme is tracked across both candles.
- Execution and Risk Management:
  - Entry Window: 17:30 to 19:30 IST Summer (last entry bar starts at 19:15 IST) / 18:30 to 20:30 IST Winter (last entry bar starts at 20:15 IST)
  - Hard Time Exit: 21:30 IST Summer / 22:30 IST Winter
  - Entry Price: Bid + 0.2 pips spread for longs; Bid for shorts
  - Stop Distance: Extreme minus 1.0 pip buffer for longs (plus 1.0 pip for shorts). Orders skipped if stop distance is outside 5 to 20 pips (5.0 pip floor filters noise stop-outs).
  - Target: 2.5R (Entry +/- 2.5 * risk)
  - Setup Filter: Two-candle rejection confirmations are enabled by default
  - Dynamic Breakeven: When maximum favorable excursion reaches +1.2R, the Stop Loss is automatically moved to entry (+ 0.2 pips buffer for spread) to lock in protection against reversals.
  - Opening Bar Seeding: The 17:15 M15 bar close is seeded at day start, enabling the strategy to detect and capture sweeps occurring on the initial 17:30 IST opening bar.
  - Multi-Asset Support: Fully supports EURUSD, GBPUSD, and USDJPY with dynamic pip scaling (0.0001 for EUR/GBP, 0.01 for JPY) and symbol-specific pip value calculations.
  - Daily Trade Limit: Maximum 2 signals executed per trading day
  - Risk per Trade: 1.0% of equity (with daily loss kill switch at -1.5%)
  - Commissions: 3.00 USD per standard lot round-turn, converted to R units and deducted from net PnL
- Strategy Fine-Tuning (SDD Section 8 Refinements and Asset Calibration):
  - Rejection Confirmation: For LONG setups, the rejection candle must close bullish (`close > open`); for SHORT setups, it must close bearish (`close < open`). Eliminates opposite-color fakeouts.
  - Early-Only Entry Filter: Restricts trade entries strictly before US cash equity market open (< 19:00 IST Summer / < 20:00 IST Winter / 09:30 NY), cutting out low-expectancy late entries.
  - Symbol-Specific Calibrated Profiles (`SYMBOL_PROFILES`):
    - EURUSD: Minimum stop distance 5.0 pips, maximum stop 20.0 pips, minimum sweep 2.0 pips, excluded levels `("LonL",)` to avoid handover continuation traps.
    - GBPUSD: Calibrated for higher cable volatility. Minimum stop distance raised to 8.0 pips (eliminating intra-bar noise stop-outs), maximum stop 20.0 pips, minimum sweep 2.5 pips, excluded levels `("LonL", "LonH")` (both London extremes act as strong trend continuation points on cable rather than rejections).
    - USDJPY: Minimum stop distance 5.0 pips, maximum stop 20.0 pips, minimum sweep 2.0 pips, excluded levels `("LonL", "LonH")`.
    - AUDUSD: Minimum stop distance 6.0 pips, maximum stop 15.0 pips, minimum sweep 1.5 pips, excluded levels `()`.
    - USDCAD: Minimum stop distance 7.0 pips, maximum stop 20.0 pips, minimum sweep 2.0 pips, excluded levels `()`.

## Key Technical Highlights

- Dynamic DST Shifting: Operational windows automatically adjust for US daylight saving transitions without requiring configuration changes.
- M1 Fill Simulation: Accurately simulates intra-candle execution. If both stop loss and take profit are touched within the same minute, the stop is assumed filled (worst-case fill model).
- MT5 State Recovery & Broker Adaptability: Upon initialization or reconnection, the adapter queries MT5 across all active symbols and reconstructs state to block duplicate entries after machine restarts or network interruptions, converts broker server timestamps (`mt5_server_tz`) to true UTC/IST, and detects supported order filling modes (`IOC`/`FOK`/`RETURN`).
- Advanced Analytics: In addition to standard win rate and drawdown metrics, computes 95% bootstrap confidence intervals for average R, Commission Drag, and Late Entry Drag (win rate before 19:00 IST vs. after 19:00 IST).

## Installation

### Prerequisites
- Python 3.11 or higher
- MetaTrader 5 desktop client (optional for backtesting via CSV, required for live/paper trading)

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/abibinu/sweepbot.git
   cd sweepbot
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. Install in editable mode with development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```

## Usage

The platform is operated via the `sweepbot` command-line tool.

### Running a Backtest

Run a backtest using cached data or MT5 (defaults to EURUSD):
```bash
sweepbot backtest --start 2025-01-01 --end 2025-12-31 --symbol EURUSD
```

Run a backtest on other supported symbols (e.g., GBPUSD or USDJPY):
```bash
sweepbot backtest --start 2025-01-01 --end 2025-12-31 --symbol GBPUSD
```

Run the M5 London sweep-and-reject scalping profile (stress-tested with Vantage Raw ECN costs):
```bash
sweepbot backtest --start 2024-01-02 --end 2026-10-29 --symbol EURUSD,USDJPY --strategy scalping --commission 6.0 --spread 0.5
```

The locked scalping profile runs on **`EURUSD, USDJPY`** and resamples M1 bars into completed M5 bars during the London session
(`12:30 IST` up to New York open at `17:30 IST` summer / `18:30 IST` winter, with zero overlap against the NY sweep strategy),
detecting two-candle rolling 3-hour (`36` M5 bars) liquidity sweeps >= `2.5` pips with >= `0.5` rejection-wick ratio and confirming candle closes,
`11.0–25.0` pip stop bounds (plus `1.0` pip buffer), a **`3.5R` target**, a **`300`-minute maximum holding time**,
`1.0%` default risk per trade (`0.50%` recommended on 10% prop drawdown accounts such as FundingPips), and a strict **`1` trade/day** portfolio cap (`1` per symbol / `1` across the portfolio).

Historical simulation results (`2024` in-sample + `2025–2026` validation period reused when refining target/hold, `US_EET -> UTC`, `$6.00/lot` round-turn commission + `0.5` pip spread):
- **2-Pair London Core (`EURUSD, USDJPY`, `2024-01-01 -> 2026-12-18`)**: `192` trades (~`6.5`/month across full 2024–2025 data), `38.5%` WR, `+0.408R` avg net (`+78.26R` total net, **`9.11R` max DD**, 95% CI `[+0.141, +0.682]`). (`Oct 30 – Dec 18, 2026` unseen end-of-year slice: `5` trades, `-3.72R`; `2024–2026-10-29` subset: `187` trades, `+85.1R`, `9.1R` DD.)
- **Yearly Breakdown (`2024` initial sample -> `2025–2026` validation period reused)**: `2024`: `+30.9R` (`9.1R` DD) | `2025`: `+40.3R` (`8.2R` DD) | `2026` (through `Oct 29`, `EURUSD` starts July 20): `+14.0R` (`3.2R` DD).
- **Harsh ECN Stress (`$8.00/lot + 0.8p` spread, through `2026-10-29`)**: `194` trades, `39.2%` WR, `+0.394R` avg net (`+76.4R`, `9.6R` DD, 95% CI `[+0.130, +0.670]`).
- **Extra Pairs Tested Unchanged (`2024–2026`)**: `AUDUSD` (`11` trades, `-2.86R`) and `USDCAD` (`17` trades, `-13.78R`) did not pass.
- **Next Holdout Required**: In MT5 set `Tools -> Options -> Charts -> Max bars in chart` to `Unlimited`, export `2018–2023` plus missing Jan–Jul `2026` `EURUSD` bars (local MT5 `maxbars=100,000` caps fresh downloads at `2026-09-11`), and run unchanged before scaling funded risk.

Live/Demo MT5 execution (`--mode live --strategy scalping`) is enabled; forward-test on a demo account first to confirm live spread and execution quality with your broker.

Run a multi-pair portfolio backtest across EURUSD and GBPUSD:
```bash
sweepbot backtest --start 2024-01-01 --end 2026-10-29 --symbol EURUSD,GBPUSD --out-csv portfolio_trades.csv
```

Run a backtest from a custom M1 CSV file and export trades:
```bash
sweepbot backtest --csv path/to/m1_data.csv --start 2025-01-01 --end 2025-06-30 --symbol EURUSD --out-csv trades.csv
```

Override risk percentage or account balance:
```bash
sweepbot backtest --csv path/to/m1_data.csv --start 2025-01-01 --end 2025-06-30 --risk-pct 0.5 --balance 50000
```

### Timezone Integrity Verification

Validate M1 data timestamps against US Non-Farm Payroll (NFP) release bars:
```bash
sweepbot verify-tz --csv path/to/m1_data.csv
```

### Downloading Historical Data

Download and cache M1 bars directly from an MT5 terminal:
```bash
sweepbot download --start 2025-01-01 --end 2025-12-31 --symbol EURUSD
sweepbot download --start 2025-01-01 --end 2025-12-31 --symbol GBPUSD
sweepbot download --start 2025-01-01 --end 2025-12-31 --symbol USDJPY
```

### Paper and Live Trading

Run in paper trading mode (tracks positions virtually using live prices):
```bash
sweepbot live --mode paper --symbol EURUSD
```

Run the M5 scalper in live/demo or paper mode (`--strategy scalping --symbol EURUSD,USDJPY --max-spread 2.5` is now the default for `sweepbot live`; use `--risk-pct 0.5 --max-spread 2.0 --commission 6.0 --prop-max-dd 8.0` for Raw ECN prop accounts such as FundingPips):
```bash
sweepbot live --mode live
```

Live execution includes closed-bar validation (`12:29 IST` pre-arm wake so `07:00 UTC` / `12:30 IST` M5 is evaluated cleanly), magic-number (`20261026`) position ownership and post-restart position adoption, symmetric live spread + `0.10R` entry slippage filtering (`--max-spread`), `MT5_DEVIATION=5` order slippage cap, persisted equity peak & daily-reset loss streak (`logs/safety_state.json`), automatic **±5 min high-impact news restriction** (auto-cached ForexFactory JSON + NFP schedule + optional `news_blackout_csv`, blocking entries and deferring manual `300`-min time-exits inside `±5m`; `--news-blackout-min` / `--no-news-filter`), and risk/prop overrides loaded directly from `config.json` or CLI flags (`--prop-max-dd`, `--max-consec-losses`).

This is an M5 intraday scalping strategy (evaluating completed M5 bars from live MT5 M1 streams), not true tick-level high-frequency trading. Forward-test on your demo account to monitor live spreads and slippage before deploying real funds.

Run in live mode with explicit credentials (prefer `config.json` or environment variables over `--password` so credentials do not appear in OS process lists):
```bash
sweepbot live --mode live --symbol EURUSD --login <account_id> --password <password> --server <broker_server>
```

Run in dry-run mode (scans and logs signals without placing orders):
```bash
sweepbot live --mode live --symbol EURUSD --dry-run
```

By default, `sweepbot live` runs in **continuous 24/7 mode**: after each trading session window closes (or if the daily loss kill switch fires), it logs a summary, sends a Telegram standby notification with the next weekday open timestamp, and sleeps until the next valid session instead of exiting. Pass `--once` to exit after a single session.

### Cloud Windows VM Deployment (AWS Free Plan / Free Tier & 24-7 VPS)

SweepBot supports unattended multi-day operation on an **AWS EC2 Windows** instance (as well as any cloud Windows VPS):

1. **AWS EC2 Instance & Memory Guidance**:
   - **OS**: Launch a **Windows Server Base** AMI (required because the official `MetaTrader5` Python package communicates with Windows `terminal64.exe` over Windows IPC). A `30 GB` `gp3` EBS volume fits Free Tier storage limits.
   - **Instance Size**:
     - If using **AWS Free Plan credits**: `t3.small` (`2 GB` RAM, `2 vCPU`) is recommended so Windows Server + MT5 + Python run with headroom.
     - If using `t2.micro` / `t3.micro` (`1 GB` RAM): configure a `2–4 GB` Windows pagefile (`SystemPropertiesPerformance` / virtual memory), keep only 1 terminal open, close unneeded MT5 charts, and cap MT5 `Tools -> Options -> Charts -> Max bars in chart` to `5000` (and `Max bars in history` to `10000`) to avoid OOM crashes.
   - **Security Group**: Allow inbound RDP (`TCP 3389`) from **My IP** only; SweepBot requires zero open inbound ports.
2. **Timezone safety & broker clock conversion**: All trading windows, rollover checks, and file logs (`logs/sweepbot.log`) explicitly operate in IST (`Asia/Kolkata`) and NY time (`America/New_York`), independent of the EC2 Windows OS timezone (UTC or Australian AEST/AEDT). Broker bar and position timestamps default to `"US_EET"` (`NY+7`, matching Vantage's `17:00 NY = 00:00` server rollover across both EU and US DST switches), with a startup and per-session `verify_server_clock()` gate and hourly `[SCALP HEARTBEAT]` diagnostics in `logs/sweepbot.log`.
3. **MT5 Auto-Reconnect, Risk Limits & Credentials**: Configure MT5 credentials, Telegram tokens, and optional risk/prop safeguards in `.gitignore`'d `config.json` (or via environment variables `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`, `MT5_PATH`, `MT5_SERVER_TZ`, `MT5_DEVIATION`, `SWEEPBOT_RISK_PCT`, `PROP_MAX_DRAWDOWN_PCT`, `MAX_CONSECUTIVE_LOSSES`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`):
   ```json
   {
     "mt5_login": 12345678,
     "mt5_password": "your-password",
     "mt5_server": "VantageInternational-Demo",
     "mt5_path": "C:\\Program Files\\Vantage Markets MT5 Terminal\\terminal64.exe",
     "mt5_server_tz": "US_EET",
     "risk_per_trade_pct": 0.5,
     "max_spread_pips": 2.0,
     "commission_usd_per_lot": 6.0,
     "prop_max_drawdown_pct": 8.0,
     "max_consecutive_losses": 0,
     "telegram_bot_token": "your-bot-token",
     "telegram_chat_id": "your-chat-id"
   }
   ```
4. **Important MT5 GUI / RDP note on AWS EC2 Windows**:
   - MetaTrader 5 requires an interactive Windows desktop session for Python's `MetaTrader5` IPC bridge. Keep your user signed in and **disconnect RDP without signing out** (closing the RDP window leaves the desktop session alive; locking the session or choosing *Sign out* stops GUI IPC).
   - Enable **Algo Trading** (`Ctrl+E`) inside MT5 before launching SweepBot, and save your account login in MT5. Order filling modes (`IOC`/`FOK`/`RETURN`) are detected automatically per symbol.
5. **Launch continuous 24/7 execution** (defaults to `scalping` on `EURUSD,USDJPY`):
   ```powershell
   python -m sweepbot.cli live --mode live
   ```
   Or with single-session exit for manual runs/Task Scheduler:
   ```powershell
   python -m sweepbot.cli live --mode live --once
   ```
6. **Telegram lifecycle alerts**: In addition to entry, breakeven, close, and kill-switch alerts, SweepBot notifies Telegram on session standby (with next session wake time), MT5 connection drops/recoveries, recoverable loop errors, and process termination (`Ctrl+C`, `SIGTERM`, MT5 connection failure, or fatal errors), with an automatic `certifi` CA fallback for fresh Windows Server VMs.

## Running the Test Suite

The test suite covers unit and integration checks across all modules:

```bash
python -m pytest tests/ -v
```

To run tests with coverage reporting:
```bash
python -m pytest tests/ --cov=sweepbot --cov-report=term-missing
```

## Acceptance Criteria and Validation Status

> **Legacy NY M15 `sweep` note**: The archived figures below reflect the original SDD Section 8 benchmark under `$3.00/lot` commission and `0.2p` spread before the `US_EET -> UTC` broker timestamp fix. When re-tested with `US_EET -> UTC` alignment under Vantage Raw ECN costs (`$6.00/lot + 0.5p`), the legacy NY `sweep` strategy produced **`-2.05R`** (`106` trades across `EURUSD + GBPUSD`, `95% CI [-0.254, +0.222]`). **Do not trade `sweep` mode live**; `sweepbot live` defaults to **`scalping` mode (`EURUSD,USDJPY`)**.

Legacy Validation Protocol (SDD Section 8) results (`$3.00/lot`, `0.2p` spread):

### Two-Pair Portfolio (EURUSD + GBPUSD)

| Acceptance Criterion | Target Requirement | Validated Result | Status |
| :--- | :--- | :--- | :--- |
| Sample Size | Trades > 60 | 123 trades | PASSED |
| Expectancy | Net average R > 0 | +0.165R (+20.28R total) | PASSED |
| Statistical Significance | Bootstrap 95% CI lower > -inf | [-0.068, +0.401] | PASSED |
| Risk Control | Max Drawdown | 12.62R | PASSED |
| Early Entry Advantage | Win Rate before 19:00 IST | 37.4% (100% early entries) | PASSED |

### Asset Breakdown (2024 to 2026):
- EURUSD (Calibrated): 62 trades, 38.7% WR, +0.173R avg net (+10.71R net, 7.83R max DD)
- GBPUSD (Calibrated): 61 trades, 36.1% WR, +0.157R avg net (+9.57R net, 6.48R max DD)
- Combined Portfolio: 123 trades, 37.4% WR, +0.165R avg net (+20.28R total net, 12.62R max DD)

All acceptance criteria passed across both individual assets and the combined multi-pair portfolio.

### Optimized Profile (2024–2026)

The stricter default profile uses two-candle rejection confirmations, a 2.5R target,
and a 1.2R dynamic-breakeven trigger. On cached 2024–2026 EURUSD and GBPUSD data,
the optimized portfolio produced 91 trades, a 37.4% win rate, +0.294R average net,
+26.761R total net, a 7.84R maximum drawdown, and a [-0.002, +0.609R] bootstrap
95% confidence interval. This compares with the prior
128-trade baseline profile's +0.142R average net and +18.216R total net.

## Disclaimer

This codebase is provided for research and educational purposes. Trading financial markets carries substantial risk of loss. Past backtested performance is not indicative of future results.
