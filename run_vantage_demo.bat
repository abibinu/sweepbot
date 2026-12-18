@echo off
setlocal
title SweepBot - Vantage Demo (1%% Risk)

cd /d "%~dp0"
if not exist "sweepbot\cli.py" (
    if exist "C:\Users\Administrator\Desktop\sweepbot\sweepbot\cli.py" (
        cd /d "C:\Users\Administrator\Desktop\sweepbot"
    )
)

set "PY=python"
if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
)

echo Working directory: %CD%
echo Python: %PY%
echo Starting SweepBot [Vantage Demo / M5 Scalping / EURUSD,USDJPY / 1.0%% Risk]...
echo.

"%PY%" -m sweepbot.cli live --mode live --strategy scalping --symbol EURUSD,USDJPY --risk-pct 1.0

echo.
echo SweepBot exited with code %ERRORLEVEL%.
pause
