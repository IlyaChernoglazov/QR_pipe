@echo off
rem Incremental raw -> store conversion (raw events, reports, L3 books, features).
rem Data root (raw, store, logs, moex_schedule.json): %QR_ROOT%, default C:\QR_pipe.
rem Usage: scripts\sync.cmd --book --features 1s   (extra args go to qr sync)
setlocal
if not defined QR_ROOT set "QR_ROOT=C:\QR_pipe"
set "REPO=%~dp0.."
set "QR=%REPO%\target\release\qr.exe"
if not exist "%QR%" (
  echo qr.exe not found at "%QR%". Build it first: cargo build --release
  exit /b 1
)
if not exist "%QR_ROOT%\moex_schedule.json" (
  echo Calendar not found: "%QR_ROOT%\moex_schedule.json". Run scripts\setup_python.cmd first.
  exit /b 1
)
if not exist "%QR_ROOT%\logs" mkdir "%QR_ROOT%\logs"
if errorlevel 1 exit /b 1
for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss_fff"') do set "STAMP=%%I"
if not defined STAMP exit /b 1
set "LOG=%QR_ROOT%\logs\sync_%STAMP%.log"
echo Logging to "%LOG%"
"%QR%" sync --raw "%QR_ROOT%\raw" --store "%QR_ROOT%\store" --calendar "%QR_ROOT%\moex_schedule.json" --section-map "%REPO%\config\instruments-map.toml" %* > "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
type "%LOG%"
exit /b %RC%
