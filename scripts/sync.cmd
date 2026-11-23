@echo off
setlocal
set "ROOT=C:\QR_pipe"
if not exist "%ROOT%\logs" mkdir "%ROOT%\logs"
if errorlevel 1 exit /b 1
for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss_fff"') do set "STAMP=%%I"
if not defined STAMP exit /b 1
set "LOG=%ROOT%\logs\sync_%STAMP%.log"
set "QR=%ROOT%\target\release\qr.exe"
if not exist "%QR%" set "QR=%ROOT%\qr.exe"
echo Logging to "%LOG%"
"%QR%" sync --raw "%ROOT%\raw" --store "%ROOT%\store" --calendar "%ROOT%\moex_schedule.json" --section-map "%ROOT%\config\instruments-map.toml" %* > "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
type "%LOG%"
exit /b %RC%
