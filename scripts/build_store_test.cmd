@echo off
rem Research store for validate_dataset / validate_ideas_dataset / ml_ideas_dataset:
rem copies SiH5 trading days from the synced store, builds ideas features + seg labels
rem (config\features-forts-custom.toml) and exports the ML dataset (export_ml_dataset.py).
rem Requires scripts\sync.cmd to have produced %QR_ROOT%\store\raw_events\market=futures.
setlocal
if not defined QR_ROOT set "QR_ROOT=C:\QR_pipe"
if not defined QR_TEST_STORE set "QR_TEST_STORE=%QR_ROOT%\store_test"
set "REPO=%~dp0.."
set "QR=%REPO%\target\release\qr.exe"
set "PY=%REPO%\python\.venv\Scripts\python.exe"
if not exist "%QR%" (
  echo qr.exe not found at "%QR%". Build it first: cargo build --release
  exit /b 1
)
for %%D in (2025-01-22 2025-01-23) do (
  if not exist "%QR_ROOT%\store\raw_events\market=futures\date=%%D" (
    echo Missing "%QR_ROOT%\store\raw_events\market=futures\date=%%D". Run scripts\sync.cmd first.
    exit /b 1
  )
  robocopy "%QR_ROOT%\store\raw_events\market=futures\date=%%D" "%QR_TEST_STORE%\raw_events\market=futures\date=%%D" /E /NFL /NDL /NJH /NJS /NP >nul
  if errorlevel 8 exit /b 1
  echo features %%D
  "%QR%" features --store "%QR_TEST_STORE%" --market futures --date %%D --symbols SiH5 --main-session --profile "%REPO%\config\features-forts-custom.toml" --calendar "%QR_ROOT%\moex_schedule.json" --section-map "%REPO%\config\instruments-map.toml" || exit /b 1
)
"%PY%" "%REPO%\python\notebooks\_archive\examples\export_ml_dataset.py" || exit /b 1
echo store_test ready: "%QR_TEST_STORE%"
