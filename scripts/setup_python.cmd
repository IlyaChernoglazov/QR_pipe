@echo off
rem Python research environment + Jupyter kernel + MOEX calendar.
rem Requires the Python launcher with Python 3.12 x64 (py -3.12).
setlocal
if not defined QR_ROOT set "QR_ROOT=C:\QR_pipe"
set "REPO=%~dp0.."
cd /d "%REPO%\python" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || exit /b 1
)
set "PY=%REPO%\python\.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip || exit /b 1
"%PY%" -m pip install -e ".[research,dev]" || exit /b 1
"%PY%" -m ipykernel install --user --name qr_pipe --display-name "qr_pipe (Python 3.12)" || exit /b 1
if not exist "%QR_ROOT%\moex_schedule.json" (
  echo Restoring calendar to "%QR_ROOT%\moex_schedule.json" from tests\fixtures
  "%PY%" -c "import gzip,shutil,sys; shutil.copyfileobj(gzip.open(sys.argv[1]), open(sys.argv[2],'wb'))" "%REPO%\tests\fixtures\moex_schedule.json.gz" "%QR_ROOT%\moex_schedule.json" || exit /b 1
)
"%PY%" -c "import qr_pipe, polars, pandas, catboost, sklearn, matplotlib; print('python env OK')" || exit /b 1
