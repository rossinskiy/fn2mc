@echo off
setlocal
cd /d "%~dp0"
if exist .venv\Scripts\python.exe goto install
where py >nul 2>&1
if not errorlevel 1 py -3.11 -m venv .venv
if exist .venv\Scripts\python.exe goto install
where uv >nul 2>&1
if errorlevel 1 (
  echo Install Python 3.11 or uv, then run setup.bat again.
  exit /b 1
)
uv venv --seed --python 3.11 .venv || exit /b 1
:install
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt || exit /b 1
.venv\Scripts\python.exe -m fn2mc.bootstrap || exit /b 1
echo Setup complete. Open fn2mc.bat.
