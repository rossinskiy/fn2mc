@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  call setup.bat || exit /b 1
)
.venv\Scripts\python.exe -m fn2mc.gpu
