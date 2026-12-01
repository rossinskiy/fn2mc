@echo off
setlocal
cd /d "%~dp0"
if exist .venv\Scripts\python.exe if exist .cache\java\classes\Bridge.class goto run
call setup.bat || exit /b 1
:run
.venv\Scripts\python.exe -m fn2mc %*
