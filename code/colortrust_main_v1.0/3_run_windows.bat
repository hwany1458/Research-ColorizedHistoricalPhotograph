@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist venv\Scripts\python.exe goto nosetup
venv\Scripts\python run_all.py main %*
goto end
:nosetup
echo Run 1_setup_windows.bat first.
:end
pause
