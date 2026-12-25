@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set "VPY="
for %%P in ("..\colortrust_main_v1.0" "..\colortrust_main_v1.0\colortrust_main_v1.0" "..\..\colortrust_main_v1.0" "..\..\colortrust_main_v1.0\colortrust_main_v1.0") do if not defined VPY if exist "%%~fP\venv\Scripts\python.exe" set "VPY=%%~fP\venv\Scripts\python.exe"
if not defined VPY goto nomain
echo Python: "%VPY%"
if exist ortlib\onnxruntime\__init__.py goto run
"%VPY%" -m pip install --no-deps --target ortlib onnxruntime-directml==1.20.1
if errorlevel 1 goto fail
:run
"%VPY%" run_extra.py %*
goto end
:nomain
echo The main study folder colortrust_main_v1.0 with its venv folder was not found.
echo Put this folder beside colortrust_main_v1.0 and run this file again.
goto end
:fail
echo INSTALL FAILED. Copy the messages above and send them to Claude.
:end
pause
