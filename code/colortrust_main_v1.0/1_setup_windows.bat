@echo off
rem Windows 11 (RTX 4080): PyTorch 2.5.1 with CUDA 12.4. Makes the venv folder only; nothing else on the PC changes.
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
if exist venv\Scripts\python.exe goto install
set PY=
for %%V in (3.10 3.11 3.12) do if not defined PY py -%%V -c "import sys" >nul 2>nul && set PY=%%V
if not defined PY goto nopython
echo Using Python %PY%
py -%PY% -m venv venv
if errorlevel 1 goto fail
:install
venv\Scripts\python -m pip install -q --upgrade pip
venv\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 goto fail
venv\Scripts\python -m pip install -r env\requirements.txt
if errorlevel 1 goto fail
venv\Scripts\python env\check.py
goto end
:nopython
echo Python 3.10, 3.11 or 3.12 was not found. Install Python 3.10 (64-bit) from
echo https://www.python.org/downloads/windows/ and run this file again.
goto end
:fail
echo SETUP FAILED. Copy the messages above and send them to Claude.
:end
pause
