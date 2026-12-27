@echo off
rem Double-click: an interactive console for the arm (main.py --vlm, skill vlm-sort).
rem Type an instruction and press Enter, it is carried out; an empty line ends the run.
rem Ctrl+C stops the arm and turns the pump off. Arguments are passed on, e.g.  console.cmd --look
rem PY = python of the media-cog environment; set it before starting if it lives elsewhere.
setlocal
cd /d "%~dp0"
title robotic arm console
if not defined PY if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
if exist "models\hf\hub" (
    set "HF_HOME=%CD%\models\hf"
    set "HF_HUB_CACHE=%CD%\models\hf\hub"
    set "HUGGINGFACE_HUB_CACHE=%CD%\models\hf\hub"
    set "TORCH_HOME=%CD%\models\torch"
    set "XDG_CACHE_HOME=%CD%\models\cache"
    set "HF_HUB_OFFLINE=1"
    if exist "models\tmp" set "TEMP=%CD%\models\tmp"
    if exist "models\tmp" set "TMP=%CD%\models\tmp"
)
set "PYTHONUTF8=1"
if not defined PY set "PY=D:\miniconda3\envs\media-cog\python.exe"
set "ARGS=--vlm"
rem The default empty-board photo (data/captures/empty_board.jpg) is from 12-13; this one matches the board now.
set "EMPTY=runs\2026-12-17\ledcal_20261217_043519\reference.jpg"
if exist "%EMPTY%" (
    "%PY%" -c "from team.config import load_local; raise SystemExit(int(bool(load_local().get('bench',{}).get('calibration'))))"
    if not errorlevel 1 set "ARGS=%ARGS% --empty %EMPTY%"
)

:again
"%PY%" main.py %ARGS% %*
echo.
choice /c YN /m "Start again"
if errorlevel 2 goto :eof
goto again
