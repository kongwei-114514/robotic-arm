@echo off
rem Double-click: an interactive console for the arm (main.py --vlm, skill vlm-sort).
rem Type an instruction and press Enter, it is carried out; an empty line ends the run.
rem Ctrl+C stops the arm and turns the pump off. Arguments are passed on, e.g.  console.cmd --look
rem Use PY if set, then the project's virtual environment, then the active Python.
setlocal
cd /d "%~dp0"
title robotic arm console
if not defined PY if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
if not defined PY set "PY=python"

:again
"%PY%" -X utf8 main.py --vlm %*
echo.
choice /c YN /m "Start again"
if errorlevel 2 goto :eof
goto again
