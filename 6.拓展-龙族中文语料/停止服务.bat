@echo off
chcp 65001 >nul
title Stop Longzu LSTM Web App
cd /d "%~dp0"

set "PY=D:\DeepStudy\Anaconda\envs\torch_env\python.exe"

if not exist "%PY%" (
  echo.
  echo [ERROR] Python not found: %PY%
  echo         Close the app window manually instead.
  echo.
  pause
  exit /b 1
)

"%PY%" -m src.stop
echo.
pause >nul
