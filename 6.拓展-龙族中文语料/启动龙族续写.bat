@echo off
chcp 65001 >nul
title Longzu LSTM Web App
cd /d "%~dp0"

set "PY=D:\DeepStudy\Anaconda\envs\torch_env\python.exe"

if not exist "%PY%" (
  echo.
  echo [ERROR] Python not found: %PY%
  echo         Please install Anaconda env "torch_env" first.
  echo.
  pause
  exit /b 1
)

"%PY%" -m src.launch
set "CODE=%ERRORLEVEL%"

echo.
"%PY%" -c "print('\u670d\u52a1\u5df2\u505c\u6b62\uff08\u9000\u51fa\u7801 %CODE%\uff09\uff0c\u53ef\u4ee5\u5173\u95ed\u672c\u7a97\u53e3\u4e86\u3002')"
pause >nul
