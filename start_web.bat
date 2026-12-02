@echo off
rem Double-click to start the web app and open it in the browser.
cd /d "%~dp0"
title Xenu Machine Guard

set "PY=python"
if exist "%USERPROFILE%\.venvs\xenu-pm\Scripts\python.exe" set "PY=%USERPROFILE%\.venvs\xenu-pm\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

netstat -ano | findstr /r /c:"127.0.0.1:5000 .*LISTENING" >nul && (
  echo The web app is already running.
  start "" http://localhost:5000
  timeout /t 3 >nul
  exit /b
)

echo Starting the web app. Keep this window open. Press Ctrl+C to stop.
start "" /b powershell -NoProfile -Command "for ($i = 0; $i -lt 60; $i++) { try { (New-Object Net.Sockets.TcpClient('127.0.0.1', 5000)).Close(); Start-Process 'http://localhost:5000'; break } catch { Start-Sleep 1 } }"
"%PY%" -m app.app
pause
