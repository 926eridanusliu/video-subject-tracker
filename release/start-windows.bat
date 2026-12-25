@echo off
setlocal
cd /d "%~dp0"

py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
if not errorlevel 1 (
  set "PYTHON=py -3"
) else (
  python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
  if errorlevel 1 (
    echo Please install Python 3.11 or later, then run this file again.
    pause
    exit /b 1
  )
  set "PYTHON=python"
)

if not exist ".venv\Scripts\python.exe" %PYTHON% -m venv .venv
if errorlevel 1 goto :error
if not exist ".venv\.dependencies-ready" (
  echo Installing PyTorch and other dependencies. The first run may take a while.
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto :error
  echo ready>".venv\.dependencies-ready"
)

echo Starting the local server in a separate window.
start "Video Tracker Server" cmd /k run-server.bat
timeout /t 3 /nobreak >nul
start "" "http://127.0.0.1:8765/"
echo Keep the server window open while using the tool. Close it to stop.
pause
exit /b 0

:error
echo Setup failed. See the error above.
pause
exit /b 1
