@echo off
REM One-click launcher for people who just want to see it run.
REM Creates the virtual environment if missing, installs dependencies, starts
REM the server and opens the dashboard. Optional first argument = port.
setlocal
cd /d "%~dp0"

set "PORT=%~1"
if "%PORT%"=="" set "PORT=8090"

echo ============================================
echo  Intelligent Multi-Model Router
echo ============================================
echo.

where python >nul 2>&1
if errorlevel 1 (
  echo [X] Python was not found on this machine.
  echo.
  echo     Install Python 3.11 or newer from https://www.python.org/downloads/
  echo     IMPORTANT: tick "Add python.exe to PATH" during installation.
  echo.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating the virtual environment ^(first run only^)...
  python -m venv .venv
  if errorlevel 1 (
    echo [X] Could not create the virtual environment.
    pause
    exit /b 1
  )
) else (
  echo [1/3] Virtual environment already present.
)

echo [2/3] Installing dependencies...
".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo [X] Dependency install failed.
  echo     Behind a corporate proxy? See the troubleshooting section in SETUP.md
  pause
  exit /b 1
)

echo [3/3] Starting the server on port %PORT%...
echo.
echo     Dashboard: http://localhost:%PORT%/
echo     Keep this window open. Press Ctrl+C to stop.
echo.
start "" "http://localhost:%PORT%/"
".venv\Scripts\python.exe" -m router.cli serve --port %PORT%

echo.
echo Server stopped.
pause
