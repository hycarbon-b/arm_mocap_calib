@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul 2>&1

title ARM MoCap Auto-Calibration Console
cd /d "%~dp0"

echo ============================================================
echo   ARM Multi-Camera Optical MoCap Calibration Console
echo   Windows Portable Launcher
echo ============================================================
echo.

:: Locate Python 3
set "PY_CMD="
where py >nul 2>&1 && (
    py -3 --version >nul 2>&1 && set "PY_CMD=py -3"
)
if not defined PY_CMD (
    where python >nul 2>&1 && (
        python --version >nul 2>&1 && set "PY_CMD=python"
    )
)
if not defined PY_CMD (
    echo [ERROR] Python 3.9+ was not found in PATH.
    echo Please install Python 3 from https://www.python.org/downloads/windows/
    echo ^(Check "Add python.exe to PATH" during installation.^)
    echo.
    pause
    exit /b 1
)

:: Bootstrap local .venv on first run
if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Creating isolated virtual environment ^(.venv^)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [2/2] Installing dependencies ^(FastAPI, OpenCV, SciPy^)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip -q
    ".venv\Scripts\pip.exe" install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
)

set "MODE=%~1"
if "%MODE%"=="" set "MODE=virtual"
set "PORT=%~2"
if "%PORT%"=="" set "PORT=8000"

echo Starting Web Console in %MODE% mode at http://127.0.0.1:%PORT% ...
echo Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" run_app.py --mode %MODE% --port %PORT% --open
pause
