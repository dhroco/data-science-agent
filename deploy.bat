@echo off
REM Script to deploy the agent (Windows)
REM This script activates the venv and runs deploy.py

setlocal

set SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%"

REM Check if venv exists
if not exist "venv\Scripts\activate.bat" (
    echo Virtual environment not found. Running setup...
    python setup_venv.py
    if errorlevel 1 (
        echo Setup failed. Please run setup_venv.py manually.
        exit /b 1
    )
)

REM Activate venv and run deploy.py
call venv\Scripts\activate.bat
python deployment\deploy.py %*

endlocal

