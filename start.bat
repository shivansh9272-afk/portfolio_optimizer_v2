@echo off
REM Wealthly launcher for Windows.
REM First run: creates a virtual environment in .venv and installs the requirements
REM (PyTorch is the big one - allow a few minutes). Then it starts the app and
REM opens http://localhost:8000 in your browser. Press Ctrl+C in this window to stop.
REM Extra arguments are passed through, e.g.:  start.bat --synthetic   or   start.bat --port 8080
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv ...
    py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo Could not create a virtual environment. Is Python 3.11 or newer installed and on PATH?
    pause
    exit /b 1
)
if not exist ".venv\Scripts\installed.ok" (
    echo Installing requirements - the first time this downloads PyTorch and takes a few minutes ...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Installing requirements failed - see the messages above, fix the problem and run start.bat again.
        pause
        exit /b 1
    )
    echo ok> ".venv\Scripts\installed.ok"
)
".venv\Scripts\python.exe" run.py %*
pause
