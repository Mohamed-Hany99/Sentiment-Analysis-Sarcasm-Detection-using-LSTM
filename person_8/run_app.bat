@echo off
REM Person 8 ECG app - one-click local run (Windows)
REM Double-click this file. First run installs dependencies (takes a while,
REM PyTorch is large); later runs start immediately.
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo Python is not installed or not on PATH.
  echo Install Python 3.11+ from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during setup, then run this again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv .venv
  echo Installing dependencies - first run only, please wait...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

echo Starting the ECG app - your browser will open automatically.
echo Keep this window open while using the app. Close it to stop.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
