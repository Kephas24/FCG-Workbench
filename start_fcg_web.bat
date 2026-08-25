@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Python virtual environment not found.
    echo Create it first with: python -m venv .venv
    echo Then install: .venv\Scripts\python -m pip install -r requirements-fcg.txt
    pause
    exit /b 1
)

".venv\Scripts\python.exe" "fcg_web.py"
if errorlevel 1 pause
