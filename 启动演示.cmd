@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m scripts.classroom
) else (
    python -m scripts.classroom
)
if errorlevel 1 pause
