@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" predict_gui.py
) else (
    python predict_gui.py
)
pause
