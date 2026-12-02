@echo off
chcp 65001 >nul
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"
echo ========================================================
echo   TURRET FCS - C270 CANLI EKRANLI VERI TOPLAYICI
echo ========================================================
echo.
if exist "..\..\venv\Scripts\python.exe" (
    "..\..\venv\Scripts\python.exe" -B capture_dataset.py
) else if exist "..\venv\Scripts\python.exe" (
    "..\venv\Scripts\python.exe" -B capture_dataset.py
) else if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" -B capture_dataset.py
) else (
    python -B capture_dataset.py
)
if not defined CI pause
