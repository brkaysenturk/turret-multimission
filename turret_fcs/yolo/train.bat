@echo off
chcp 65001 >nul
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"

set "PY_CMD=python"
if exist "..\..\venv\Scripts\python.exe" (
    set "PY_CMD=..\..\venv\Scripts\python.exe"
) else if exist "..\venv\Scripts\python.exe" (
    set "PY_CMD=..\venv\Scripts\python.exe"
) else if exist "venv\Scripts\python.exe" (
    set "PY_CMD=venv\Scripts\python.exe"
)

echo [BILGI] Veri setleri birlestiriliyor (merge_datasets.py)...
"%PY_CMD%" -B merge_datasets.py
if errorlevel 1 (
    echo [HATA] merge_datasets.py basarisiz!
    if not defined CI pause
    exit /b 1
)

echo.
echo [BILGI] Birlestirilmis veri seti ile egitim baslatiliyor (train.py)...
"%PY_CMD%" -B train.py
if errorlevel 1 (
    echo [HATA] train.py basarisiz!
    if not defined CI pause
    exit /b 1
)

echo.
echo [TAMAMLANDI] Egitim bitti!
if not defined CI pause
