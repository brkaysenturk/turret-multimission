@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set PYTHONDONTWRITEBYTECODE=1

if not exist "venv\Scripts\python.exe" (
    echo [HATA] Sanal ortam bulunamadi: venv\Scripts\python.exe
    echo        Once 'setup_env.bat' betigini calistirin.
    if not defined CI pause
    exit /b 1
)

echo TURRET MULTI-MISSION PLATFORM // F1:FCS  F2:BASKET  F3:DART
venv\Scripts\python.exe mission_launcher.py %*
echo TURRET MULTI-MISSION PLATFORM // DEACTIVATED
endlocal
