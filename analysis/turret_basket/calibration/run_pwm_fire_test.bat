@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0\..\..\.."

set PYTHONDONTWRITEBYTECODE=1

if not exist "venv\Scripts\python.exe" (
    echo [HATA] Sanal ortam bulunamadi: venv\Scripts\python.exe
    echo        Once 'setup_env.bat' betigini calistirin.
    if not defined CI pause
    exit /b 1
)

venv\Scripts\python.exe analysis\turret_basket\calibration\pwm_fire_test.py --log-csv analysis\turret_basket\calibration\shots.csv %*
set EXIT_CODE=%ERRORLEVEL%

if not "%EXIT_CODE%"=="0" (
    if not defined CI pause
)
endlocal & exit /b %EXIT_CODE%
