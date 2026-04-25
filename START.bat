@echo off
title RainAI - Setup & Launch

echo.
echo  ============================================
echo    RainAI - Rain Prediction (ML + Frontend)
echo    Abdul Hanan ^& Muhammad Ali Azam
echo  ============================================
echo.

:: Navigate to backend folder
cd /d "%~dp0backend"

:: Step 1 — Install dependencies
echo [1/3] Installing Python dependencies...
pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo ERROR: pip install failed. Make sure Python is installed.
    pause
    exit /b 1
)
echo       Done.

:: Step 2 — Train models
echo.
echo [2/3] Training ML models on real historical data...
python download_and_train.py
if errorlevel 1 (
    echo ERROR: Training failed. Check download_and_train.py for details.
    pause
    exit /b 1
)
echo       Models trained and saved.

:: Step 3 — Launch Flask API in a new window
echo.
echo [3/3] Starting Flask API server...
start "RainAI Flask API" cmd /k "cd /d "%~dp0backend" && python app.py"

:: Wait for Flask to start
ping 127.0.0.1 -n 4 > nul

:: Open frontend in browser
echo.
echo Opening Dashboard in browser...
start "" "%~dp0frontend\index.html"

echo.
echo  ============================================
echo    RainAI is running!
echo    API:       http://127.0.0.1:5000
echo    Dashboard: frontend/index.html
echo  ============================================
echo.
exit /b 0
