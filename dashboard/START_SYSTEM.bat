@echo off
title ReviewLens - System Launcher
setlocal
set "APP=%~dp0app.py"
set "PROJECT=%~dp0.."
cd /D "%PROJECT%"

echo ============================================================
echo  ReviewLens - Customer Sentiment Command Center
echo ============================================================
echo.

rem --- Python: prefer this folder's virtual environment, else system Python ---
if exist "%PROJECT%\.venv\Scripts\python.exe" (
    set "PY=%PROJECT%\.venv\Scripts\python.exe"
) else (
    set "PY=python"
)
"%PY%" --version >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Install Python 3.10+ and run:
    echo   python -m pip install -r requirements.txt
    pause
    exit /b 1
)

rem --- MySQL: XAMPP location can be overridden with XAMPP_HOME ---
if "%XAMPP_HOME%"=="" set "XAMPP_HOME=C:\xampp"

echo Checking MySQL on port 3306 ...
netstat -ano | findstr ":3306" | findstr "LISTENING" >nul
if errorlevel 1 (
    if exist "%XAMPP_HOME%\mysql\bin\mysqld.exe" (
        echo Starting XAMPP MySQL from %XAMPP_HOME% ...
        start "" /min "%XAMPP_HOME%\mysql\bin\mysqld.exe" --defaults-file="%XAMPP_HOME%\mysql\bin\my.ini" --standalone
        timeout /t 6 /nobreak >nul
    ) else (
        echo MySQL does not appear to be running, and XAMPP was not found at:
        echo   %XAMPP_HOME%
        echo Start MySQL from the XAMPP Control Panel, or set XAMPP_HOME and retry.
        pause
        exit /b 1
    )
) else (
    echo MySQL is already running.
)

echo.
echo Preparing the reviewlens database ...
"%PY%" "%~dp0setup_database.py"
if errorlevel 1 (
    echo.
    echo Database setup failed. Check that MySQL is running and the credentials
    echo in db.py (or the REVIEWLENS_DB_* environment variables) are correct.
    pause
    exit /b 1
)

echo.
echo Starting the dashboard at http://localhost:8501 ...
echo Close this window to stop the dashboard.
echo.
"%PY%" -m streamlit run "%APP%"
