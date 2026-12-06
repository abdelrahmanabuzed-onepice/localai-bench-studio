@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PY_EXE="
set "PY_ARG="
if exist "C:\Program Files\Python312\python.exe" (
    set "PY_EXE=C:\Program Files\Python312\python.exe"
) else (
    py -3.12 --version >nul 2>nul
    if not errorlevel 1 (
        set "PY_EXE=py"
        set "PY_ARG=-3.12"
    ) else if exist "C:\Program Files\Python311\python.exe" (
        set "PY_EXE=C:\Program Files\Python311\python.exe"
    ) else (
        py -3.11 --version >nul 2>nul
        if not errorlevel 1 (
            set "PY_EXE=py"
            set "PY_ARG=-3.11"
        ) else (
            where py >nul 2>nul
            if not errorlevel 1 (
                set "PY_EXE=py"
                set "PY_ARG=-3"
            ) else (
                where python >nul 2>nul
                if not errorlevel 1 set "PY_EXE=python"
            )
        )
    )
)

if not defined PY_EXE (
    echo [ERROR] Python 3.11 or 3.12 was not found on this system.
    pause
    exit /b 1
)

if "%~1"=="" (
    echo ============================================================
    echo  LocalAI Bench Studio -- Web HUD (http://127.0.0.1:8765^)
    echo  CLI Help: START_LOCALAI_BENCH.bat --help
    echo ============================================================
    echo.
    "!PY_EXE!" !PY_ARG! -m localai_bench serve --host 127.0.0.1 --port 8765
    set "EC=!errorlevel!"
    if not "!EC!"=="0" pause
    exit /b !EC!
) else (
    "!PY_EXE!" !PY_ARG! -m localai_bench %*
    exit /b !errorlevel!
)
