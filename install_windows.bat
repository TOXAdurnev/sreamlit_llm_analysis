@echo off
setlocal
cd /d "%~dp0"

echo [1/3] Checking Python...
set "PYTHON_CMD=py -3"
%PYTHON_CMD% -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 goto :python_ok
set "PYTHON_CMD=python"
%PYTHON_CMD% -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if errorlevel 1 goto :python_missing

:python_ok
set "VENV_DIR=%CD%\.venv"
if exist "%VENV_DIR%\Scripts\python.exe" goto :venv_ready
if not exist "%VENV_DIR%" mkdir "%VENV_DIR%" >nul 2>nul
if not exist "%VENV_DIR%" goto :fallback_venv
copy /y nul "%VENV_DIR%\.write-test" >nul 2>nul
if errorlevel 1 goto :fallback_venv
del "%VENV_DIR%\.write-test" >nul 2>nul
goto :create_venv

:fallback_venv
set "VENV_DIR=%LOCALAPPDATA%\LLMTableAnalyzer\venv"
if not exist "%VENV_DIR%" mkdir "%VENV_DIR%" >nul 2>nul

:create_venv
if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [2/3] Creating virtual environment at "%VENV_DIR%"...
    %PYTHON_CMD% -m venv "%VENV_DIR%"
    if errorlevel 1 goto :failed
) else (
    echo [2/3] Virtual environment already exists at "%VENV_DIR%".
)

:venv_ready
echo [3/3] Installing dependencies...
"%VENV_DIR%\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo Installation completed. Run start_windows.bat
exit /b 0

:python_missing
echo.
echo Python 3.11 or newer was not found. Download it from:
echo https://www.python.org/downloads/
echo Enable Add Python to PATH during installation.
pause
exit /b 1

:failed
echo.
echo Installation failed. Review the error above.
echo If access was denied, move the project to Documents or Downloads.
pause
exit /b 1