@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo [1/4] Checking Python...
call :find_python
if defined PYTHON_EXE goto :python_ok

echo Supported Python was not found.
where winget >nul 2>nul
if errorlevel 1 goto :python_install_manual

echo Installing Python 3.13 for the current user via WinGet...
winget install --id Python.Python.3.13 -e --source winget --scope user --accept-source-agreements --accept-package-agreements
if errorlevel 1 goto :python_install_failed
call :find_python
if not defined PYTHON_EXE goto :python_install_failed

goto :python_ok

:find_python
set "PYTHON_EXE="
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" set "PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
for %%V in (3.13 3.14 3.12 3.11) do (
    if not defined PYTHON_EXE for /f "delims=" %%P in ('py -%%V -c "import sys; print(sys.executable)" 2^>nul') do set "PYTHON_EXE=%%P"
)
if not defined PYTHON_EXE for /f "delims=" %%P in ('python -c "import sys; print(sys.executable) if (3, 11) ^<= sys.version_info[:2] ^< (3, 15) else sys.exit(1)" 2^>nul') do set "PYTHON_EXE=%%P"
exit /b 0

:python_ok
echo Using "%PYTHON_EXE%".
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
    echo [2/4] Creating virtual environment at "%VENV_DIR%"...
    "%PYTHON_EXE%" -m venv "%VENV_DIR%"
    if errorlevel 1 goto :failed
) else (
    echo [2/4] Virtual environment already exists at "%VENV_DIR%".
)

:venv_ready
echo [3/4] Updating package installer...
"%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :failed

echo [4/4] Installing application dependencies...
"%VENV_DIR%\Scripts\python.exe" -m pip install --only-binary=pyarrow -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo Installation completed. Run start_windows.bat
exit /b 0

:python_install_manual
echo.
echo WinGet is not available. Install Python 3.13 from:
echo https://www.python.org/downloads/windows/
echo Enable Add Python to PATH, then run this file again.
pause
exit /b 1

:python_install_failed
echo.
echo Automatic Python installation failed.
echo Install Python 3.13 from https://www.python.org/downloads/windows/
echo Then run this file again.
pause
exit /b 1

:failed
echo.
echo Installation failed. Review the error above.
echo If access was denied, move the project to Documents or Downloads.
pause
exit /b 1
