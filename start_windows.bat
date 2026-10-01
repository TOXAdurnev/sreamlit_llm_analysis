@echo off
setlocal
cd /d "%~dp0"

set "VENV_DIR=%CD%\.venv"
if exist "%VENV_DIR%\Scripts\python.exe" goto :venv_found
set "VENV_DIR=%LOCALAPPDATA%\LLMTableAnalyzer\venv"
if exist "%VENV_DIR%\Scripts\python.exe" goto :venv_found

echo The environment is not installed. Starting installation...
call install_windows.bat
if errorlevel 1 exit /b 1
set "VENV_DIR=%CD%\.venv"
if exist "%VENV_DIR%\Scripts\python.exe" goto :venv_found
set "VENV_DIR=%LOCALAPPDATA%\LLMTableAnalyzer\venv"
if not exist "%VENV_DIR%\Scripts\python.exe" exit /b 1

:venv_found
"%VENV_DIR%\Scripts\python.exe" -c "import streamlit, pandas, openai" >nul 2>nul
if errorlevel 1 (
    echo Dependencies are missing or damaged. Starting installation...
    call install_windows.bat
    if errorlevel 1 exit /b 1
)

set "PROJECTS_DIR=%CD%\projects"
if not exist "%PROJECTS_DIR%" mkdir "%PROJECTS_DIR%" >nul 2>nul
if not exist "%PROJECTS_DIR%" goto :fallback_projects
copy /y nul "%PROJECTS_DIR%\.write-test" >nul 2>nul
if errorlevel 1 goto :fallback_projects
del "%PROJECTS_DIR%\.write-test" >nul 2>nul
goto :projects_ready

:fallback_projects
set "LLM_TABLE_PROJECTS_DIR=%LOCALAPPDATA%\LLMTableAnalyzer\projects"
if not exist "%LLM_TABLE_PROJECTS_DIR%" mkdir "%LLM_TABLE_PROJECTS_DIR%" >nul 2>nul

:projects_ready

echo Open http://127.0.0.1:8501 if the browser does not open automatically.
echo Press Ctrl+C in this window to stop the application.
"%VENV_DIR%\Scripts\python.exe" -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --server.headless=false
endlocal