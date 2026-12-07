@echo off
rem ===========================================================================
rem  bilingual_rag launcher (Windows)
rem
rem  Always runs the project virtual environment, so it works no matter which
rem  Python version is first on PATH (the system Python 3.15 cannot install
rem  chromadb / onnxruntime).
rem
rem  Usage:
rem      run.cmd index
rem      run.cmd ask "question"
rem      run.cmd serve
rem      run.cmd --help
rem ===========================================================================
setlocal

set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"

if exist "%PY%" goto run

echo [bilingual_rag] .venv not found, falling back to "python" on PATH.
echo If it fails, create the environment first:
echo     python -m venv .venv
echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
set "PY=python"

:run
set "PYTHONUTF8=1"
set "PYTHONPATH=%ROOT%"
"%PY%" -m bilingual_rag.cli %*
exit /b %ERRORLEVEL%
