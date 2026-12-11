@echo off
chcp 65001 >nul
rem ===========================================================================
rem  bilingual_rag - 中英双语 RAG 一键启动（双击运行）
rem
rem  * 自动使用项目自带的 .venv，不受系统 Python 版本影响
rem  * 启动后在浏览器打开 http://127.0.0.1:8000/ui
rem  * 需要换端口：右键编辑本文件，把 set "PORT=8000" 改成其它端口
rem  * 关闭本窗口或按 Ctrl+C 即停止服务
rem ===========================================================================
setlocal
cd /d "%~dp0"
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8000"

title bilingual_rag 服务 - 端口 %PORT%
echo ============================================================
echo   bilingual_rag 中英双语 RAG 服务
echo   本机地址 / URL : http://127.0.0.1:%PORT%/ui
echo   局域网 / LAN   : http://^<本机IP^>:%PORT%/ui ipconfig 查看 IPv4
echo   停止服务       : 关闭本窗口或按 Ctrl+C
echo ------------------------------------------------------------
echo   局域网无法访问时：以管理员身份运行「允许局域网访问.cmd」
echo ============================================================
echo.

set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto run

echo [错误] 未找到虚拟环境 .venv，请先在项目目录执行：
echo     python -m venv .venv
echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
pause
exit /b 1

:run
set "PYTHONUTF8=1"
set "PYTHONPATH=%~dp0"
if "%BRAG_NO_BROWSER%"=="1" goto serve
start "bilingual_rag browser" /min cmd /c "timeout /t 12 /nobreak >nul && start http://127.0.0.1:%PORT%/ui"

:serve
"%PY%" -m bilingual_rag.cli serve --port %PORT%
set "CODE=%ERRORLEVEL%"
echo.
if not "%CODE%"=="0" echo [提示] 服务异常退出（代码 %CODE%）。若提示端口被占用，请换一个端口：
if not "%CODE%"=="0" echo        例如在命令行执行: 启动服务.cmd 8010
if not "%CODE%"=="0" echo.
pause
exit /b %CODE%
