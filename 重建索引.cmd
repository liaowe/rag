@echo off
chcp 65001 >nul
rem ===========================================================================
rem  bilingual_rag - 重建索引（双击运行）
rem
rem  * 重新解析 input/ 下的全部文档、重新分片/向量化，并显示统计结果
rem  * 扫描版 PDF 会自动走 OCR（需已安装 requirements-ocr.txt）
rem  * 关闭窗口即退出
rem ===========================================================================
setlocal
cd /d "%~dp0"

title bilingual_rag 重建索引
echo ============================================================
echo   bilingual_rag 重建索引
echo   资料目录 : %~dp0input
echo   向量库   : %~dp0data\chroma
echo   稍候，正在重新解析全部文档…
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
"%PY%" -m bilingual_rag.cli index --rebuild
set "CODE=%ERRORLEVEL%"
echo.
if not "%CODE%"=="0" goto failed

"%PY%" -m bilingual_rag.cli stats
echo.
echo ============================================================
echo   完成。可直接双击「启动服务.cmd」打开网页问答。
echo ============================================================
pause
exit /b 0

:failed
echo [错误] 索引失败（退出代码 %CODE%），请查看上面的日志。
if "%CODE%"=="1" echo        若提示缺少依赖，请执行: .venv\Scripts\python.exe -m pip install -r requirements.txt
pause
exit /b %CODE%
