@echo off
chcp 65001 >nul
rem ===========================================================================
rem  bilingual_rag - 允许局域网访问（Windows 防火墙入站规则）
rem
rem  * 需要管理员权限：双击后若弹出 UAC 请点“是”
rem  * 默认放行 TCP 8000；可用参数指定端口，例如：允许局域网访问.cmd 8010
rem  * 只影响本机防火墙；服务本身需把 api.host 设为 0.0.0.0
rem ===========================================================================
setlocal
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8000"

net session >nul 2>&1
if not "%errorlevel%"=="0" (
  echo 正在申请管理员权限...
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -ArgumentList '%PORT%' -Verb RunAs"
  exit /b
)

netsh advfirewall firewall delete rule name="bilingual_rag TCP %PORT%" >nul 2>&1
netsh advfirewall firewall add rule name="bilingual_rag TCP %PORT%" dir=in action=allow protocol=TCP localport=%PORT% >nul
if not "%errorlevel%"=="0" (
  echo [错误] 添加防火墙规则失败（请确认以管理员身份运行）。
  pause
  exit /b 1
)

echo.
echo [完成] 已放行入站 TCP %PORT%。
echo        局域网内其他设备访问： http://本机IP:%PORT%/ui
echo        查看本机 IP：在 cmd 执行 ipconfig，取 IPv4 地址。
echo.
pause
