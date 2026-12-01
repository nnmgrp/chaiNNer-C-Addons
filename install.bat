@echo off
setlocal
set "TARGET=%~1"
if "%TARGET%"=="" (
    start "" powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -STA -File "%~dp0manager.ps1"
    exit /b 0
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Target "%TARGET%" %2 %3 %4 %5 %6 %7 %8 %9
exit /b %ERRORLEVEL%
