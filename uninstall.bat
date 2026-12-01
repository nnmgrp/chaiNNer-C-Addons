@echo off
setlocal
set "TARGET=%~1"
if "%TARGET%"=="" (
    set /p "TARGET=Path to portable Rift73 chaiNNer-C folder to clean: "
)
if "%TARGET%"=="" (
    echo No target folder specified.
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Target "%TARGET%" -Uninstall
exit /b %ERRORLEVEL%
