@echo off
setlocal
set "TARGET=%~1"
if "%TARGET%"=="" (
    set /p "TARGET=Path to portable Rift73 chaiNNer-C folder: "
)
if "%TARGET%"=="" (
    echo No target folder specified.
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Target "%TARGET%"
exit /b %ERRORLEVEL%
