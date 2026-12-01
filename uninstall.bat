@echo off
setlocal
set "TARGET=%~1"
if "%TARGET%"=="" (
    for /f "usebackq delims=" %%I in (`powershell.exe -NoProfile -STA -Command "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog; $d.Description = 'Select chaiNNer-C folder to remove addons from'; if ($d.ShowDialog() -eq 'OK') { $d.SelectedPath }"`) do set "TARGET=%%I"
)
if "%TARGET%"=="" (
    echo No target folder selected.
    exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Target "%TARGET%" -Uninstall
exit /b %ERRORLEVEL%
