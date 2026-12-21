<#
.SYNOPSIS
    Build the pure C++20 smart_spritesheet.dll with MSVC (static CRT /MT) and
    install it into addons/smart_spritesheet/_smart_spritesheet_addon/bin/.
#>
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$NativeDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$AddonDir = Split-Path -Parent $NativeDir
$BinDir = Join-Path $AddonDir "_smart_spritesheet_addon\bin"
$BuildDir = Join-Path $NativeDir "build"

$vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path -LiteralPath $vswhere)) {
    throw "Visual Studio Installer (vswhere.exe) not found."
}
$vsPath = & $vswhere -latest -property installationPath
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path -LiteralPath $vcvars)) {
    throw "vcvars64.bat not found at $vcvars"
}

New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$cmd = "`"$vcvars`" && cl /nologo /std:c++20 /O2 /W4 /EHsc /MT /LD `"$NativeDir\smart_spritesheet.cpp`" /I`"$NativeDir`" /Fo`"$BuildDir\smart_spritesheet.obj`" /Fe`"$BinDir\smart_spritesheet.dll`""
cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) {
    throw "MSVC build failed with exit code $LASTEXITCODE"
}

Remove-Item -LiteralPath (Join-Path $BinDir "smart_spritesheet.lib") -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath (Join-Path $BinDir "smart_spritesheet.exp") -Force -ErrorAction SilentlyContinue
Write-Output "BUILT: $BinDir\smart_spritesheet.dll"
