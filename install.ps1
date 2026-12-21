<#
.SYNOPSIS
    Additive drop-in installer / uninstaller / compatibility checker for
    chaiNNer-C-Addons on top of Rift73/chaiNNer-C (v0.3.14+ portable or dev).

.DESCRIPTION
    Never modifies or overwrites any upstream Rift73 files.
    Runs pre-flight compatibility & collision checks before touching disk,
    writes a persistent log file, records managed paths in
    `<src>\_chainner_addons\installed_manifest.json`, and verifies upstream
    integrity after uninstall.
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Target,

    [string[]]$Addons = @(),

    [ValidateSet("copy", "junction")]
    [string]$Mode = "copy",

    [switch]$InstallPip,

    [switch]$DownloadBinaries,

    [ValidateSet("cuda12", "vulkan", "cpu")]
    [string]$SdCppBackend = "cuda12",

    [switch]$SmokeTest,

    [switch]$VerifyOnly,

    [switch]$CheckStatus,

    [string]$PythonExe,

    [string]$LogFile,

    [switch]$SkipSelfLog,

    [switch]$Uninstall,

    [string]$ManifestPath,

    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Ensure UTF-8 console output so parent GUI / redirected streams never garble text.
try {
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
} catch {
}

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if ([string]::IsNullOrWhiteSpace($ManifestPath)) {
    $ManifestPath = Join-Path $RepoRoot "addons.json"
}
$ManifestPath = (Resolve-Path -LiteralPath $ManifestPath).Path
if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
    throw "Manifest not found: $ManifestPath"
}
$PackManifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$Namespace = [string]$PackManifest.addons_namespace

if ([string]::IsNullOrWhiteSpace($LogFile)) {
    $defaultLogDir = Join-Path $env:LOCALAPPDATA "chaiNNer-C-Addons\logs"
    $LogFile = Join-Path $defaultLogDir "installer.log"
}

function Write-LogLine {
    param([string]$Message)
    Write-Host $Message
    if (-not $CheckStatus -and -not $SkipSelfLog -and -not [string]::IsNullOrWhiteSpace($LogFile)) {
        try {
            $dir = Split-Path -Parent $LogFile
            if (-not (Test-Path -LiteralPath $dir -PathType Container)) {
                New-Item -ItemType Directory -Force -Path $dir | Out-Null
            }
            $stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
            $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
            [System.IO.File]::AppendAllText($LogFile, "[$stamp] $Message`r`n", $utf8NoBom)
        } catch {
        }
    }
}

function Invoke-NativeQuietStderr {
    <#
    .SYNOPSIS
        Runs a native executable without PowerShell 5.1 throwing NativeCommandError
        on harmless stderr warnings when $ErrorActionPreference = "Stop".
    #>
    param(
        [string]$Exe,
        [string[]]$Arguments
    )
    $prevPref = $ErrorActionPreference
    $lines = New-Object System.Collections.Generic.List[string]
    $exitCode = 0
    try {
        $ErrorActionPreference = "Continue"
        & $Exe @Arguments 2>&1 | ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) {
                $lines.Add($_.Exception.Message)
            } else {
                $lines.Add([string]$_)
            }
        }
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevPref
    }
    return @{
        ExitCode = $exitCode
        Lines    = @($lines)
    }
}

function Write-Utf8NoBom {
    param(
        [string]$Path,
        [string]$Content
    )
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $utf8NoBom)
}

function Resolve-BackendLayout {
    param([string]$RootPath)

    if ([string]::IsNullOrWhiteSpace($RootPath)) {
        throw "Specify -Target <path-to-chaiNNer-C-folder>."
    }
    $resolved = (Resolve-Path -LiteralPath $RootPath).Path
    $candidates = @(
        @{ src = (Join-Path $resolved "resources\src"); kind = "portable"; root = $resolved },
        @{ src = (Join-Path $resolved "backend\src"); kind = "source"; root = $resolved },
        @{ src = $resolved; kind = "src"; root = $resolved }
    )
    foreach ($candidate in $candidates) {
        $pytorchDir = Join-Path $candidate.src "packages\chaiNNer_pytorch"
        if (Test-Path -LiteralPath $pytorchDir -PathType Container) {
            return $candidate
        }
    }
    throw (
        "Could not find chaiNNer-C backend under '$resolved'. " +
        "Expected 'resources\src\packages\chaiNNer_pytorch' (portable release) " +
        "or 'backend\src\packages\chaiNNer_pytorch' (source checkout)."
    )
}

function Find-EmbeddedPython {
    param(
        [string]$RootPath,
        [string]$OverrideExe
    )

    if (-not [string]::IsNullOrWhiteSpace($OverrideExe)) {
        if (Test-Path -LiteralPath $OverrideExe -PathType Leaf) {
            return (Resolve-Path -LiteralPath $OverrideExe).Path
        }
        throw "Specified -PythonExe does not exist: $OverrideExe"
    }

    $candidates = @(
        (Join-Path $RootPath "python\python\python.exe"),
        (Join-Path $RootPath "python\python.exe"),
        (Join-Path $RootPath ".venv\Scripts\python.exe")
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return $candidate
        }
    }
    return $null
}

function Get-CompatibilityReport {
    param(
        [hashtable]$LayoutInfo,
        [object[]]$ReadyAddonsList,
        [string]$InstalledManifestPath
    )

    $root = $LayoutInfo.root
    $src = $LayoutInfo.src
    $blockers = New-Object System.Collections.Generic.List[string]
    $warnings = New-Object System.Collections.Generic.List[string]

    # Detect UI / build flavor
    $hasNativeUi = (Test-Path -LiteralPath (Join-Path $root "resources\editor") -PathType Container) -or
                   (Test-Path -LiteralPath (Join-Path $root "release-files.txt") -PathType Leaf)
    $hasElectron = Test-Path -LiteralPath (Join-Path $root "chrome_100_percent.pak") -PathType Leaf
    $uiKind = if ($LayoutInfo.kind -eq "source") {
        "source"
    } elseif ($hasNativeUi -and -not $hasElectron) {
        "native (v0.3.14+)"
    } elseif ($hasElectron) {
        "electron (legacy <= v0.3.13)"
    } else {
        "unknown"
    }

    if ($hasElectron) {
        $warnings.Add("Обнаружена старая Electron-сборка (chrome_100_percent.pak). Аддоны рассчитаны на нативный Rift73 v0.3.14+.")
    }

    # Check if backend hooks expected by our addons exist (skip strict check on minimal synthetic test stubs without server.py)
    $serverPy = Join-Path $src "server.py"
    if (Test-Path -LiteralPath $serverPy -PathType Leaf) {
        $contracts = @(
            @{ rel = "api\api.py"; pattern = "def node_modules"; desc = "загрузчик модулей api.registry.node_modules()" },
            @{ rel = "packages\chaiNNer_pytorch\__init__.py"; pattern = "add_package"; desc = "регистрация пакета chaiNNer_pytorch" },
            @{ rel = "packages\chaiNNer_pytorch\settings.py"; pattern = "def get_settings"; desc = "настройки PyTorch (get_settings)" },
            @{ rel = "nodes\impl\tensorrt\cache.py"; pattern = "class SharedCache"; desc = "общий кэш SharedCache" },
            @{ rel = "nodes\impl\pytorch\resource_cache.py"; pattern = "def allow_model_reuse"; desc = "политика кэша allow_model_reuse" },
            @{ rel = "nodes\impl\pytorch\utils.py"; pattern = "def safe_cuda_cache_empty"; desc = "очистка VRAM safe_cuda_cache_empty" }
        )
        foreach ($c in $contracts) {
            $full = Join-Path $src $c.rel
            if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
                $blockers.Add("Отсутствует требуемый файл ядра chaiNNer-C: $($c.rel) ($($c.desc)).")
                continue
            }
            $content = Get-Content -LiteralPath $full -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
            if ($null -eq $content -or -not $content.Contains($c.pattern)) {
                $blockers.Add("Несовместимый API в $($c.rel): не найдено '$($c.pattern)' ($($c.desc)).")
            }
        }
    }

    # Detect fork / pre-existing custom node files
    $forkMarkers = @(
        @{ rel = "packages\chaiNNer_tensorrt\tensorrt\utility\build_fft_engine.py"; label = "Build FFT Engine (форк)" },
        @{ rel = "packages\chaiNNer_pytorch\pytorch\processing\upscale_image_kandinsky_sr.py"; label = "Kandinsky ImageSR (старый форк)" },
        @{ rel = "packages\chaiNNer_pytorch\pytorch\restoration\upscale_image_rfmsr.py"; label = "RFMSR 1.4B (форк)" }
    )
    $detectedForkItems = @()
    foreach ($m in $forkMarkers) {
        if (Test-Path -LiteralPath (Join-Path $src $m.rel) -PathType Leaf) {
            $detectedForkItems += $m.label
        }
    }
    if ($detectedForkItems.Count -gt 0) {
        $warnings.Add("Обнаружены файлы кастомного форка: $($detectedForkItems -join ', '). Возможны дубли нод.")
    }

    # Detect entrypoint collisions with unmanaged third-party files
    $managedPaths = @()
    if (Test-Path -LiteralPath $InstalledManifestPath -PathType Leaf) {
        try {
            $existing = Get-Content -LiteralPath $InstalledManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $managedPaths = @($existing.installed_paths)
        } catch {
        }
    }
    $allEntrypoints = New-Object System.Collections.Generic.List[object]
    foreach ($addon in $ReadyAddonsList) {
        if ($addon.PSObject.Properties["entrypoints"] -and $null -ne $addon.entrypoints) {
            foreach ($ep in @($addon.entrypoints)) {
                $allEntrypoints.Add($ep)
            }
        }
    }
    if ($PackManifest.PSObject.Properties["shared_libs"] -and $null -ne $PackManifest.shared_libs) {
        foreach ($lib in @($PackManifest.shared_libs)) {
            if ($lib.PSObject.Properties["entrypoints"]) {
                foreach ($ep in @($lib.entrypoints)) {
                    $allEntrypoints.Add($ep)
                }
            }
        }
    }
    foreach ($ep in $allEntrypoints) {
        $targetRel = [string]$ep.target
        $targetFull = Join-Path $src $targetRel
        if (Test-Path -LiteralPath $targetFull -PathType Leaf) {
            $normTarget = $targetRel.Replace("/", "\").ToLowerInvariant()
            $isManaged = $false
            foreach ($mp in $managedPaths) {
                if (([string]$mp).Replace("/", "\").ToLowerInvariant() -eq $normTarget) {
                    $isManaged = $true
                    break
                }
            }
            if (-not $isManaged) {
                $head = Get-Content -LiteralPath $targetFull -TotalCount 3 -Encoding UTF8 -ErrorAction SilentlyContinue
                if (-not (($head -join "`n").Contains("Drop-in entrypoint for Rift73/chaiNNer-C"))) {
                    $blockers.Add("Конфликт файла: '$targetRel' уже существует и не принадлежит chaiNNer-C-Addons. Установка отменена, чтобы не перезаписать чужой файл.")
                }
            }
        }
    }

    return [ordered]@{
        compatible      = ($blockers.Count -eq 0)
        ui_kind         = $uiKind
        is_custom_fork  = ($detectedForkItems.Count -gt 0)
        fork_items      = @($detectedForkItems)
        blockers        = @($blockers)
        warnings        = @($warnings)
    }
}

function Assert-SafeRemovalPath {
    param(
        [string]$SrcRoot,
        [string]$RelativePath
    )

    if ([string]::IsNullOrWhiteSpace($RelativePath)) {
        throw "Refusing to remove empty path."
    }
    $normRel = $RelativePath.Replace("/", "\").TrimStart("\")
    if ($normRel.Contains("..")) {
        throw "Refusing unsafe relative path with '..': $RelativePath"
    }

    $srcFull = (Resolve-Path -LiteralPath $SrcRoot).Path.TrimEnd("\")
    $candidateFull = [System.IO.Path]::GetFullPath((Join-Path $srcFull $normRel))
    if (-not $candidateFull.StartsWith("$srcFull\", [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove path outside backend src: $candidateFull"
    }

    # Never allow removing core upstream files.
    $protectedRel = @(
        "server.py",
        "api",
        "api\api.py",
        "nodes",
        "packages",
        "packages\chaiNNer_pytorch",
        "packages\chaiNNer_pytorch\__init__.py",
        "packages\chaiNNer_standard",
        "packages\chaiNNer_tensorrt"
    )
    foreach ($prot in $protectedRel) {
        if ($normRel.Equals($prot, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to remove protected upstream path: $normRel"
        }
    }

    # Must be either inside _chainner_addons\ or a managed entrypoint file.
    if ($normRel.StartsWith("$Namespace\", [System.StringComparison]::OrdinalIgnoreCase)) {
        return $candidateFull
    }
    if (Test-Path -LiteralPath $candidateFull -PathType Leaf) {
        $head = Get-Content -LiteralPath $candidateFull -TotalCount 5 -Encoding UTF8 -ErrorAction SilentlyContinue
        if (($head -join "`n").Contains("Drop-in entrypoint for Rift73/chaiNNer-C")) {
            return $candidateFull
        }
        throw "Refusing to delete '$normRel': file does not contain chaiNNer-C-Addons entrypoint marker."
    }
    return $candidateFull
}

function Remove-InstalledPath {
    param([string]$PathToRemove)

    if (-not (Test-Path -LiteralPath $PathToRemove)) {
        return
    }
    if ($DryRun) {
        Write-LogLine "[DRY-RUN] Remove: $PathToRemove"
        return
    }
    $item = Get-Item -LiteralPath $PathToRemove -Force
    if ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
        [System.IO.Directory]::Delete($PathToRemove)
    } elseif ($item.PSIsContainer) {
        Remove-Item -LiteralPath $PathToRemove -Recurse -Force
    } else {
        Remove-Item -LiteralPath $PathToRemove -Force
    }
    Write-LogLine "[REMOVED] $PathToRemove"
}

function Copy-CleanPythonTree {
    param(
        [string]$SourceDir,
        [string]$DestDir
    )

    if ($DryRun) {
        Write-LogLine "[DRY-RUN] Copy tree: $SourceDir -> $DestDir"
        return
    }
    Remove-InstalledPath -PathToRemove $DestDir
    New-Item -ItemType Directory -Force -Path $DestDir | Out-Null

    Get-ChildItem -LiteralPath $SourceDir -Recurse -Force | ForEach-Object {
        $rel = $_.FullName.Substring($SourceDir.Length).TrimStart("\", "/")
        if ($rel -match '(^|[\\/])(__pycache__|\.pytest_cache|\.ruff_cache)([\\/]|$)') {
            return
        }
        $destPath = Join-Path $DestDir $rel
        if ($_.PSIsContainer) {
            New-Item -ItemType Directory -Force -Path $destPath | Out-Null
        } else {
            $parent = Split-Path -Parent $destPath
            if (-not (Test-Path -LiteralPath $parent)) {
                New-Item -ItemType Directory -Force -Path $parent | Out-Null
            }
            Copy-Item -LiteralPath $_.FullName -Destination $destPath -Force
        }
    }
}

function Test-PythonModuleInstalled {
    param(
        [string]$PyExe,
        [string]$ModuleName
    )
    if ([string]::IsNullOrWhiteSpace($PyExe)) {
        return $false
    }
    $prevPref = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $PyExe -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('$ModuleName') else 1)" 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } finally {
        $ErrorActionPreference = $prevPref
    }
}

function Install-OptionalPipPackages {
    param(
        [object]$Addon,
        [string]$PyExe
    )
    if (-not $Addon.PSObject.Properties["optional_pip"]) {
        return
    }
    $items = @($Addon.optional_pip)
    if ($items.Count -eq 0) {
        return
    }
    if ([string]::IsNullOrWhiteSpace($PyExe)) {
        Write-LogLine "[WARN] Embedded Python not found; skipping pip dependencies for '$($Addon.id)'."
        return
    }
    foreach ($dep in $items) {
        $importName = [string]$dep.import_name
        $spec = [string]$dep.spec
        if (Test-PythonModuleInstalled -PyExe $PyExe -ModuleName $importName) {
            Write-LogLine "[PIP] Already installed: $importName ($($dep.label))"
            continue
        }
        if ($DryRun) {
            Write-LogLine "[DRY-RUN] $PyExe -m pip install --no-warn-script-location `"$spec`""
            continue
        }
        Write-LogLine "[PIP] Installing $($dep.label)..."
        $res = Invoke-NativeQuietStderr -Exe $PyExe -Arguments @("-m", "pip", "install", "--no-warn-script-location", $spec)
        foreach ($line in $res.Lines) {
            Write-LogLine "  $line"
        }
        if ($res.ExitCode -ne 0) {
            Write-LogLine "[WARN] pip install failed for '$($dep.label)' (exit $($res.ExitCode)). You can retry later."
        } else {
            Write-LogLine "[PIP] Installed: $($dep.label)"
        }
    }
}

function Find-SystemCuda12RuntimeDir {
    $candidates = New-Object System.Collections.Generic.List[string]
    foreach ($entry in (Get-ChildItem Env:)) {
        $name = [string]$entry.Name
        if ($name -ieq "CUDA_PATH" -or $name -like "CUDA_PATH_V12*") {
            if (-not [string]::IsNullOrWhiteSpace([string]$entry.Value)) {
                $candidates.Add((Join-Path ([string]$entry.Value) "bin"))
            }
        }
    }
    foreach ($part in ($env:PATH -split ";")) {
        if (-not [string]::IsNullOrWhiteSpace($part)) {
            $candidates.Add($part.Trim())
        }
    }
    foreach ($dir in ($candidates | Select-Object -Unique)) {
        if ((Test-Path -LiteralPath (Join-Path $dir "cudart64_12.dll") -PathType Leaf) -and
            (Test-Path -LiteralPath (Join-Path $dir "cublas64_12.dll") -PathType Leaf)) {
            return $dir
        }
    }
    return $null
}

function Copy-DllsFromDirectory {
    param(
        [string]$SourceDir,
        [string]$DestDir
    )
    New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
    $dlls = @(Get-ChildItem -LiteralPath $SourceDir -Recurse -File -Filter "*.dll")
    foreach ($dll in $dlls) {
        Copy-Item -LiteralPath $dll.FullName -Destination (Join-Path $DestDir $dll.Name) -Force
    }
    return $dlls.Count
}

function Invoke-FastFileDownload {
    param(
        [string]$Url,
        [string]$OutFile,
        [int]$TimeoutSec = 600
    )
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $prevProgress = $ProgressPreference
    try {
        # Disabling PS 5.1 progress bar speeds up large downloads by ~10x.
        $ProgressPreference = "SilentlyContinue"
        $headers = @{ "User-Agent" = "chaiNNer-C-Addons-Installer" }
        Invoke-WebRequest -Uri $Url -OutFile $OutFile -Headers $headers -UseBasicParsing -TimeoutSec $TimeoutSec
    } finally {
        $ProgressPreference = $prevProgress
    }
}

function Download-AddonBinaryAsset {
    param(
        [object]$Addon,
        [string]$AddonDestDir
    )
    if (-not $Addon.PSObject.Properties["binary_release"] -or $null -eq $Addon.binary_release) {
        return
    }
    $binMeta = $Addon.binary_release
    $targetDir = Join-Path $AddonDestDir ([string]$binMeta.target_subdir)
    $requiredFileName = [string]$binMeta.required_file
    $requiredFile = Join-Path $targetDir $requiredFileName
    $provider = if ($binMeta.PSObject.Properties["provider"]) { [string]$binMeta.provider } else { "pack_release" }

    if ($provider -eq "upstream_sdcpp") {
        $backend = if (-not [string]::IsNullOrWhiteSpace($SdCppBackend)) { $SdCppBackend } else { [string]$binMeta.default_backend }
        $cacheRoot = Join-Path $env:LOCALAPPDATA "chaiNNer-C-Addons\bin-cache\$($Addon.id)\$backend"
        $cacheRequired = Join-Path $cacheRoot $requiredFileName
        $cacheMarker = Join-Path $cacheRoot ".sdcpp_backend"
        $targetMarker = Join-Path $targetDir ".sdcpp_backend"

        # Fast path 1: already present in targetDir with the requested backend
        if ((Test-Path -LiteralPath $requiredFile -PathType Leaf) -and
            (Test-Path -LiteralPath $targetMarker -PathType Leaf)) {
            $curTag = (Get-Content -LiteralPath $targetMarker -Raw -Encoding UTF8).Trim()
            if ($curTag.StartsWith("$backend|")) {
                Write-LogLine "[BIN] Present ($curTag): $requiredFile"
                return
            }
        }

        # Fast path 2: cached locally from an earlier download (survives chaiNNer-C upgrades)
        if ((Test-Path -LiteralPath $cacheRequired -PathType Leaf) -and
            (Test-Path -LiteralPath $cacheMarker -PathType Leaf)) {
            if ($DryRun) {
                Write-LogLine "[DRY-RUN] Restore cached SD.cpp ($backend) DLLs: $cacheRoot -> $targetDir"
                return
            }
            $copied = Copy-DllsFromDirectory -SourceDir $cacheRoot -DestDir $targetDir
            Copy-Item -LiteralPath $cacheMarker -Destination $targetMarker -Force
            $tagInfo = (Get-Content -LiteralPath $cacheMarker -Raw -Encoding UTF8).Trim()
            Write-LogLine "[BIN] Restored $copied cached DLL(s) ($tagInfo) -> $targetDir"
            return
        }

        $upstreamRepo = [string]$binMeta.upstream_repo
        $pattern = [string]$binMeta.asset_patterns.$backend
        if ([string]::IsNullOrWhiteSpace($upstreamRepo) -or [string]::IsNullOrWhiteSpace($pattern)) {
            Write-LogLine "[WARN] Unsupported SD.cpp backend '$backend' in addons.json."
            return
        }

        if ($DryRun) {
            Write-LogLine "[DRY-RUN] Fetch latest release of '$upstreamRepo' matching '$pattern' -> $targetDir"
            return
        }

        Write-LogLine "[BIN] Checking latest GitHub release of $upstreamRepo (backend: $backend)..."
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            $headers = @{ "User-Agent" = "chaiNNer-C-Addons-Installer" }
            $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$upstreamRepo/releases/latest" -Headers $headers -TimeoutSec 20
            $tagName = [string]$release.tag_name
            $asset = @($release.assets | Where-Object { $_.name -like $pattern }) | Select-Object -First 1
            if (-not $asset) {
                Write-LogLine "[WARN] Release '$tagName' of $upstreamRepo has no asset matching '$pattern'."
                return
            }

            $sizeMb = [math]::Round(($asset.size / 1MB), 1)
            $tempId = [Guid]::NewGuid().ToString("N")
            $tempZip = Join-Path ([System.IO.Path]::GetTempPath()) "sdcpp-$backend-$tempId.zip"
            $tempExtract = Join-Path ([System.IO.Path]::GetTempPath()) "sdcpp-$backend-$tempId"
            try {
                Write-LogLine "[BIN] Downloading $($asset.name) ($sizeMb MB) from $upstreamRepo ($tagName)..."
                Invoke-FastFileDownload -Url $asset.browser_download_url -OutFile $tempZip
                Write-LogLine "[BIN] Extracting DLL files..."
                Expand-Archive -LiteralPath $tempZip -DestinationPath $tempExtract -Force

                if (Test-Path -LiteralPath $cacheRoot) {
                    Remove-Item -LiteralPath $cacheRoot -Recurse -Force
                }
                New-Item -ItemType Directory -Force -Path $cacheRoot | Out-Null
                $dllCount = Copy-DllsFromDirectory -SourceDir $tempExtract -DestDir $cacheRoot

                # For CUDA 12 builds, check if system CUDA 12 runtime is present; otherwise fetch cudart zip.
                if ($backend -eq "cuda12" -and -not (Test-Path -LiteralPath (Join-Path $cacheRoot "cudart64_12.dll") -PathType Leaf)) {
                    $sysCuda = Find-SystemCuda12RuntimeDir
                    if ($sysCuda) {
                        Write-LogLine "[BIN] System CUDA 12 runtime found ($sysCuda) — skipping cudart download."
                    } elseif ($binMeta.PSObject.Properties["cuda_runtime_asset"] -and -not [string]::IsNullOrWhiteSpace([string]$binMeta.cuda_runtime_asset)) {
                        $cudartName = [string]$binMeta.cuda_runtime_asset
                        $cudartAsset = @($release.assets | Where-Object { $_.name -eq $cudartName }) | Select-Object -First 1
                        if ($cudartAsset) {
                            $rtMb = [math]::Round(($cudartAsset.size / 1MB), 1)
                            $rtZip = Join-Path ([System.IO.Path]::GetTempPath()) "sdcpp-cudart-$tempId.zip"
                            $rtExtract = Join-Path ([System.IO.Path]::GetTempPath()) "sdcpp-cudart-$tempId"
                            try {
                                Write-LogLine "[BIN] System CUDA 12 runtime not found; downloading $cudartName ($rtMb MB)..."
                                Invoke-FastFileDownload -Url $cudartAsset.browser_download_url -OutFile $rtZip
                                Expand-Archive -LiteralPath $rtZip -DestinationPath $rtExtract -Force
                                $rtCount = Copy-DllsFromDirectory -SourceDir $rtExtract -DestDir $cacheRoot
                                $dllCount += $rtCount
                                Write-LogLine "[BIN] Added $rtCount CUDA 12 runtime DLL(s)."
                            } finally {
                                if (Test-Path -LiteralPath $rtZip) { Remove-Item -LiteralPath $rtZip -Force -ErrorAction SilentlyContinue }
                                if (Test-Path -LiteralPath $rtExtract) { Remove-Item -LiteralPath $rtExtract -Recurse -Force -ErrorAction SilentlyContinue }
                            }
                        }
                    }
                }

                $markerText = "$backend|$tagName"
                Write-Utf8NoBom -Path $cacheMarker -Content $markerText
                $copiedTarget = Copy-DllsFromDirectory -SourceDir $cacheRoot -DestDir $targetDir
                Copy-Item -LiteralPath $cacheMarker -Destination $targetMarker -Force
                Write-LogLine "[BIN] Installed $copiedTarget DLL(s) ($markerText) -> $targetDir"
            } finally {
                if (Test-Path -LiteralPath $tempZip) { Remove-Item -LiteralPath $tempZip -Force -ErrorAction SilentlyContinue }
                if (Test-Path -LiteralPath $tempExtract) { Remove-Item -LiteralPath $tempExtract -Recurse -Force -ErrorAction SilentlyContinue }
            }
        } catch {
            Write-LogLine "[WARN] Could not download SD.cpp ($backend) from $upstreamRepo ($($_.Exception.Message)). You can retry or switch to Vulkan/CPU."
        }
        return
    }

    if (Test-Path -LiteralPath $requiredFile -PathType Leaf) {
        Write-LogLine "[BIN] Present: $requiredFile"
        return
    }

    $repo = [string]$PackManifest.repository
    $assetName = [string]$binMeta.asset_name
    if ([string]::IsNullOrWhiteSpace($repo) -or [string]::IsNullOrWhiteSpace($assetName)) {
        return
    }

    if ($DryRun) {
        Write-LogLine "[DRY-RUN] Check GitHub Release '$repo' for asset '$assetName' -> $targetDir"
        return
    }

    Write-LogLine "[BIN] Checking GitHub Releases ($repo) for $assetName..."
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $headers = @{ "User-Agent" = "chaiNNer-C-Addons-Installer" }
        $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$repo/releases/latest" -Headers $headers -TimeoutSec 15
        $asset = @($release.assets | Where-Object { $_.name -eq $assetName }) | Select-Object -First 1
        if (-not $asset) {
            Write-LogLine "[INFO] Asset '$assetName' is not published in latest GitHub Release yet (addon stays functional without it)."
            return
        }
        $tempZip = Join-Path ([System.IO.Path]::GetTempPath()) ("chainner-addon-" + [Guid]::NewGuid().ToString("N") + ".zip")
        try {
            Write-LogLine "[BIN] Downloading $($asset.browser_download_url)..."
            Invoke-FastFileDownload -Url $asset.browser_download_url -OutFile $tempZip
            $expectedSha = [string]$binMeta.sha256
            if (-not [string]::IsNullOrWhiteSpace($expectedSha)) {
                $actualSha = (Get-FileHash -LiteralPath $tempZip -Algorithm SHA256).Hash.ToLowerInvariant()
                if ($actualSha -ne $expectedSha.ToLowerInvariant()) {
                    throw "SHA-256 mismatch for ${assetName}: expected $expectedSha, got $actualSha"
                }
                Write-LogLine "[BIN] SHA-256 verified."
            }
            New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
            Expand-Archive -LiteralPath $tempZip -DestinationPath $targetDir -Force
            Write-LogLine "[BIN] Extracted $assetName -> $targetDir"
        } finally {
            if (Test-Path -LiteralPath $tempZip) {
                Remove-Item -LiteralPath $tempZip -Force -ErrorAction SilentlyContinue
            }
        }
    } catch {
        Write-LogLine "[INFO] Could not download '$assetName' from GitHub Releases ($($_.Exception.Message)). You can place files into '$targetDir' manually later."
    }
}

function Install-SharedLibraries {
    param(
        [string]$NamespaceRoot,
        [string]$BackendSrc,
        [System.Collections.Generic.List[string]]$TrackedPaths,
        [System.Collections.Hashtable]$SharedState,
        [string[]]$SelectedIds
    )

    if (-not $PackManifest.PSObject.Properties["shared_libs"] -or $null -eq $PackManifest.shared_libs) {
        return
    }

    foreach ($lib in @($PackManifest.shared_libs)) {
        $libId = [string]$lib.id
        $targetSub = [string]$lib.target_subpackage
        $dstDir = Join-Path $NamespaceRoot $targetSub
        $relTracked = Join-Path $Namespace $targetSub

        # Refcounted: only install when at least one selected addon depends on it.
        $dependents = @()
        if ($lib.PSObject.Properties["for_addons"] -and $null -ne $lib.for_addons) {
            $dependents = @($lib.for_addons | Where-Object { $SelectedIds -contains ([string]$_) })
        }
        if ($dependents.Count -eq 0) {
            continue
        }

        $libPaths = New-Object System.Collections.Generic.List[string]
        $libEntryPoints = New-Object System.Collections.Generic.List[string]

        # 1. Source-dir shared lib (e.g. generative_core): copy the package tree.
        if ($lib.PSObject.Properties["source_dir"] -and -not [string]::IsNullOrWhiteSpace([string]$lib.source_dir)) {
            $srcDir = Join-Path $RepoRoot ([string]$lib.source_dir)
            if (-not (Test-Path -LiteralPath $srcDir -PathType Container)) {
                throw "Shared lib '$libId' source dir missing: $srcDir"
            }
            if ($DryRun) {
                Write-LogLine "[DRY-RUN] Shared lib '$libId' (source): $srcDir -> $dstDir"
            } else {
                Copy-CleanPythonTree -SourceDir $srcDir -DestDir $dstDir
                Write-LogLine "[SHARED-LIB] Installed '$libId' (source) -> $dstDir"
            }
            $libPaths.Add($relTracked)
            $TrackedPaths.Add($relTracked)
        } else {
            $bundledDir = if ($lib.PSObject.Properties["bundled_dir"] -and -not [string]::IsNullOrWhiteSpace([string]$lib.bundled_dir)) {
                Join-Path $RepoRoot ([string]$lib.bundled_dir)
            } else { "" }

            $siblingRoot = if ($lib.PSObject.Properties["local_sibling_dir"] -and -not [string]::IsNullOrWhiteSpace([string]$lib.local_sibling_dir)) {
                [System.IO.Path]::GetFullPath((Join-Path $RepoRoot ([string]$lib.local_sibling_dir)))
            } else { "" }

            $pkgSub = [string]$lib.package_src_subpath
            $cardsSub = [string]$lib.cards_subpath
            $siblingPkg = if (-not [string]::IsNullOrWhiteSpace($siblingRoot)) { Join-Path $siblingRoot $pkgSub } else { "" }
            $siblingCards = if (-not [string]::IsNullOrWhiteSpace($siblingRoot) -and -not [string]::IsNullOrWhiteSpace($cardsSub)) { Join-Path $siblingRoot $cardsSub } else { "" }

            # 2. Vendored inside release zip (vendor/spandrel_diff)
            if (-not [string]::IsNullOrWhiteSpace($bundledDir) -and (Test-Path -LiteralPath (Join-Path $bundledDir "__init__.py") -PathType Leaf)) {
                if ($DryRun) {
                    Write-LogLine "[DRY-RUN] Shared lib '$libId' (bundled): $bundledDir -> $dstDir"
                } else {
                    Copy-CleanPythonTree -SourceDir $bundledDir -DestDir $dstDir
                    Write-LogLine "[SHARED-LIB] Installed '$libId' from bundled vendor -> $dstDir"
                }
                $libPaths.Add($relTracked)
                $TrackedPaths.Add($relTracked)
            } elseif (-not [string]::IsNullOrWhiteSpace($siblingPkg) -and (Test-Path -LiteralPath (Join-Path $siblingPkg "__init__.py") -PathType Leaf)) {
                # 3. Local sibling checkout (../LazySD-Models)
                if ($DryRun) {
                    Write-LogLine "[DRY-RUN] Shared lib '$libId' (sibling): $siblingPkg + $siblingCards -> $dstDir"
                } else {
                    Copy-CleanPythonTree -SourceDir $siblingPkg -DestDir $dstDir
                    if (-not [string]::IsNullOrWhiteSpace($siblingCards) -and (Test-Path -LiteralPath $siblingCards -PathType Container)) {
                        Copy-CleanPythonTree -SourceDir $siblingCards -DestDir (Join-Path $dstDir "models")
                    }
                    Write-LogLine "[SHARED-LIB] Installed '$libId' from local repo ($siblingRoot) -> $dstDir"
                }
                $libPaths.Add($relTracked)
                $TrackedPaths.Add($relTracked)
            } else {
                # 4. Download archive zip from GitHub (no git required for end users)
                $repo = [string]$lib.repo
                $branch = if ($lib.PSObject.Properties["branch"] -and -not [string]::IsNullOrWhiteSpace([string]$lib.branch)) { [string]$lib.branch } else { "main" }
                $zipUrl = "https://github.com/$repo/archive/refs/heads/$branch.zip"
                if ($DryRun) {
                    Write-LogLine "[DRY-RUN] Shared lib '$libId' (GitHub archive): $zipUrl -> $dstDir"
                    $libPaths.Add($relTracked)
                    $TrackedPaths.Add($relTracked)
                } else {
                    $tempId = [Guid]::NewGuid().ToString("N")
                    $tempZip = Join-Path ([System.IO.Path]::GetTempPath()) "chainner-lib-$libId-$tempId.zip"
                    $tempExtract = Join-Path ([System.IO.Path]::GetTempPath()) "chainner-lib-$libId-$tempId"
                    try {
                        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
                        $headers = @{ "User-Agent" = "chaiNNer-C-Addons-Installer" }
                        Write-LogLine "[SHARED-LIB] Downloading '$libId' from $zipUrl..."
                        Invoke-WebRequest -Uri $zipUrl -OutFile $tempZip -Headers $headers -UseBasicParsing -TimeoutSec 60
                        Expand-Archive -LiteralPath $tempZip -DestinationPath $tempExtract -Force
                        $extractedRoot = Get-ChildItem -LiteralPath $tempExtract -Directory | Select-Object -First 1
                        if ($null -eq $extractedRoot) {
                            throw "Archive contained no root directory."
                        }
                        $extractedPkg = Join-Path $extractedRoot.FullName $pkgSub
                        if (-not (Test-Path -LiteralPath (Join-Path $extractedPkg "__init__.py") -PathType Leaf)) {
                            throw "Package subpath '$pkgSub' not found inside downloaded archive."
                        }
                        Copy-CleanPythonTree -SourceDir $extractedPkg -DestDir $dstDir
                        if (-not [string]::IsNullOrWhiteSpace($cardsSub)) {
                            $extractedCards = Join-Path $extractedRoot.FullName $cardsSub
                            if (Test-Path -LiteralPath $extractedCards -PathType Container) {
                                Copy-CleanPythonTree -SourceDir $extractedCards -DestDir (Join-Path $dstDir "models")
                            }
                        }
                        Write-LogLine "[SHARED-LIB] Installed '$libId' from GitHub ($repo@$branch) -> $dstDir"
                        $libPaths.Add($relTracked)
                        $TrackedPaths.Add($relTracked)
                    } catch {
                        Write-LogLine "[WARN] Could not install shared library '$libId' ($($_.Exception.Message)). Addon will fall back to local GGUF probe."
                    } finally {
                        if (Test-Path -LiteralPath $tempZip) {
                            Remove-Item -LiteralPath $tempZip -Force -ErrorAction SilentlyContinue
                        }
                        if (Test-Path -LiteralPath $tempExtract) {
                            Remove-Item -LiteralPath $tempExtract -Recurse -Force -ErrorAction SilentlyContinue
                        }
                    }
                }
            }
        }

        # Shared-lib entrypoints (e.g. generative_core -> sdcpp_addon.py).
        if ($lib.PSObject.Properties["entrypoints"] -and $null -ne $lib.entrypoints) {
            foreach ($ep in @($lib.entrypoints)) {
                $epSrc = Join-Path $RepoRoot ([string]$ep.source)
                $epDst = Join-Path $BackendSrc ([string]$ep.target)
                if (-not (Test-Path -LiteralPath $epSrc -PathType Leaf)) {
                    throw "Shared-lib entrypoint source missing: $epSrc"
                }
                $epParent = Split-Path -Parent $epDst
                if (-not (Test-Path -LiteralPath $epParent -PathType Container)) {
                    throw "Target package directory does not exist in chaiNNer-C: $epParent"
                }
                if ($DryRun) {
                    Write-LogLine "[DRY-RUN] Shared-lib entrypoint: $epSrc -> $epDst"
                } else {
                    Copy-Item -LiteralPath $epSrc -Destination $epDst -Force
                    Write-LogLine "[ENTRYPOINT] $epDst"
                }
                $libEntryPoints.Add([string]$ep.target)
                $TrackedPaths.Add([string]$ep.target)
            }
        }

        $SharedState[$libId] = @{
            paths       = @($libPaths)
            entrypoints = @($libEntryPoints)
            dependents  = @($dependents)
        }
    }
}

function Get-VendorCacheRoot {
    $base = $env:CHAINNER_ADDONS_VENDOR_CACHE
    if ([string]::IsNullOrWhiteSpace($base)) {
        $base = Join-Path $env:LOCALAPPDATA "chaiNNer-C-Addons\vendor-cache"
    }
    return $base
}

function Get-WheelCacheRoot {
    $base = $env:CHAINNER_ADDONS_WHEEL_CACHE
    if ([string]::IsNullOrWhiteSpace($base)) {
        $base = Join-Path $env:LOCALAPPDATA "chaiNNer-C-Addons\wheel-cache"
    }
    return $base
}

function Expand-ZipToDirectory {
    <#
    .SYNOPSIS
        Extract a .zip into $DestDir, overwriting existing files. Uses
        System.IO.Compression.ZipFile so it works on Windows PowerShell 5.1
        (where Expand-Archive chokes on non-.zip extensions such as .whl).
    #>
    param(
        [string]$ZipPath,
        [string]$DestDir,
        [string[]]$ExcludeGlobs = @()
    )
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $destFull = [System.IO.Path]::GetFullPath($DestDir)
    if (-not (Test-Path -LiteralPath $destFull -PathType Container)) {
        New-Item -ItemType Directory -Force -Path $destFull | Out-Null
    }
    $normalizedGlobs = @()
    foreach ($g in $ExcludeGlobs) {
        $normalizedGlobs += ($g.Replace("/", "\").Replace("**", "*"))
    }
    $zip = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        foreach ($entry in $zip.Entries) {
            $rel = $entry.FullName.Replace("/", "\")
            # The exclude globs must be applied to directory entries as well,
            # otherwise an excluded folder (e.g. entropack) survives as an empty
            # directory in the destination.
            $skip = $false
            foreach ($g in $normalizedGlobs) {
                if ($rel -like $g) { $skip = $true; break }
            }
            if ($skip) { continue }

            if ([string]::IsNullOrEmpty($entry.Name)) {
                $dirRel = $rel.TrimEnd("\")
                if ($dirRel) {
                    $d = Join-Path $destFull $dirRel
                    $dFull = [System.IO.Path]::GetFullPath($d)
                    if (-not $dFull.StartsWith("$destFull\", [System.StringComparison]::OrdinalIgnoreCase)) {
                        throw "Refusing to extract an entry outside the destination: $rel"
                    }
                    if (-not (Test-Path -LiteralPath $dFull -PathType Container)) {
                        New-Item -ItemType Directory -Force -Path $dFull | Out-Null
                    }
                }
                continue
            }

            $out = Join-Path $destFull $rel
            $outFull = [System.IO.Path]::GetFullPath($out)
            if (-not $outFull.StartsWith("$destFull\", [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Refusing to extract an entry outside the destination: $rel"
            }
            $parent = Split-Path -Parent $outFull
            if (-not (Test-Path -LiteralPath $parent -PathType Container)) {
                New-Item -ItemType Directory -Force -Path $parent | Out-Null
            }
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $outFull, $true)
        }
    } finally {
        $zip.Dispose()
    }
}

function Expand-WheelToVendor {
    <#
    .SYNOPSIS
        Unpack a wheel (.whl) directly into $VendorDir, preserving *.dist-info and
        promoting any *.data/{purelib,platlib} contents into the vendor root.
    #>
    param(
        [string]$WheelPath,
        [string]$VendorDir
    )
    if (-not (Test-Path -LiteralPath $VendorDir -PathType Container)) {
        New-Item -ItemType Directory -Force -Path $VendorDir | Out-Null
    }
    # PS 5.1 Expand-Archive rejects the .whl extension: copy/alias to .zip first.
    $tempZip = Join-Path ([System.IO.Path]::GetTempPath()) ("wheel-" + [Guid]::NewGuid().ToString("N") + ".zip")
    Copy-Item -LiteralPath $WheelPath -Destination $tempZip -Force
    try {
        Expand-ZipToDirectory -ZipPath $tempZip -DestDir $VendorDir
    } finally {
        if (Test-Path -LiteralPath $tempZip) {
            Remove-Item -LiteralPath $tempZip -Force -ErrorAction SilentlyContinue
        }
    }

    # Promote *.data/purelib and *.data/platlib into the vendor root.
    $dataDirs = @(Get-ChildItem -LiteralPath $VendorDir -Directory -Filter "*.data" -ErrorAction SilentlyContinue)
    foreach ($dd in $dataDirs) {
        foreach ($sub in @("purelib", "platlib")) {
            $sp = Join-Path $dd.FullName $sub
            if (Test-Path -LiteralPath $sp -PathType Container) {
                foreach ($item in @(Get-ChildItem -LiteralPath $sp -Force)) {
                    $dest = Join-Path $VendorDir $item.Name
                    if (Test-Path -LiteralPath $dest) {
                        Remove-Item -LiteralPath $dest -Recurse -Force
                    }
                    Move-Item -LiteralPath $item.FullName -Destination $dest -Force
                }
            }
        }
        Remove-Item -LiteralPath $dd.FullName -Recurse -Force
    }
}

function Install-VendorArchive {
    param(
        [object]$Arc,
        [string]$AddonDestDir,
        [string]$VendorDir
    )
    $id = [string]$Arc.id
    $subpath = ([string]$Arc.extract_subpath).Replace("/", "\")
    $targetSub = ([string]$Arc.target_subdir).Replace("/", "\")
    $destDir = Join-Path $AddonDestDir $targetSub
    $exclude = @()
    if ($Arc.PSObject.Properties["exclude_globs"] -and $null -ne $Arc.exclude_globs) {
        $exclude = @($Arc.exclude_globs)
    }
    $cacheKey = "default"
    if ($Arc.PSObject.Properties["cache_key"] -and -not [string]::IsNullOrWhiteSpace([string]$Arc.cache_key)) {
        $cacheKey = [string]$Arc.cache_key
    }
    $cacheDir = Join-Path (Get-VendorCacheRoot) ($id + "\" + $cacheKey)
    $cachedZip = Join-Path $cacheDir "archive.zip"
    $bundled = ""
    if ($Arc.PSObject.Properties["bundled_dir"] -and -not [string]::IsNullOrWhiteSpace([string]$Arc.bundled_dir)) {
        $bundled = [string]$Arc.bundled_dir
    }

    $tempExtract = $null
    $extractRoot = $null
    try {
        if (-not [string]::IsNullOrWhiteSpace($bundled)) {
            if ([System.IO.Path]::IsPathRooted($bundled)) {
                $bundledFull = [System.IO.Path]::GetFullPath($bundled)
            } else {
                $bundledFull = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $bundled))
            }
            if (Test-Path -LiteralPath $bundledFull -PathType Leaf) {
                $tempExtract = Join-Path ([System.IO.Path]::GetTempPath()) ("vendor-" + [Guid]::NewGuid().ToString("N"))
                Expand-ZipToDirectory -ZipPath $bundledFull -DestDir $tempExtract -ExcludeGlobs $exclude
                $rootDir = Get-ChildItem -LiteralPath $tempExtract -Directory | Select-Object -First 1
                if ($null -eq $rootDir) {
                    throw "vendor_archive '$id' bundled zip contained no root directory."
                }
                $extractRoot = $rootDir.FullName
            } elseif (Test-Path -LiteralPath $bundledFull -PathType Container) {
                $extractRoot = $bundledFull
            } else {
                throw "vendor_archive '$id' bundled_dir not found: $bundledFull"
            }
            Write-LogLine "[VENDOR] Using bundled archive for '$id': $bundledFull"
        } else {
            if (-not (Test-Path -LiteralPath $cachedZip -PathType Leaf)) {
                if (-not $DryRun) {
                    Write-LogLine "[VENDOR] Downloading '$id' archive from $([string]$Arc.url)..."
                    New-Item -ItemType Directory -Force -Path $cacheDir | Out-Null
                    Invoke-FastFileDownload -Url ([string]$Arc.url) -OutFile $cachedZip
                } else {
                    Write-LogLine "[DRY-RUN] Download vendor archive '$id' -> $cachedZip"
                }
            }
            if (-not $DryRun) {
                $tempExtract = Join-Path ([System.IO.Path]::GetTempPath()) ("vendor-" + [Guid]::NewGuid().ToString("N"))
                Expand-ZipToDirectory -ZipPath $cachedZip -DestDir $tempExtract -ExcludeGlobs $exclude
                $extractedRoot = Get-ChildItem -LiteralPath $tempExtract -Directory | Select-Object -First 1
                if ($null -eq $extractedRoot) {
                    throw "Archive '$id' contained no root directory."
                }
                $extractRoot = $extractedRoot.FullName
            }
        }

        if ($DryRun) {
            Write-LogLine "[DRY-RUN] Extract vendor '$id' -> $destDir"
        } elseif ($null -ne $extractRoot) {
            $src = Join-Path $extractRoot $subpath
            if (-not (Test-Path -LiteralPath $src -PathType Container)) {
                throw "vendor_archive '$id' subpath '$subpath' not found in archive."
            }
            Remove-InstalledPath -PathToRemove $destDir
            Copy-CleanPythonTree -SourceDir $src -DestDir $destDir
            Write-LogLine "[VENDOR] Installed '$id' -> $destDir"
        }
    } finally {
        if ($null -ne $tempExtract -and (Test-Path -LiteralPath $tempExtract)) {
            Remove-Item -LiteralPath $tempExtract -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Install-VendorWheel {
    param(
        [object]$Wh,
        [string]$VendorDir
    )
    $filename = [string]$Wh.filename
    $sha = [string]$Wh.sha256
    $cacheDir = Get-WheelCacheRoot
    $cachedWheel = Join-Path $cacheDir $filename

    if (-not (Test-Path -LiteralPath $cachedWheel -PathType Leaf)) {
        if ($DryRun) {
            Write-LogLine "[DRY-RUN] Download wheel '$filename': $([string]$Wh.url) -> $cachedWheel"
            return
        }
        Write-LogLine "[WHEEL] Downloading $filename..."
        New-Item -ItemType Directory -Force -Path $cacheDir | Out-Null
        Invoke-FastFileDownload -Url ([string]$Wh.url) -OutFile $cachedWheel
    }

    if (-not [string]::IsNullOrWhiteSpace($sha)) {
        $actual = (Get-FileHash -LiteralPath $cachedWheel -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $sha.ToLowerInvariant()) {
            throw "SHA-256 mismatch for wheel ${filename}: expected $sha, got $actual"
        }
    }

    if ($DryRun) {
        Write-LogLine "[DRY-RUN] Unpack wheel '$filename' -> $VendorDir"
        return
    }
    Expand-WheelToVendor -WheelPath $cachedWheel -VendorDir $VendorDir
    Write-LogLine "[WHEEL] Unpacked $filename -> $VendorDir"
}

function Install-VendorAssets {
    param(
        [object]$Addon,
        [string]$AddonDestDir
    )
    $hasArchives = $Addon.PSObject.Properties["vendor_archives"] -and $null -ne $Addon.vendor_archives
    $hasWheels = $Addon.PSObject.Properties["vendor_wheels"] -and $null -ne $Addon.vendor_wheels
    if (-not $hasArchives -and -not $hasWheels) {
        return
    }
    $vendorDir = Join-Path $AddonDestDir "_vendor"
    if ($hasArchives) {
        foreach ($arc in @($Addon.vendor_archives)) {
            Install-VendorArchive -Arc $arc -AddonDestDir $AddonDestDir -VendorDir $vendorDir
        }
    }
    if ($hasWheels) {
        foreach ($wh in @($Addon.vendor_wheels)) {
            Install-VendorWheel -Wh $wh -VendorDir $vendorDir
        }
    }
}

function Invoke-SmokeTest {
    param(
        [string]$SrcDir,
        [string]$PyExe,
        [object[]]$AddonsToTest
    )

    if ([string]::IsNullOrWhiteSpace($PyExe)) {
        Write-LogLine "[WARN] Smoke-test skipped: embedded Python was not found."
        return $true
    }
    if ($DryRun) {
        Write-LogLine "[DRY-RUN] Smoke-test using $PyExe"
        return $true
    }

    $allOk = $true
    foreach ($addon in $AddonsToTest) {
        if (-not $addon.PSObject.Properties["smoke_test"] -or $null -eq $addon.smoke_test) {
            continue
        }
        $st = $addon.smoke_test
        $smokeKind = if ($st.PSObject.Properties["kind"]) { [string]$st.kind } else { "nodes" }
        $hostPkg = ""
        $epMod = ""
        $expectedCsv = ""
        $checksCsv = ""
        $symbolsCsv = ""
        $metaJson = "{}"
        $vendorMetaJson = "{}"
        $subpkg = [string]$addon.target_subpackage

        if ($smokeKind -eq "diffsynth" -or $smokeKind -eq "vendor_wheel") {
            # Zero-pip vendored smoke: import the vendored packages from _vendor
            # (appended to sys.path, never site-packages) and verify metadata.
            $checksCsv = (@($st.vendor_checks) -join ",")
            $symbolsCsv = (@($st.expected_symbols) -join ",")
            $metaJson = "{}"
            if ($st.PSObject.Properties["metadata_versions"] -and $null -ne $st.metadata_versions) {
                $metaJson = ($st.metadata_versions | ConvertTo-Json -Compress)
            }
            if ($st.PSObject.Properties["vendor_dist_versions"] -and $null -ne $st.vendor_dist_versions) {
                $vendorMetaJson = ($st.vendor_dist_versions | ConvertTo-Json -Compress)
            }
            $pyCode = "import importlib, importlib.metadata as md, importlib.util, json, os, sys; src = os.environ['CHAINNER_SMOKE_SRC']; subpkg = os.environ['CHAINNER_SMOKE_SUBPKG']; vendor = os.path.join(src, '_chainner_addons', subpkg, '_vendor'); sys.path.append(vendor); mods = [m for m in os.environ['CHAINNER_SMOKE_CHECKS'].split(',') if m]; missing = [m for m in mods if importlib.util.find_spec(m) is None]; [importlib.import_module(m) for m in mods if m not in missing]; expected = json.loads(os.environ['CHAINNER_SMOKE_META']); bad = []; [bad.append((k, md.version(k))) for k, v in expected.items() if md.version(k) != v]; vexpected = json.loads(os.environ['CHAINNER_SMOKE_VENDOR_META']); vfound = {d.metadata['Name'].lower(): d.version for d in md.distributions(path=[vendor])}; vbad = [(k, vfound.get(k.lower())) for k, v in vexpected.items() if vfound.get(k.lower()) != v]; syms_missing = []; [(lambda s: syms_missing.append(s) if not hasattr(importlib.import_module(s.rsplit('.', 1)[0]) if '.' in s else sys.modules[mods[0]], s.rsplit('.', 1)[-1]) else None)(item) for item in os.environ['CHAINNER_SMOKE_SYMBOLS'].split(',') if item]; label = subpkg.upper(); print(label + ' VENDOR OK:', mods, 'META:', expected, 'VENDOR:', vexpected) if not (missing or bad or vbad or syms_missing) else print(label + ' VENDOR MISSING:', missing, 'META_BAD:', bad, 'VENDOR_BAD:', vbad, 'SYMBOLS_MISSING:', syms_missing); sys.exit(2 if (missing or bad or vbad or syms_missing) else 0)"
        } else {
            $hostPkg = [string]$st.host_package
            $epMod = [string]$st.entrypoint_module
            $expectedCsv = (@($st.expected_nodes) -join ",")

            # Pass arguments via environment variables so Windows PowerShell 5.1
            # never strips double quotes inside python -c strings.
            $pyCode = "import importlib, os, sys; from api import registry; importlib.import_module(os.environ['CHAINNER_SMOKE_HOST']); importlib.import_module(os.environ['CHAINNER_SMOKE_EP']); registry._refresh_nodes(); expected = [x for x in os.environ['CHAINNER_SMOKE_EXPECTED'].split(',') if x]; missing = [s for s in expected if s not in registry.nodes]; sd_init = os.path.join(os.environ['CHAINNER_SMOKE_SRC'], '_chainner_addons', 'spandrel_diff', '__init__.py'); sd_cards = len(importlib.import_module('_chainner_addons.spandrel_diff').load_registry().cards) if os.path.isfile(sd_init) else -1; print('SPANDREL_DIFF OK:', sd_cards, 'cards') if sd_cards >= 0 else None; dll_path = os.path.join(os.environ['CHAINNER_SMOKE_SRC'], '_chainner_addons', 'sdcpp', 'bin', 'stable-diffusion.dll'); loader_mod = importlib.import_module('_chainner_addons.sdcpp.abi.loader') if os.path.isfile(dll_path) else None; v2_ok = loader_mod.has_sdcpp_v2(refresh=True) if loader_mod is not None else None; api_v2 = loader_mod.get_api() if v2_ok else None; print('SDCPP_V2 OK: commit=' + api_v2.commit(), 'devices=' + str(api_v2.list_devices())) if api_v2 is not None else (print('SDCPP_V2 WARN:', loader_mod.probe_error()) if v2_ok is False else None); print('MISSING NODES:', missing) if missing else print('SMOKE OK:', expected); sys.exit(2 if (missing or sd_cards == 0) else 0)"
        }

        $prevPythonPath = $env:PYTHONPATH
        $prevUtf8 = $env:PYTHONUTF8
        $prevIoEnc = $env:PYTHONIOENCODING
        try {
            if ([string]::IsNullOrWhiteSpace($prevPythonPath)) {
                $env:PYTHONPATH = $SrcDir
            } else {
                $env:PYTHONPATH = "$SrcDir;$prevPythonPath"
            }
            $env:PYTHONUTF8 = "1"
            $env:PYTHONIOENCODING = "utf-8"
            $env:CHAINNER_SMOKE_SRC = $SrcDir
            $env:CHAINNER_SMOKE_HOST = $hostPkg
            $env:CHAINNER_SMOKE_EP = $epMod
            $env:CHAINNER_SMOKE_EXPECTED = $expectedCsv
            $env:CHAINNER_SMOKE_CHECKS = $checksCsv
            $env:CHAINNER_SMOKE_SYMBOLS = $symbolsCsv
            $env:CHAINNER_SMOKE_META = $metaJson
            $env:CHAINNER_SMOKE_VENDOR_META = $vendorMetaJson
            $env:CHAINNER_SMOKE_SUBPKG = $subpkg

            Write-LogLine "[SMOKE] Testing addon '$($addon.id)' with $PyExe..."
            $res = Invoke-NativeQuietStderr -Exe $PyExe -Arguments @("-c", $pyCode)
            foreach ($line in $res.Lines) {
                Write-LogLine "  $line"
            }
            if ($res.ExitCode -ne 0) {
                Write-LogLine "[FAIL] Smoke-test failed for '$($addon.id)' (exit $($res.ExitCode))."
                $allOk = $false
            }
        } finally {
            $env:PYTHONPATH = $prevPythonPath
            $env:PYTHONUTF8 = $prevUtf8
            $env:PYTHONIOENCODING = $prevIoEnc
            Remove-Item Env:CHAINNER_SMOKE_SRC -ErrorAction SilentlyContinue
            Remove-Item Env:CHAINNER_SMOKE_HOST -ErrorAction SilentlyContinue
            Remove-Item Env:CHAINNER_SMOKE_EP -ErrorAction SilentlyContinue
            Remove-Item Env:CHAINNER_SMOKE_EXPECTED -ErrorAction SilentlyContinue
            Remove-Item Env:CHAINNER_SMOKE_CHECKS -ErrorAction SilentlyContinue
            Remove-Item Env:CHAINNER_SMOKE_SYMBOLS -ErrorAction SilentlyContinue
            Remove-Item Env:CHAINNER_SMOKE_META -ErrorAction SilentlyContinue
            Remove-Item Env:CHAINNER_SMOKE_VENDOR_META -ErrorAction SilentlyContinue
            Remove-Item Env:CHAINNER_SMOKE_SUBPKG -ErrorAction SilentlyContinue
        }
    }
    return $allOk
}

$Layout = Resolve-BackendLayout -RootPath $Target
$BackendSrc = $Layout.src
$EmbeddedPython = Find-EmbeddedPython -RootPath $Layout.root -OverrideExe $PythonExe
$NamespaceDir = Join-Path $BackendSrc $Namespace
$InstalledManifestFile = Join-Path $NamespaceDir "installed_manifest.json"
$ReadyAddons = @($PackManifest.addons | Where-Object { $_.status -eq "ready" })
$Compat = Get-CompatibilityReport -LayoutInfo $Layout -ReadyAddonsList $ReadyAddons -InstalledManifestPath $InstalledManifestFile

if ($CheckStatus) {
    $installedIds = @()
    $installedMode = $null
    if (Test-Path -LiteralPath $InstalledManifestFile -PathType Leaf) {
        $existing = Get-Content -LiteralPath $InstalledManifestFile -Raw -Encoding UTF8 | ConvertFrom-Json
        $installedIds = @($existing.installed_ids)
        $installedMode = $existing.mode
    }

    $addonStatuses = @()
    foreach ($addon in @($PackManifest.addons)) {
        $isInstalled = $installedIds -contains ([string]$addon.id)
        $hasBinary = $null
        $binaryBackend = $null
        if ($addon.PSObject.Properties["binary_release"] -and $null -ne $addon.binary_release) {
            $binSub = [string]$addon.binary_release.target_subdir
            $reqFile = [string]$addon.binary_release.required_file
            $instBinDir = Join-Path (Join-Path $NamespaceDir ([string]$addon.target_subpackage)) $binSub
            $instBin = Join-Path $instBinDir $reqFile
            $markerPath = Join-Path $instBinDir ".sdcpp_backend"
            if (Test-Path -LiteralPath $markerPath -PathType Leaf) {
                $binaryBackend = ((Get-Content -LiteralPath $markerPath -Raw -Encoding UTF8).Trim() -split "\|")[0]
            }
            $repoBin = if ($addon.PSObject.Properties["bin_dir"]) {
                Join-Path (Join-Path $RepoRoot ([string]$addon.bin_dir)) $reqFile
            } else { "" }
            $hasBinary = (Test-Path -LiteralPath $instBin -PathType Leaf) -or (
                (-not [string]::IsNullOrWhiteSpace($repoBin)) -and (Test-Path -LiteralPath $repoBin -PathType Leaf)
            )
        }
        $addonStatuses += [ordered]@{
            id             = [string]$addon.id
            stage          = [int]$addon.stage
            status         = [string]$addon.status
            title          = [string]$addon.title
            installed      = $isInstalled
            has_binary     = $hasBinary
            binary_backend = $binaryBackend
        }
    }

    $report = [ordered]@{
        target          = $Layout.root
        backend_src     = $BackendSrc
        layout_kind     = $Layout.kind
        embedded_python = $EmbeddedPython
        installed_mode  = $installedMode
        installed_ids   = $installedIds
        compatibility   = $Compat
        addons          = $addonStatuses
        log_file        = $LogFile
    }
    Write-Output ($report | ConvertTo-Json -Depth 6)
    exit 0
}

Write-LogLine "chaiNNer-C backend src: $BackendSrc ($($Layout.kind), UI: $($Compat.ui_kind))"
Write-LogLine "Log file: $LogFile"
if ($EmbeddedPython) {
    Write-LogLine "Embedded Python: $EmbeddedPython"
} else {
    Write-LogLine "Embedded Python: not detected"
}
foreach ($warn in @($Compat.warnings)) {
    Write-LogLine "[WARN] $warn"
}

if ($Uninstall) {
    if (-not (Test-Path -LiteralPath $InstalledManifestFile -PathType Leaf)) {
        Write-LogLine "No installed_manifest.json found under $NamespaceDir; nothing to uninstall."
        exit 0
    }
    $installed = Get-Content -LiteralPath $InstalledManifestFile -Raw -Encoding UTF8 | ConvertFrom-Json

    function Get-SharedLibForAddonMap {
        $map = @{}
        if ($PackManifest.PSObject.Properties["shared_libs"] -and $null -ne $PackManifest.shared_libs) {
            foreach ($lib in @($PackManifest.shared_libs)) {
                $map[[string]$lib.id] = @()
                if ($lib.PSObject.Properties["for_addons"] -and $null -ne $lib.for_addons) {
                    $map[[string]$lib.id] = @($lib.for_addons)
                }
            }
        }
        return $map
    }

    if ($Addons.Count -gt 0) {
        # Selective uninstall: remove only the requested addons and decrement
        # shared-lib refcounts, removing shared libs only when unneeded.
        $addonsState = @{}
        if ($installed.PSObject.Properties["addons"] -and $null -ne $installed.addons) {
            foreach ($prop in $installed.addons.PSObject.Properties) {
                $addonsState[[string]$prop.Name] = $prop.Value
            }
        }
        $sharedState = @{}
        if ($installed.PSObject.Properties["shared_libs"] -and $null -ne $installed.shared_libs) {
            foreach ($prop in $installed.shared_libs.PSObject.Properties) {
                $sharedState[[string]$prop.Name] = $prop.Value
            }
        }

        $libMap = Get-SharedLibForAddonMap
        foreach ($id in $Addons) {
            $id = [string]$id
            if (-not $addonsState.ContainsKey($id)) {
                Write-LogLine "[WARN] Addon '$id' is not recorded as installed; skipping."
                continue
            }
            $entry = $addonsState[$id]
            foreach ($relPath in @($entry.paths)) {
                $safeFull = Assert-SafeRemovalPath -SrcRoot $BackendSrc -RelativePath ([string]$relPath)
                Remove-InstalledPath -PathToRemove $safeFull
            }
            foreach ($relPath in @($entry.entrypoints)) {
                if (-not [string]::IsNullOrWhiteSpace([string]$relPath)) {
                    $safeFull = Assert-SafeRemovalPath -SrcRoot $BackendSrc -RelativePath ([string]$relPath)
                    Remove-InstalledPath -PathToRemove $safeFull
                }
            }
            $addonsState.Remove($id)
            Write-LogLine "[UNINSTALL] Removed addon '$id'."
        }

        # Recompute shared libs from the remaining installed addons.
        $remainingIds = @($addonsState.Keys)
        foreach ($libId in @($sharedState.Keys)) {
            $dependents = @()
            if ($libMap.ContainsKey($libId)) {
                $dependents = @($libMap[$libId] | Where-Object { $remainingIds -contains ([string]$_) })
            }
            if ($dependents.Count -eq 0) {
                $entry = $sharedState[$libId]
                foreach ($relPath in @($entry.paths)) {
                    $safeFull = Assert-SafeRemovalPath -SrcRoot $BackendSrc -RelativePath ([string]$relPath)
                    Remove-InstalledPath -PathToRemove $safeFull
                }
                foreach ($relPath in @($entry.entrypoints)) {
                    if (-not [string]::IsNullOrWhiteSpace([string]$relPath)) {
                        $safeFull = Assert-SafeRemovalPath -SrcRoot $BackendSrc -RelativePath ([string]$relPath)
                        Remove-InstalledPath -PathToRemove $safeFull
                    }
                }
                $sharedState.Remove($libId)
                Write-LogLine "[UNINSTALL] Removed shared lib '$libId' (no dependents)."
            } else {
                $sharedState[$libId].dependents = @($dependents)
            }
        }

        # Recompute the backwards-compatible flat views.
        $flatPaths = New-Object System.Collections.Generic.List[string]
        $flatIds = New-Object System.Collections.Generic.List[string]
        foreach ($entry in $addonsState.Values) {
            foreach ($p in @($entry.paths)) { $flatPaths.Add([string]$p) }
            foreach ($p in @($entry.entrypoints)) { if (-not [string]::IsNullOrWhiteSpace([string]$p)) { $flatPaths.Add([string]$p) } }
        }
        foreach ($entry in $sharedState.Values) {
            foreach ($p in @($entry.paths)) { $flatPaths.Add([string]$p) }
            foreach ($p in @($entry.entrypoints)) { if (-not [string]::IsNullOrWhiteSpace([string]$p)) { $flatPaths.Add([string]$p) } }
        }
        $flatIds = @($addonsState.Keys)

        if ($addonsState.Count -eq 0 -and $sharedState.Count -eq 0) {
            Remove-InstalledPath -PathToRemove $InstalledManifestFile
            Remove-InstalledPath -PathToRemove (Join-Path $NamespaceDir "__init__.py")
            Remove-InstalledPath -PathToRemove (Join-Path $NamespaceDir "__pycache__")
            if ((Test-Path -LiteralPath $NamespaceDir -PathType Container) -and -not $DryRun) {
                $remaining = @(Get-ChildItem -LiteralPath $NamespaceDir -Force)
                if ($remaining.Count -eq 0) {
                    Remove-Item -LiteralPath $NamespaceDir -Force
                    Write-LogLine "[REMOVED] $NamespaceDir"
                }
            }
        } else {
            $record = [ordered]@{
                managed_by      = "chaiNNer-C-Addons"
                pack_name       = $PackManifest.pack_name
                schema_version  = $PackManifest.schema_version
                mode            = $installed.mode
                installed_at    = (Get-Date).ToString("o")
                installed_ids   = @($flatIds)
                installed_paths = @($flatPaths)
                addons          = $addonsState
                shared_libs     = $sharedState
            }
            if ($DryRun) {
                Write-LogLine "[DRY-RUN] Write manifest: $InstalledManifestFile"
            } else {
                Write-Utf8NoBom -Path $InstalledManifestFile -Content ($record | ConvertTo-Json -Depth 8)
                Write-LogLine "[MANIFEST] $InstalledManifestFile (addons: $($flatIds -join ', '))"
            }
        }
    } else {
        # Full uninstall: remove every managed path, then the namespace if empty.
        foreach ($relPath in @($installed.installed_paths)) {
            $safeFull = Assert-SafeRemovalPath -SrcRoot $BackendSrc -RelativePath ([string]$relPath)
            Remove-InstalledPath -PathToRemove $safeFull
        }
        Remove-InstalledPath -PathToRemove $InstalledManifestFile
        Remove-InstalledPath -PathToRemove (Join-Path $NamespaceDir "__init__.py")
        Remove-InstalledPath -PathToRemove (Join-Path $NamespaceDir "__pycache__")
        if ((Test-Path -LiteralPath $NamespaceDir -PathType Container) -and -not $DryRun) {
            $remaining = @(Get-ChildItem -LiteralPath $NamespaceDir -Force)
            if ($remaining.Count -eq 0) {
                Remove-Item -LiteralPath $NamespaceDir -Force
                Write-LogLine "[REMOVED] $NamespaceDir"
            }
        }
    }

    # Verify core upstream files remain intact after cleanup
    $upstreamOk = Test-Path -LiteralPath (Join-Path $BackendSrc "packages\chaiNNer_pytorch\__init__.py") -PathType Leaf
    if (-not $upstreamOk) {
        throw "Post-uninstall integrity check failed: packages\chaiNNer_pytorch\__init__.py is missing!"
    }
    Write-LogLine "[VERIFY-CLEAN] Upstream chaiNNer-C files intact: OK"
    Write-LogLine "Uninstall complete."
    exit 0
}

if ($VerifyOnly) {
    if (-not (Test-Path -LiteralPath $InstalledManifestFile -PathType Leaf)) {
        Write-LogLine "[INFO] Аддоны ещё не установлены в эту папку (нажмите «Установить / Обновить»)."
        exit 0
    }
    if (-not $Compat.compatible) {
        foreach ($b in @($Compat.blockers)) { Write-LogLine "[BLOCKER] $b" }
        exit 2
    }
    $existing = Get-Content -LiteralPath $InstalledManifestFile -Raw -Encoding UTF8 | ConvertFrom-Json
    $ids = @($existing.installed_ids)
    $toTest = @($PackManifest.addons | Where-Object { $ids -contains ([string]$_.id) })
    $ok = Invoke-SmokeTest -SrcDir $BackendSrc -PyExe $EmbeddedPython -AddonsToTest $toTest
    if (-not $ok) {
        exit 2
    }
    Write-LogLine "Verification complete: OK"
    exit 0
}

if (-not $Compat.compatible) {
    foreach ($b in @($Compat.blockers)) {
        Write-LogLine "[BLOCKER] $b"
    }
    throw "Pre-flight compatibility check failed ($($Compat.blockers.Count) blocker(s)). See log above."
}

if ($Addons.Count -gt 0) {
    $Selected = @()
    foreach ($id in $Addons) {
        $match = $ReadyAddons | Where-Object { $_.id -eq $id }
        if (-not $match) {
            throw "Addon '$id' is not available or not ready yet."
        }
        $Selected += $match
    }
} else {
    $Selected = @($ReadyAddons | Where-Object { $_.enabled_by_default -eq $true })
}

if ($Selected.Count -eq 0) {
    throw "No ready addons selected for installation."
}

$InstalledPaths = New-Object System.Collections.Generic.List[string]
$InstalledIds = New-Object System.Collections.Generic.List[string]

# Merge with any existing per-addon / shared-lib state (never wipe other addons).
$addonsState = @{}
$sharedState = @{}
if (Test-Path -LiteralPath $InstalledManifestFile -PathType Leaf) {
    try {
        $prevManifest = Get-Content -LiteralPath $InstalledManifestFile -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($prevManifest.PSObject.Properties["addons"] -and $null -ne $prevManifest.addons) {
            foreach ($prop in $prevManifest.addons.PSObject.Properties) {
                $addonsState[[string]$prop.Name] = $prop.Value
            }
        }
        if ($prevManifest.PSObject.Properties["shared_libs"] -and $null -ne $prevManifest.shared_libs) {
            foreach ($prop in $prevManifest.shared_libs.PSObject.Properties) {
                $sharedState[[string]$prop.Name] = $prop.Value
            }
        }
    } catch {
    }
}

if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path $NamespaceDir | Out-Null
    $initPy = Join-Path $NamespaceDir "__init__.py"
    Write-Utf8NoBom -Path $initPy -Content '"""Installed drop-in addons for chaiNNer-C (managed by chaiNNer-C-Addons)."""'
} else {
    Write-LogLine "[DRY-RUN] Ensure namespace dir: $NamespaceDir"
}

$selectedIds = @($Selected | ForEach-Object { [string]$_.id })
$activeIds = @($addonsState.Keys + $selectedIds | Select-Object -Unique)
Install-SharedLibraries -NamespaceRoot $NamespaceDir -BackendSrc $BackendSrc -TrackedPaths $InstalledPaths -SharedState $sharedState -SelectedIds $activeIds

foreach ($addon in $Selected) {
    $addonId = [string]$addon.id
    $srcDir = Join-Path $RepoRoot ([string]$addon.source_dir)
    $dstDir = Join-Path $NamespaceDir ([string]$addon.target_subpackage)

    if (-not (Test-Path -LiteralPath $srcDir -PathType Container)) {
        throw "Addon '$addonId' source dir missing: $srcDir"
    }

    $addonPaths = New-Object System.Collections.Generic.List[string]
    $addonEntryPoints = New-Object System.Collections.Generic.List[string]

    if ($Mode -eq "junction") {
        if ($DryRun) {
            Write-LogLine "[DRY-RUN] Junction: $dstDir -> $srcDir"
        } else {
            Remove-InstalledPath -PathToRemove $dstDir
            New-Item -ItemType Junction -Path $dstDir -Target $srcDir | Out-Null
            Write-LogLine "[JUNCTION] $dstDir -> $srcDir"
        }
    } else {
        Copy-CleanPythonTree -SourceDir $srcDir -DestDir $dstDir
        Write-LogLine "[COPIED] $dstDir"
    }
    $relAddon = Join-Path $Namespace ([string]$addon.target_subpackage)
    $addonPaths.Add($relAddon)
    $InstalledPaths.Add($relAddon)

    # Copy local binaries (e.g., stable-diffusion.dll + ggml*.dll) if present.
    if ($addon.PSObject.Properties["bin_dir"] -and -not [string]::IsNullOrWhiteSpace([string]$addon.bin_dir)) {
        $binSrc = Join-Path $RepoRoot ([string]$addon.bin_dir)
        if (Test-Path -LiteralPath $binSrc -PathType Container) {
            $binFiles = @(Get-ChildItem -LiteralPath $binSrc -File | Where-Object { $_.Name -ne ".gitkeep" })
            if ($binFiles.Count -gt 0) {
                $binDst = Join-Path $dstDir "bin"
                if ($DryRun) {
                    Write-LogLine "[DRY-RUN] Copy $($binFiles.Count) binary file(s) -> $binDst"
                } else {
                    New-Item -ItemType Directory -Force -Path $binDst | Out-Null
                    foreach ($file in $binFiles) {
                        Copy-Item -LiteralPath $file.FullName -Destination (Join-Path $binDst $file.Name) -Force
                    }
                    Write-LogLine "[BIN] Copied $($binFiles.Count) file(s) to $binDst"
                }
            }
        }
    }

    if ($DownloadBinaries) {
        Download-AddonBinaryAsset -Addon $addon -AddonDestDir $dstDir
    }

    # Zero-pip vendoring (vendor_archives + vendor_wheels -> _vendor).
    Install-VendorAssets -Addon $addon -AddonDestDir $dstDir

    if ($addon.PSObject.Properties["entrypoints"] -and $null -ne $addon.entrypoints) {
    foreach ($ep in @($addon.entrypoints)) {
        $epSrc = Join-Path $RepoRoot ([string]$ep.source)
        $epDst = Join-Path $BackendSrc ([string]$ep.target)
        if (-not (Test-Path -LiteralPath $epSrc -PathType Leaf)) {
            throw "Entrypoint source missing: $epSrc"
        }
        $epParent = Split-Path -Parent $epDst
        if (-not (Test-Path -LiteralPath $epParent -PathType Container)) {
            throw "Target package directory does not exist in chaiNNer-C: $epParent"
        }
        if ($DryRun) {
            Write-LogLine "[DRY-RUN] Entrypoint: $epSrc -> $epDst"
        } else {
            Copy-Item -LiteralPath $epSrc -Destination $epDst -Force
            Write-LogLine "[ENTRYPOINT] $epDst"
        }
        $addonEntryPoints.Add([string]$ep.target)
        $InstalledPaths.Add([string]$ep.target)
    }
    }

    if ($InstallPip) {
        Install-OptionalPipPackages -Addon $addon -PyExe $EmbeddedPython
    }

    $addonsState[$addonId] = @{
        paths       = @($addonPaths)
        entrypoints = @($addonEntryPoints)
    }
    $InstalledIds.Add($addonId)
}

# Recompute the backwards-compatible flat views from the merged state.
$flatPaths = New-Object System.Collections.Generic.List[string]
foreach ($entry in $addonsState.Values) {
    foreach ($p in @($entry.paths)) { $flatPaths.Add([string]$p) }
    foreach ($p in @($entry.entrypoints)) { if (-not [string]::IsNullOrWhiteSpace([string]$p)) { $flatPaths.Add([string]$p) } }
}
foreach ($entry in $sharedState.Values) {
    foreach ($p in @($entry.paths)) { $flatPaths.Add([string]$p) }
    foreach ($p in @($entry.entrypoints)) { if (-not [string]::IsNullOrWhiteSpace([string]$p)) { $flatPaths.Add([string]$p) } }
}
$flatIds = @($addonsState.Keys)

$record = [ordered]@{
    managed_by      = "chaiNNer-C-Addons"
    pack_name       = $PackManifest.pack_name
    schema_version  = $PackManifest.schema_version
    mode            = $Mode
    installed_at    = (Get-Date).ToString("o")
    installed_ids   = @($flatIds)
    installed_paths = @($flatPaths)
    addons          = $addonsState
    shared_libs     = $sharedState
}

if ($DryRun) {
    Write-LogLine "[DRY-RUN] Write manifest: $InstalledManifestFile"
} else {
    Write-Utf8NoBom -Path $InstalledManifestFile -Content ($record | ConvertTo-Json -Depth 8)
    Write-LogLine "[MANIFEST] $InstalledManifestFile"
    Write-LogLine "Installed addons: $($flatIds -join ', ')"
}

if ($SmokeTest) {
    $ok = Invoke-SmokeTest -SrcDir $BackendSrc -PyExe $EmbeddedPython -AddonsToTest $Selected
    if (-not $ok) {
        exit 2
    }
}
