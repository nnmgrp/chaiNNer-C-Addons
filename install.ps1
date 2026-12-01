<#
.SYNOPSIS
    Additive drop-in installer / uninstaller / checker for chaiNNer-C-Addons
    on top of Rift73/chaiNNer-C (v0.3.14+ portable builds or dev checkouts).

.DESCRIPTION
    Never modifies or overwrites any upstream Rift73 files.
    Installs addon packages under `<src>\_chainner_addons\<subpackage>` and thin
    loader shims under `<src>\packages\<pkg>\`, recording every installed path
    in `<src>\_chainner_addons\installed_manifest.json` for clean removal.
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

    [switch]$SmokeTest,

    [switch]$VerifyOnly,

    [switch]$CheckStatus,

    [string]$PythonExe,

    [switch]$Uninstall,

    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ManifestPath = Join-Path $RepoRoot "addons.json"
if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
    throw "Manifest not found: $ManifestPath"
}
$PackManifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$Namespace = [string]$PackManifest.addons_namespace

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

function Remove-InstalledPath {
    param([string]$PathToRemove)

    if (-not (Test-Path -LiteralPath $PathToRemove)) {
        return
    }
    if ($DryRun) {
        Write-Host "[DRY-RUN] Remove: $PathToRemove"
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
    Write-Host "[REMOVED] $PathToRemove"
}

function Copy-CleanPythonTree {
    param(
        [string]$SourceDir,
        [string]$DestDir
    )

    if ($DryRun) {
        Write-Host "[DRY-RUN] Copy tree: $SourceDir -> $DestDir"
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
    & $PyExe -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('$ModuleName') else 1)" 2>$null
    return ($LASTEXITCODE -eq 0)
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
        Write-Host "[WARN] Embedded Python not found; skipping pip dependencies for '$($Addon.id)'."
        return
    }
    foreach ($dep in $items) {
        $importName = [string]$dep.import_name
        $spec = [string]$dep.spec
        if (Test-PythonModuleInstalled -PyExe $PyExe -ModuleName $importName) {
            Write-Host "[PIP] Already installed: $importName ($($dep.label))"
            continue
        }
        if ($DryRun) {
            Write-Host "[DRY-RUN] $PyExe -m pip install `"$spec`""
            continue
        }
        Write-Host "[PIP] Installing $($dep.label)..."
        & $PyExe -m pip install $spec
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[WARN] pip install failed for '$($dep.label)' (exit $LASTEXITCODE). You can retry later."
        } else {
            Write-Host "[PIP] Installed: $($dep.label)"
        }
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
    $requiredFile = Join-Path $targetDir ([string]$binMeta.required_file)

    if (Test-Path -LiteralPath $requiredFile -PathType Leaf) {
        Write-Host "[BIN] Present: $requiredFile"
        return
    }

    $repo = [string]$PackManifest.repository
    $assetName = [string]$binMeta.asset_name
    if ([string]::IsNullOrWhiteSpace($repo) -or [string]::IsNullOrWhiteSpace($assetName)) {
        return
    }

    if ($DryRun) {
        Write-Host "[DRY-RUN] Check GitHub Release '$repo' for asset '$assetName' -> $targetDir"
        return
    }

    Write-Host "[BIN] Checking GitHub Releases ($repo) for $assetName..."
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $headers = @{ "User-Agent" = "chaiNNer-C-Addons-Installer" }
        $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$repo/releases/latest" -Headers $headers -TimeoutSec 15
        $asset = @($release.assets | Where-Object { $_.name -eq $assetName }) | Select-Object -First 1
        if (-not $asset) {
            Write-Host "[INFO] Asset '$assetName' is not published in latest GitHub Release yet (addon stays functional without it)."
            return
        }
        $tempZip = Join-Path ([System.IO.Path]::GetTempPath()) ("chainner-addon-" + [Guid]::NewGuid().ToString("N") + ".zip")
        try {
            Write-Host "[BIN] Downloading $($asset.browser_download_url)..."
            Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $tempZip -Headers $headers -UseBasicParsing -TimeoutSec 120
            $expectedSha = [string]$binMeta.sha256
            if (-not [string]::IsNullOrWhiteSpace($expectedSha)) {
                $actualSha = (Get-FileHash -LiteralPath $tempZip -Algorithm SHA256).Hash.ToLowerInvariant()
                if ($actualSha -ne $expectedSha.ToLowerInvariant()) {
                    throw "SHA-256 mismatch for ${assetName}: expected $expectedSha, got $actualSha"
                }
                Write-Host "[BIN] SHA-256 verified."
            }
            New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
            Expand-Archive -LiteralPath $tempZip -DestinationPath $targetDir -Force
            Write-Host "[BIN] Extracted $assetName -> $targetDir"
        } finally {
            if (Test-Path -LiteralPath $tempZip) {
                Remove-Item -LiteralPath $tempZip -Force -ErrorAction SilentlyContinue
            }
        }
    } catch {
        Write-Host "[INFO] Could not download '$assetName' from GitHub Releases ($($_.Exception.Message)). You can place files into '$targetDir' manually later."
    }
}

function Invoke-SmokeTest {
    param(
        [string]$SrcDir,
        [string]$PyExe,
        [object[]]$AddonsToTest
    )

    if ([string]::IsNullOrWhiteSpace($PyExe)) {
        Write-Host "[WARN] Smoke-test skipped: embedded Python was not found."
        return $true
    }
    if ($DryRun) {
        Write-Host "[DRY-RUN] Smoke-test using $PyExe"
        return $true
    }

    $allOk = $true
    foreach ($addon in $AddonsToTest) {
        if (-not $addon.PSObject.Properties["smoke_test"] -or $null -eq $addon.smoke_test) {
            continue
        }
        $st = $addon.smoke_test
        $hostPkg = [string]$st.host_package
        $epMod = [string]$st.entrypoint_module
        $expectedJson = (@($st.expected_nodes) | ConvertTo-Json -Compress)

        $pyCode = @"
import importlib, json, sys
from api import registry
importlib.import_module('$hostPkg')
importlib.import_module('$epMod')
registry._refresh_nodes()
expected = json.loads('$expectedJson')
missing = [s for s in expected if s not in registry.nodes]
if missing:
    print('MISSING NODES:', missing)
    sys.exit(2)
print('SMOKE OK:', expected)
"@
        $prevPythonPath = $env:PYTHONPATH
        try {
            if ([string]::IsNullOrWhiteSpace($prevPythonPath)) {
                $env:PYTHONPATH = $SrcDir
            } else {
                $env:PYTHONPATH = "$SrcDir;$prevPythonPath"
            }
            Write-Host "[SMOKE] Testing addon '$($addon.id)' with $PyExe..."
            $output = & $PyExe -c $pyCode 2>&1
            foreach ($line in $output) {
                Write-Host "  $line"
            }
            if ($LASTEXITCODE -ne 0) {
                Write-Host "[FAIL] Smoke-test failed for '$($addon.id)' (exit $LASTEXITCODE)."
                $allOk = $false
            }
        } finally {
            $env:PYTHONPATH = $prevPythonPath
        }
    }
    return $allOk
}

$Layout = Resolve-BackendLayout -RootPath $Target
$BackendSrc = $Layout.src
$EmbeddedPython = Find-EmbeddedPython -RootPath $Layout.root -OverrideExe $PythonExe
$NamespaceDir = Join-Path $BackendSrc $Namespace
$InstalledManifestFile = Join-Path $NamespaceDir "installed_manifest.json"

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
        if ($addon.PSObject.Properties["binary_release"] -and $null -ne $addon.binary_release) {
            $binSub = [string]$addon.binary_release.target_subdir
            $reqFile = [string]$addon.binary_release.required_file
            $instBin = Join-Path (Join-Path (Join-Path $NamespaceDir ([string]$addon.target_subpackage)) $binSub) $reqFile
            $repoBin = if ($addon.PSObject.Properties["bin_dir"]) {
                Join-Path (Join-Path $RepoRoot ([string]$addon.bin_dir)) $reqFile
            } else { "" }
            $hasBinary = (Test-Path -LiteralPath $instBin -PathType Leaf) -or (
                (-not [string]::IsNullOrWhiteSpace($repoBin)) -and (Test-Path -LiteralPath $repoBin -PathType Leaf)
            )
        }
        $addonStatuses += [ordered]@{
            id           = [string]$addon.id
            stage        = [int]$addon.stage
            status       = [string]$addon.status
            title        = [string]$addon.title
            installed    = $isInstalled
            has_binary   = $hasBinary
        }
    }

    $report = [ordered]@{
        target          = $Layout.root
        backend_src     = $BackendSrc
        layout_kind     = $Layout.kind
        embedded_python = $EmbeddedPython
        installed_mode  = $installedMode
        installed_ids   = $installedIds
        addons          = $addonStatuses
    }
    Write-Output ($report | ConvertTo-Json -Depth 6)
    exit 0
}

Write-Host "chaiNNer-C backend src: $BackendSrc ($($Layout.kind))"
if ($EmbeddedPython) {
    Write-Host "Embedded Python: $EmbeddedPython"
} else {
    Write-Host "Embedded Python: not detected"
}

if ($Uninstall) {
    if (-not (Test-Path -LiteralPath $InstalledManifestFile -PathType Leaf)) {
        Write-Host "No installed_manifest.json found under $NamespaceDir; nothing to uninstall."
        exit 0
    }
    $installed = Get-Content -LiteralPath $InstalledManifestFile -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($relPath in @($installed.installed_paths)) {
        $fullPath = Join-Path $BackendSrc $relPath
        Remove-InstalledPath -PathToRemove $fullPath
    }
    Remove-InstalledPath -PathToRemove $InstalledManifestFile
    Remove-InstalledPath -PathToRemove (Join-Path $NamespaceDir "__init__.py")
    Remove-InstalledPath -PathToRemove (Join-Path $NamespaceDir "__pycache__")
    if ((Test-Path -LiteralPath $NamespaceDir -PathType Container) -and -not $DryRun) {
        $remaining = @(Get-ChildItem -LiteralPath $NamespaceDir -Force)
        if ($remaining.Count -eq 0) {
            Remove-Item -LiteralPath $NamespaceDir -Force
            Write-Host "[REMOVED] $NamespaceDir"
        }
    }
    Write-Host "Uninstall complete."
    exit 0
}

if ($VerifyOnly) {
    if (-not (Test-Path -LiteralPath $InstalledManifestFile -PathType Leaf)) {
        Write-Host "[WARN] No installed addons found in $NamespaceDir."
        exit 1
    }
    $existing = Get-Content -LiteralPath $InstalledManifestFile -Raw -Encoding UTF8 | ConvertFrom-Json
    $ids = @($existing.installed_ids)
    $toTest = @($PackManifest.addons | Where-Object { $ids -contains ([string]$_.id) })
    $ok = Invoke-SmokeTest -SrcDir $BackendSrc -PyExe $EmbeddedPython -AddonsToTest $toTest
    if (-not $ok) {
        exit 2
    }
    Write-Host "Verification complete: OK"
    exit 0
}

# Smoke-test only mode when -SmokeTest is given without explicit install changes?
# No: allow both combined (-SmokeTest after install) AND standalone check when installed.
$ReadyAddons = @($PackManifest.addons | Where-Object { $_.status -eq "ready" })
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

if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path $NamespaceDir | Out-Null
    $initPy = Join-Path $NamespaceDir "__init__.py"
    Write-Utf8NoBom -Path $initPy -Content '"""Installed drop-in addons for chaiNNer-C (managed by chaiNNer-C-Addons)."""'
} else {
    Write-Host "[DRY-RUN] Ensure namespace dir: $NamespaceDir"
}

foreach ($addon in $Selected) {
    $addonId = [string]$addon.id
    $srcDir = Join-Path $RepoRoot ([string]$addon.source_dir)
    $dstDir = Join-Path $NamespaceDir ([string]$addon.target_subpackage)

    if (-not (Test-Path -LiteralPath $srcDir -PathType Container)) {
        throw "Addon '$addonId' source dir missing: $srcDir"
    }

    if ($Mode -eq "junction") {
        if ($DryRun) {
            Write-Host "[DRY-RUN] Junction: $dstDir -> $srcDir"
        } else {
            Remove-InstalledPath -PathToRemove $dstDir
            New-Item -ItemType Junction -Path $dstDir -Target $srcDir | Out-Null
            Write-Host "[JUNCTION] $dstDir -> $srcDir"
        }
    } else {
        Copy-CleanPythonTree -SourceDir $srcDir -DestDir $dstDir
        Write-Host "[COPIED] $dstDir"
    }
    $InstalledPaths.Add((Join-Path $Namespace ([string]$addon.target_subpackage)))

    # Copy local binaries (e.g., stable-diffusion.dll + ggml*.dll) if present.
    if ($addon.PSObject.Properties["bin_dir"] -and -not [string]::IsNullOrWhiteSpace([string]$addon.bin_dir)) {
        $binSrc = Join-Path $RepoRoot ([string]$addon.bin_dir)
        if (Test-Path -LiteralPath $binSrc -PathType Container) {
            $binFiles = @(Get-ChildItem -LiteralPath $binSrc -File | Where-Object { $_.Name -ne ".gitkeep" })
            if ($binFiles.Count -gt 0) {
                $binDst = Join-Path $dstDir "bin"
                if ($DryRun) {
                    Write-Host "[DRY-RUN] Copy $($binFiles.Count) binary file(s) -> $binDst"
                } else {
                    New-Item -ItemType Directory -Force -Path $binDst | Out-Null
                    foreach ($file in $binFiles) {
                        Copy-Item -LiteralPath $file.FullName -Destination (Join-Path $binDst $file.Name) -Force
                    }
                    Write-Host "[BIN] Copied $($binFiles.Count) file(s) to $binDst"
                }
            }
        }
    }

    if ($DownloadBinaries) {
        Download-AddonBinaryAsset -Addon $addon -AddonDestDir $dstDir
    }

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
            Write-Host "[DRY-RUN] Entrypoint: $epSrc -> $epDst"
        } else {
            Copy-Item -LiteralPath $epSrc -Destination $epDst -Force
            Write-Host "[ENTRYPOINT] $epDst"
        }
        $InstalledPaths.Add([string]$ep.target)
    }

    if ($InstallPip) {
        Install-OptionalPipPackages -Addon $addon -PyExe $EmbeddedPython
    }

    $InstalledIds.Add($addonId)
}

$record = [ordered]@{
    pack_name       = $PackManifest.pack_name
    schema_version  = $PackManifest.schema_version
    mode            = $Mode
    installed_at    = (Get-Date).ToString("o")
    installed_ids   = @($InstalledIds)
    installed_paths = @($InstalledPaths)
}

if ($DryRun) {
    Write-Host "[DRY-RUN] Write manifest: $InstalledManifestFile"
} else {
    Write-Utf8NoBom -Path $InstalledManifestFile -Content ($record | ConvertTo-Json -Depth 5)
    Write-Host "[MANIFEST] $InstalledManifestFile"
    Write-Host "Installed addons: $($InstalledIds -join ', ')"
}

if ($SmokeTest) {
    $ok = Invoke-SmokeTest -SrcDir $BackendSrc -PyExe $EmbeddedPython -AddonsToTest $Selected
    if (-not $ok) {
        exit 2
    }
}
