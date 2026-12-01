<#
.SYNOPSIS
    Additive drop-in installer / uninstaller for chaiNNer-C-Addons on top of
    Rift73/chaiNNer-C (v0.3.14+ portable builds or dev repositories).

.DESCRIPTION
    Never modifies or overwrites any upstream Rift73 files.
    Installs addon packages under `<src>\_chainner_addons\<addon_id>` and thin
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

function Resolve-BackendSrc {
    param([string]$RootPath)

    if ([string]::IsNullOrWhiteSpace($RootPath)) {
        throw "Specify -Target <path-to-chaiNNer-C-folder>."
    }
    $resolved = (Resolve-Path -LiteralPath $RootPath).Path
    $candidates = @(
        (Join-Path $resolved "resources\src"),
        (Join-Path $resolved "backend\src"),
        $resolved
    )
    foreach ($candidate in $candidates) {
        $pytorchDir = Join-Path $candidate "packages\chaiNNer_pytorch"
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
        # Remove junction without deleting target files in the repo.
        [System.IO.Directory]::Delete($PathToRemove)
    } elseif ($item.PSIsContainer) {
        Remove-Item -LiteralPath $PathToRemove -Recurse -Force
    } else {
        Remove-Item -LiteralPath $PathToRemove -Force
    }
    Write-Host "[REMOVED] $PathToRemove"
}

function Write-Utf8NoBom {
    param(
        [string]$Path,
        [string]$Content
    )
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $utf8NoBom)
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

$BackendSrc = Resolve-BackendSrc -RootPath $Target
$NamespaceDir = Join-Path $BackendSrc $Namespace
$InstalledManifestFile = Join-Path $NamespaceDir "installed_manifest.json"

Write-Host "chaiNNer-C backend src: $BackendSrc"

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

# Select ready addons to install.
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

    # Copy optional binaries (for example stable-diffusion.dll + ggml*.dll)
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
