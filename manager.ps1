<#
.SYNOPSIS
    Windows GUI manager for chaiNNer-C-Addons (WinForms, zero external dependencies).
    Lets users pick a Rift73/chaiNNer-C folder, toggle addons from addons.json,
    install/update with optional pip dependencies & GitHub Release binaries,
    run a smoke-test, or cleanly uninstall without touching upstream files.
#>
[CmdletBinding()]
param(
    [string]$Target,
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

# Enable crisp DPI rendering and flicker-free scrolling on WinForms.
Add-Type -ReferencedAssemblies System.Windows.Forms, System.Drawing -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
using System.Windows.Forms;

public static class AddonUiNative {
    [DllImport("user32.dll")]
    public static extern bool SetProcessDPIAware();
}

public class BufferedFlowPanel : FlowLayoutPanel {
    public BufferedFlowPanel() {
        this.DoubleBuffered = true;
        this.ResizeRedraw = true;
    }
}
"@

try {
    [void][AddonUiNative]::SetProcessDPIAware()
    [System.Windows.Forms.Application]::EnableVisualStyles()
} catch {
}

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ManifestPath = Join-Path $RepoRoot "addons.json"
$InstallerScript = Join-Path $RepoRoot "install.ps1"
$SettingsDir = Join-Path $env:LOCALAPPDATA "chaiNNer-C-Addons"
$SettingsFile = Join-Path $SettingsDir "settings.json"

if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
    throw "Не найден файл addons.json рядом с manager.ps1"
}
$PackManifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$RepoSlug = [string]$PackManifest.repository

function Load-SavedSettings {
    if (Test-Path -LiteralPath $SettingsFile -PathType Leaf) {
        try {
            return (Get-Content -LiteralPath $SettingsFile -Raw -Encoding UTF8 | ConvertFrom-Json)
        } catch {
        }
    }
    return $null
}

function Save-LastTarget {
    param([string]$Folder)
    if ([string]::IsNullOrWhiteSpace($Folder)) {
        return
    }
    try {
        New-Item -ItemType Directory -Force -Path $SettingsDir | Out-Null
        $data = [ordered]@{ last_target = $Folder } | ConvertTo-Json
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllText($SettingsFile, $data, $utf8NoBom)
    } catch {
    }
}

function Test-ChaiNNerFolder {
    param([string]$PathToCheck)
    if ([string]::IsNullOrWhiteSpace($PathToCheck) -or -not (Test-Path -LiteralPath $PathToCheck -PathType Container)) {
        return $false
    }
    foreach ($sub in @("resources\src\packages\chaiNNer_pytorch", "backend\src\packages\chaiNNer_pytorch", "packages\chaiNNer_pytorch")) {
        if (Test-Path -LiteralPath (Join-Path $PathToCheck $sub) -PathType Container) {
            return $true
        }
    }
    return $false
}

function Find-DefaultChaiNNerTarget {
    if (-not [string]::IsNullOrWhiteSpace($Target) -and (Test-ChaiNNerFolder $Target)) {
        return (Resolve-Path -LiteralPath $Target).Path
    }
    $saved = Load-SavedSettings
    if ($saved -and $saved.PSObject.Properties["last_target"] -and (Test-ChaiNNerFolder ([string]$saved.last_target))) {
        return [string]$saved.last_target
    }

    $searchRoots = @()
    $parentDir = Split-Path -Parent $RepoRoot
    if (-not [string]::IsNullOrWhiteSpace($parentDir)) { $searchRoots += $parentDir }
    $downloads = Join-Path $env:USERPROFILE "Downloads"
    if (Test-Path -LiteralPath $downloads -PathType Container) { $searchRoots += $downloads }

    foreach ($root in ($searchRoots | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $root -PathType Container)) { continue }
        $matches = @(
            Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -like "chaiNNer-C*" -and $_.FullName -ne $RepoRoot } |
                Sort-Object LastWriteTime -Descending
        )
        foreach ($dir in $matches) {
            if (Test-ChaiNNerFolder $dir.FullName) {
                return $dir.FullName
            }
        }
    }
    return ""
}

function Get-TargetStatus {
    param([string]$FolderPath)
    if (-not (Test-ChaiNNerFolder $FolderPath)) {
        return $null
    }
    try {
        $jsonText = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $InstallerScript -Target $FolderPath -CheckStatus 2>$null
        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace(($jsonText -join ""))) {
            return (($jsonText -join "`n") | ConvertFrom-Json)
        }
    } catch {
    }
    return $null
}

# ------------------------------------------------------------------ WinForms UI

$fontRegular = New-Object System.Drawing.Font("Segoe UI", 9.5)
$fontBold = New-Object System.Drawing.Font("Segoe UI", 9.5, [System.Drawing.FontStyle]::Bold)
$fontTitle = New-Object System.Drawing.Font("Segoe UI", 12, [System.Drawing.FontStyle]::Bold)
$fontSmall = New-Object System.Drawing.Font("Segoe UI", 8.75)
$fontMono = New-Object System.Drawing.Font("Consolas", 9)

$form = New-Object System.Windows.Forms.Form
$form.Text = "chaiNNer-C Addons Manager"
$form.AutoScaleMode = [System.Windows.Forms.AutoScaleMode]::Dpi
$form.Size = New-Object System.Drawing.Size(820, 720)
$form.MinimumSize = New-Object System.Drawing.Size(700, 620)
$form.StartPosition = "CenterScreen"
$form.Font = $fontRegular
$form.Padding = New-Object System.Windows.Forms.Padding(12)

$rootLayout = New-Object System.Windows.Forms.TableLayoutPanel
$rootLayout.Dock = [System.Windows.Forms.DockStyle]::Fill
$rootLayout.ColumnCount = 1
$rootLayout.RowCount = 6
[void]$rootLayout.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 100)))
[void]$rootLayout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::AutoSize)))
[void]$rootLayout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::AutoSize)))
[void]$rootLayout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Percent, 58)))
[void]$rootLayout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::AutoSize)))
[void]$rootLayout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::AutoSize)))
[void]$rootLayout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Percent, 42)))
$form.Controls.Add($rootLayout)

# Row 0: Header
$headerPanel = New-Object System.Windows.Forms.FlowLayoutPanel
$headerPanel.FlowDirection = [System.Windows.Forms.FlowDirection]::TopDown
$headerPanel.WrapContents = $false
$headerPanel.AutoSize = $true
$headerPanel.Dock = [System.Windows.Forms.DockStyle]::Fill
$headerPanel.Margin = New-Object System.Windows.Forms.Padding(0, 0, 0, 6)

$lblTitle = New-Object System.Windows.Forms.Label
$lblTitle.Text = "chaiNNer-C Addons Manager (для Rift73 v0.3.14+)"
$lblTitle.Font = $fontTitle
$lblTitle.AutoSize = $true
$headerPanel.Controls.Add($lblTitle)

$lblSub = New-Object System.Windows.Forms.Label
$lblSub.Text = "Аддитивная установка поверх портативной сборки — оригинальные файлы chaiNNer-C не изменяются."
$lblSub.ForeColor = [System.Drawing.Color]::DimGray
$lblSub.AutoSize = $true
$lblSub.Margin = New-Object System.Windows.Forms.Padding(0, 2, 0, 0)
$headerPanel.Controls.Add($lblSub)

$rootLayout.Controls.Add($headerPanel, 0, 0)

# Row 1: Target folder picker
$grpTarget = New-Object System.Windows.Forms.GroupBox
$grpTarget.Text = "1. Папка с chaiNNer-C (портативная сборка Rift73)"
$grpTarget.Dock = [System.Windows.Forms.DockStyle]::Fill
$grpTarget.AutoSize = $true
$grpTarget.Padding = New-Object System.Windows.Forms.Padding(10, 6, 10, 8)
$grpTarget.Margin = New-Object System.Windows.Forms.Padding(0, 0, 0, 8)

$targetGrid = New-Object System.Windows.Forms.TableLayoutPanel
$targetGrid.Dock = [System.Windows.Forms.DockStyle]::Fill
$targetGrid.AutoSize = $true
$targetGrid.ColumnCount = 2
$targetGrid.RowCount = 2
[void]$targetGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 100)))
[void]$targetGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::AutoSize)))
[void]$targetGrid.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::AutoSize)))
[void]$targetGrid.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::AutoSize)))

$txtTarget = New-Object System.Windows.Forms.TextBox
$txtTarget.Dock = [System.Windows.Forms.DockStyle]::Fill
$txtTarget.Margin = New-Object System.Windows.Forms.Padding(0, 4, 8, 4)
$targetGrid.Controls.Add($txtTarget, 0, 0)

$btnBrowse = New-Object System.Windows.Forms.Button
$btnBrowse.Text = "Обзор..."
$btnBrowse.AutoSize = $true
$btnBrowse.MinimumSize = New-Object System.Drawing.Size(96, 28)
$btnBrowse.Margin = New-Object System.Windows.Forms.Padding(0, 2, 0, 4)
$targetGrid.Controls.Add($btnBrowse, 1, 0)

$lblTargetStatus = New-Object System.Windows.Forms.Label
$lblTargetStatus.AutoSize = $true
$lblTargetStatus.Dock = [System.Windows.Forms.DockStyle]::Fill
$lblTargetStatus.Margin = New-Object System.Windows.Forms.Padding(0, 2, 0, 0)
$targetGrid.Controls.Add($lblTargetStatus, 0, 1)
$targetGrid.SetColumnSpan($lblTargetStatus, 2)

$grpTarget.Controls.Add($targetGrid)
$rootLayout.Controls.Add($grpTarget, 0, 1)

# Row 2: Addons checklist (DPI-safe FlowLayoutPanel with auto-sized cards)
$grpAddons = New-Object System.Windows.Forms.GroupBox
$grpAddons.Text = "2. Выберите аддоны (из addons.json)"
$grpAddons.Dock = [System.Windows.Forms.DockStyle]::Fill
$grpAddons.Padding = New-Object System.Windows.Forms.Padding(8, 8, 8, 8)
$grpAddons.Margin = New-Object System.Windows.Forms.Padding(0, 0, 0, 8)

$pnlAddons = New-Object BufferedFlowPanel
$pnlAddons.Dock = [System.Windows.Forms.DockStyle]::Fill
$pnlAddons.FlowDirection = [System.Windows.Forms.FlowDirection]::TopDown
$pnlAddons.WrapContents = $false
$pnlAddons.AutoScroll = $true
$pnlAddons.Padding = New-Object System.Windows.Forms.Padding(4, 4, 4, 4)
$pnlAddons.BackColor = [System.Drawing.SystemColors]::Window
$grpAddons.Controls.Add($pnlAddons)

$addonCheckboxes = @{}
$addonStatusLabels = @{}
$addonCards = New-Object System.Collections.Generic.List[object]

foreach ($addon in @($PackManifest.addons)) {
    $id = [string]$addon.id
    $isReady = ([string]$addon.status -eq "ready")

    $card = New-Object System.Windows.Forms.TableLayoutPanel
    $card.ColumnCount = 2
    $card.RowCount = 2
    $card.AutoSize = $true
    $card.AutoSizeMode = [System.Windows.Forms.AutoSizeMode]::GrowAndShrink
    $card.Padding = New-Object System.Windows.Forms.Padding(8, 6, 8, 8)
    $card.Margin = New-Object System.Windows.Forms.Padding(0, 0, 0, 8)
    $card.BackColor = if ($isReady) { [System.Drawing.Color]::FromArgb(245, 249, 255) } else { [System.Drawing.Color]::FromArgb(248, 248, 248) }
    $card.CellBorderStyle = [System.Windows.Forms.TableLayoutPanelCellBorderStyle]::None
    [void]$card.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 100)))
    [void]$card.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::AutoSize)))
    [void]$card.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::AutoSize)))
    [void]$card.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::AutoSize)))

    $chk = New-Object System.Windows.Forms.CheckBox
    $chk.AutoSize = $true
    $chk.Font = if ($isReady) { $fontBold } else { $fontRegular }
    $chk.Enabled = $isReady
    $chk.Checked = $isReady -and ([bool]$addon.enabled_by_default)
    $stageTag = if ($isReady) { "Этап $($addon.stage)" } else { "Скоро — Этап $($addon.stage)" }
    $chk.Text = "[$stageTag] $($addon.title)"
    $chk.Tag = $id
    $chk.Margin = New-Object System.Windows.Forms.Padding(0, 0, 8, 2)
    $card.Controls.Add($chk, 0, 0)
    $addonCheckboxes[$id] = $chk

    $lblSt = New-Object System.Windows.Forms.Label
    $lblSt.AutoSize = $true
    $lblSt.Anchor = [System.Windows.Forms.AnchorStyles]::Right
    $lblSt.TextAlign = [System.Drawing.ContentAlignment]::MiddleRight
    $lblSt.Text = if ($isReady) { "" } else { "В планах" }
    $lblSt.ForeColor = [System.Drawing.Color]::Gray
    $lblSt.Margin = New-Object System.Windows.Forms.Padding(6, 2, 0, 2)
    $card.Controls.Add($lblSt, 1, 0)
    $addonStatusLabels[$id] = $lblSt

    $descText = if ($addon.PSObject.Properties["description"]) { [string]$addon.description } else { "" }
    $lblDesc = $null
    if (-not [string]::IsNullOrWhiteSpace($descText)) {
        $lblDesc = New-Object System.Windows.Forms.Label
        $lblDesc.AutoSize = $true
        $lblDesc.Font = $fontSmall
        $lblDesc.ForeColor = [System.Drawing.Color]::DimGray
        $lblDesc.Text = $descText
        $lblDesc.Padding = New-Object System.Windows.Forms.Padding(22, 2, 4, 2)
        $lblDesc.Margin = New-Object System.Windows.Forms.Padding(0)
        $card.Controls.Add($lblDesc, 0, 1)
        $card.SetColumnSpan($lblDesc, 2)
    }

    $pnlAddons.Controls.Add($card)
    $addonCards.Add(@{ card = $card; chk = $chk; desc = $lblDesc })
}

function Update-AddonCardWidths {
    $scrollMargin = [System.Windows.Forms.SystemInformation]::VerticalScrollBarWidth + 14
    $targetWidth = [Math]::Max(360, $pnlAddons.ClientSize.Width - $scrollMargin)
    $pnlAddons.SuspendLayout()
    foreach ($entry in $addonCards) {
        $entry.card.MinimumSize = New-Object System.Drawing.Size($targetWidth, 0)
        $entry.card.MaximumSize = New-Object System.Drawing.Size($targetWidth, 0)
        if ($null -ne $entry.desc) {
            $entry.desc.MaximumSize = New-Object System.Drawing.Size(([Math]::Max(240, $targetWidth - 20)), 0)
        }
    }
    $pnlAddons.ResumeLayout($true)
}

$pnlAddons.Add_SizeChanged({ Update-AddonCardWidths })
$pnlAddons.Add_MouseEnter({
    if (-not $txtTarget.Focused) {
        [void]$pnlAddons.Focus()
    }
})

$rootLayout.Controls.Add($grpAddons, 0, 2)

# Row 3: Options
$grpOptions = New-Object System.Windows.Forms.GroupBox
$grpOptions.Text = "3. Дополнительные действия"
$grpOptions.Dock = [System.Windows.Forms.DockStyle]::Fill
$grpOptions.AutoSize = $true
$grpOptions.Padding = New-Object System.Windows.Forms.Padding(10, 6, 10, 8)
$grpOptions.Margin = New-Object System.Windows.Forms.Padding(0, 0, 0, 8)

$optFlow = New-Object System.Windows.Forms.FlowLayoutPanel
$optFlow.FlowDirection = [System.Windows.Forms.FlowDirection]::TopDown
$optFlow.WrapContents = $false
$optFlow.AutoSize = $true
$optFlow.Dock = [System.Windows.Forms.DockStyle]::Fill

$chkPip = New-Object System.Windows.Forms.CheckBox
$chkPip.Text = "Установить Python-зависимости во встроенный Python (например, Kandinsky ImageSR)"
$chkPip.AutoSize = $true
$chkPip.Checked = $false
$chkPip.Margin = New-Object System.Windows.Forms.Padding(0, 2, 0, 4)
$optFlow.Controls.Add($chkPip)

$optRow2 = New-Object System.Windows.Forms.FlowLayoutPanel
$optRow2.FlowDirection = [System.Windows.Forms.FlowDirection]::LeftToRight
$optRow2.WrapContents = $true
$optRow2.AutoSize = $true
$optRow2.Margin = New-Object System.Windows.Forms.Padding(0)

$chkDownloadBin = New-Object System.Windows.Forms.CheckBox
$chkDownloadBin.Text = "Докачать бинарники (DLL) из GitHub Releases, если их нет локально"
$chkDownloadBin.AutoSize = $true
$chkDownloadBin.Checked = $true
$chkDownloadBin.Margin = New-Object System.Windows.Forms.Padding(0, 2, 18, 2)
$optRow2.Controls.Add($chkDownloadBin)

$chkSmoke = New-Object System.Windows.Forms.CheckBox
$chkSmoke.Text = "Проверить импорт после установки"
$chkSmoke.AutoSize = $true
$chkSmoke.Checked = $true
$chkSmoke.Margin = New-Object System.Windows.Forms.Padding(0, 2, 0, 2)
$optRow2.Controls.Add($chkSmoke)

$optFlow.Controls.Add($optRow2)
$grpOptions.Controls.Add($optFlow)
$rootLayout.Controls.Add($grpOptions, 0, 3)

# Row 4: Action buttons
$btnGrid = New-Object System.Windows.Forms.TableLayoutPanel
$btnGrid.Dock = [System.Windows.Forms.DockStyle]::Fill
$btnGrid.AutoSize = $true
$btnGrid.ColumnCount = 5
$btnGrid.RowCount = 1
$btnGrid.Margin = New-Object System.Windows.Forms.Padding(0, 0, 0, 8)
[void]$btnGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::AutoSize)))
[void]$btnGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::AutoSize)))
[void]$btnGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::AutoSize)))
[void]$btnGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 100)))
[void]$btnGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::AutoSize)))

$btnInstall = New-Object System.Windows.Forms.Button
$btnInstall.Text = "Установить / Обновить"
$btnInstall.Font = $fontBold
$btnInstall.AutoSize = $true
$btnInstall.MinimumSize = New-Object System.Drawing.Size(185, 34)
$btnInstall.Padding = New-Object System.Windows.Forms.Padding(8, 0, 8, 0)
$btnInstall.Margin = New-Object System.Windows.Forms.Padding(0, 0, 8, 0)
$btnGrid.Controls.Add($btnInstall, 0, 0)

$btnVerify = New-Object System.Windows.Forms.Button
$btnVerify.Text = "Проверить установку"
$btnVerify.AutoSize = $true
$btnVerify.MinimumSize = New-Object System.Drawing.Size(160, 34)
$btnVerify.Padding = New-Object System.Windows.Forms.Padding(6, 0, 6, 0)
$btnVerify.Margin = New-Object System.Windows.Forms.Padding(0, 0, 8, 0)
$btnGrid.Controls.Add($btnVerify, 1, 0)

$btnUninstall = New-Object System.Windows.Forms.Button
$btnUninstall.Text = "Удалить все аддоны"
$btnUninstall.AutoSize = $true
$btnUninstall.MinimumSize = New-Object System.Drawing.Size(155, 34)
$btnUninstall.Padding = New-Object System.Windows.Forms.Padding(6, 0, 6, 0)
$btnUninstall.Margin = New-Object System.Windows.Forms.Padding(0, 0, 8, 0)
$btnGrid.Controls.Add($btnUninstall, 2, 0)

$btnReleases = New-Object System.Windows.Forms.Button
$btnReleases.Text = "GitHub Releases"
$btnReleases.AutoSize = $true
$btnReleases.MinimumSize = New-Object System.Drawing.Size(135, 34)
$btnReleases.Padding = New-Object System.Windows.Forms.Padding(6, 0, 6, 0)
$btnReleases.Margin = New-Object System.Windows.Forms.Padding(0)
$btnGrid.Controls.Add($btnReleases, 4, 0)

$rootLayout.Controls.Add($btnGrid, 0, 4)

# Row 5: Log box
$txtLog = New-Object System.Windows.Forms.TextBox
$txtLog.Multiline = $true
$txtLog.ReadOnly = $true
$txtLog.ScrollBars = "Vertical"
$txtLog.Font = $fontMono
$txtLog.BackColor = [System.Drawing.Color]::FromArgb(24, 24, 28)
$txtLog.ForeColor = [System.Drawing.Color]::FromArgb(230, 230, 235)
$txtLog.Dock = [System.Windows.Forms.DockStyle]::Fill
$txtLog.Margin = New-Object System.Windows.Forms.Padding(0)
$rootLayout.Controls.Add($txtLog, 0, 5)

# ------------------------------------------------------------------ Logic

$script:IsBusy = $false

function Append-Log {
    param([string]$Line)
    if ($txtLog.InvokeRequired) {
        $null = $txtLog.BeginInvoke([Action[string]]{ param($s) Append-Log $s }, $Line)
        return
    }
    $txtLog.AppendText("$Line`r`n")
    $txtLog.SelectionStart = $txtLog.TextLength
    $txtLog.ScrollToCaret()
}

function Set-BusyState {
    param([bool]$Busy)
    $script:IsBusy = $Busy
    $btnBrowse.Enabled = -not $Busy
    $txtTarget.Enabled = -not $Busy
    $valid = Test-ChaiNNerFolder $txtTarget.Text
    $btnInstall.Enabled = (-not $Busy) -and $valid
    $btnVerify.Enabled = (-not $Busy) -and $valid
    $btnUninstall.Enabled = (-not $Busy) -and $valid
}

function Refresh-TargetStatus {
    $folder = $txtTarget.Text.Trim()
    if (-not (Test-ChaiNNerFolder $folder)) {
        $lblTargetStatus.Text = "Укажите папку с распакованным chaiNNer-C (должна содержать resources\src\packages\chaiNNer_pytorch)."
        $lblTargetStatus.ForeColor = [System.Drawing.Color]::DarkOrange
        foreach ($addon in @($PackManifest.addons)) {
            if ([string]$addon.status -eq "ready") {
                $addonStatusLabels[[string]$addon.id].Text = ""
            }
        }
        Set-BusyState -Busy $script:IsBusy
        return
    }

    $status = Get-TargetStatus -FolderPath $folder
    if ($null -eq $status) {
        $lblTargetStatus.Text = "Папка chaiNNer-C найдена, но статус прочитать не удалось."
        $lblTargetStatus.ForeColor = [System.Drawing.Color]::DarkOrange
        Set-BusyState -Busy $script:IsBusy
        return
    }

    Save-LastTarget -Folder $folder
    $pyText = if ($status.embedded_python) { "встроенный Python найден" } else { "встроенный Python не найден" }
    $lblTargetStatus.Text = "OK: найден chaiNNer-C ($($status.layout_kind), $pyText)"
    $lblTargetStatus.ForeColor = [System.Drawing.Color]::DarkGreen

    foreach ($item in @($status.addons)) {
        $id = [string]$item.id
        if (-not $addonStatusLabels.ContainsKey($id)) { continue }
        if ([string]$item.status -ne "ready") { continue }
        if ($item.installed) {
            $binTag = if ($item.has_binary -eq $true) { " + DLL" } elseif ($item.has_binary -eq $false) { " (без DLL)" } else { "" }
            $addonStatusLabels[$id].Text = "Установлен$binTag"
            $addonStatusLabels[$id].ForeColor = [System.Drawing.Color]::DarkGreen
        } else {
            $addonStatusLabels[$id].Text = "Не установлен"
            $addonStatusLabels[$id].ForeColor = [System.Drawing.Color]::DimGray
        }
    }
    Update-AddonCardWidths
    Set-BusyState -Busy $script:IsBusy
}

function Invoke-InstallerAsync {
    param(
        [string[]]$Arguments,
        [string]$ActionLabel
    )
    if ($script:IsBusy) { return }
    Set-BusyState -Busy $true
    Append-Log "=== $ActionLabel ==="

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "powershell.exe"
    $quotedArgs = @(
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", "`"$InstallerScript`""
    ) + $Arguments
    $psi.Arguments = ($quotedArgs -join " ")
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [System.Text.Encoding]::UTF8

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    $proc.EnableRaisingEvents = $true

    $onData = {
        if ($null -ne $EventArgs.Data) {
            Append-Log $EventArgs.Data
        }
    }
    Register-ObjectEvent -InputObject $proc -EventName OutputDataReceived -Action $onData | Out-Null
    Register-ObjectEvent -InputObject $proc -EventName ErrorDataReceived -Action $onData | Out-Null

    $onExit = {
        $exitCode = $Sender.ExitCode
        $form.BeginInvoke([Action[int]]{
            param($code)
            if ($code -eq 0) {
                Append-Log "[ГОТОВО] Операция успешно завершена."
            } else {
                Append-Log "[ОШИБКА] Завершено с кодом $code."
            }
            Set-BusyState -Busy $false
            Refresh-TargetStatus
        }, $exitCode) | Out-Null
        $Sender.Dispose()
    }
    Register-ObjectEvent -InputObject $proc -EventName Exited -Action $onExit | Out-Null

    [void]$proc.Start()
    $proc.BeginOutputReadLine()
    $proc.BeginErrorReadLine()
}

# Event wiring
$btnBrowse.Add_Click({
    $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
    $dialog.Description = "Выберите папку с распакованным chaiNNer-C (Rift73)"
    if (Test-Path -LiteralPath $txtTarget.Text -PathType Container) {
        $dialog.SelectedPath = $txtTarget.Text
    }
    if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
        $txtTarget.Text = $dialog.SelectedPath
        Refresh-TargetStatus
    }
})

$txtTarget.Add_Leave({ Refresh-TargetStatus })
$form.Add_Shown({ Update-AddonCardWidths })

$btnInstall.Add_Click({
    $folder = $txtTarget.Text.Trim()
    $selectedIds = @()
    foreach ($entry in $addonCheckboxes.GetEnumerator()) {
        if ($entry.Value.Enabled -and $entry.Value.Checked) {
            $selectedIds += [string]$entry.Key
        }
    }
    if ($selectedIds.Count -eq 0) {
        [System.Windows.Forms.MessageBox]::Show(
            "Выберите хотя бы один готовый аддон.",
            "chaiNNer-C Addons",
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Information
        ) | Out-Null
        return
    }
    $argsList = @("-Target", "`"$folder`"", "-Addons", ($selectedIds -join ","))
    if ($chkPip.Checked) { $argsList += "-InstallPip" }
    if ($chkDownloadBin.Checked) { $argsList += "-DownloadBinaries" }
    if ($chkSmoke.Checked) { $argsList += "-SmokeTest" }
    Invoke-InstallerAsync -Arguments $argsList -ActionLabel "Установка аддонов ($($selectedIds -join ', '))"
})

$btnVerify.Add_Click({
    $folder = $txtTarget.Text.Trim()
    Invoke-InstallerAsync -Arguments @("-Target", "`"$folder`"", "-VerifyOnly") -ActionLabel "Проверка установленных аддонов"
})

$btnUninstall.Add_Click({
    $folder = $txtTarget.Text.Trim()
    $confirm = [System.Windows.Forms.MessageBox]::Show(
        "Удалить все установленные аддоны из:`n$folder`n`nФайлы самого chaiNNer-C затронуты не будут.",
        "Удаление аддонов",
        [System.Windows.Forms.MessageBoxButtons]::YesNo,
        [System.Windows.Forms.MessageBoxIcon]::Question
    )
    if ($confirm -eq [System.Windows.Forms.DialogResult]::Yes) {
        Invoke-InstallerAsync -Arguments @("-Target", "`"$folder`"", "-Uninstall") -ActionLabel "Удаление всех аддонов"
    }
})

$btnReleases.Add_Click({
    if (-not [string]::IsNullOrWhiteSpace($RepoSlug)) {
        Start-Process "https://github.com/$RepoSlug/releases"
    }
})

# Initialize
$initialTarget = Find-DefaultChaiNNerTarget
if (-not [string]::IsNullOrWhiteSpace($initialTarget)) {
    $txtTarget.Text = $initialTarget
}
Update-AddonCardWidths
Refresh-TargetStatus
Append-Log "Менеджер готов. Выберите папку chaiNNer-C и нажмите «Установить / Обновить»."

if ($CheckOnly) {
    Write-Output "MANAGER_GUI_OK ready_addons=$($addonCheckboxes.Count) detected_target=$initialTarget"
    $form.Dispose()
    exit 0
}

[void]$form.ShowDialog()
$form.Dispose()
