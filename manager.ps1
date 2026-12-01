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

try {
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
$fontMono = New-Object System.Drawing.Font("Consolas", 9)

$form = New-Object System.Windows.Forms.Form
$form.Text = "chaiNNer-C Addons Manager"
$form.Size = New-Object System.Drawing.Size(760, 640)
$form.MinimumSize = New-Object System.Drawing.Size(680, 560)
$form.StartPosition = "CenterScreen"
$form.Font = $fontRegular

# Header
$lblTitle = New-Object System.Windows.Forms.Label
$lblTitle.Text = "chaiNNer-C Addons Manager (для Rift73 v0.3.14+)"
$lblTitle.Font = $fontTitle
$lblTitle.Location = New-Object System.Drawing.Point(16, 12)
$lblTitle.AutoSize = $true
$form.Controls.Add($lblTitle)

$lblSub = New-Object System.Windows.Forms.Label
$lblSub.Text = "Аддитивная установка поверх портативной сборки — оригинальные файлы chaiNNer-C не изменяются."
$lblSub.ForeColor = [System.Drawing.Color]::DimGray
$lblSub.Location = New-Object System.Drawing.Point(16, 38)
$lblSub.AutoSize = $true
$form.Controls.Add($lblSub)

# Target folder picker
$grpTarget = New-Object System.Windows.Forms.GroupBox
$grpTarget.Text = "1. Папка с chaiNNer-C (портативная сборка Rift73)"
$grpTarget.Location = New-Object System.Drawing.Point(16, 66)
$grpTarget.Size = New-Object System.Drawing.Size(712, 84)
$grpTarget.Anchor = "Top, Left, Right"
$form.Controls.Add($grpTarget)

$txtTarget = New-Object System.Windows.Forms.TextBox
$txtTarget.Location = New-Object System.Drawing.Point(12, 24)
$txtTarget.Size = New-Object System.Drawing.Size(580, 24)
$txtTarget.Anchor = "Top, Left, Right"
$grpTarget.Controls.Add($txtTarget)

$btnBrowse = New-Object System.Windows.Forms.Button
$btnBrowse.Text = "Обзор..."
$btnBrowse.Location = New-Object System.Drawing.Point(600, 22)
$btnBrowse.Size = New-Object System.Drawing.Size(100, 28)
$btnBrowse.Anchor = "Top, Right"
$grpTarget.Controls.Add($btnBrowse)

$lblTargetStatus = New-Object System.Windows.Forms.Label
$lblTargetStatus.Location = New-Object System.Drawing.Point(12, 54)
$lblTargetStatus.Size = New-Object System.Drawing.Size(688, 22)
$lblTargetStatus.Anchor = "Top, Left, Right"
$grpTarget.Controls.Add($lblTargetStatus)

# Addons checklist
$grpAddons = New-Object System.Windows.Forms.GroupBox
$grpAddons.Text = "2. Выберите аддоны (из addons.json)"
$grpAddons.Location = New-Object System.Drawing.Point(16, 158)
$grpAddons.Size = New-Object System.Drawing.Size(712, 182)
$grpAddons.Anchor = "Top, Left, Right"
$form.Controls.Add($grpAddons)

$pnlAddons = New-Object System.Windows.Forms.Panel
$pnlAddons.Location = New-Object System.Drawing.Point(10, 22)
$pnlAddons.Size = New-Object System.Drawing.Size(692, 150)
$pnlAddons.AutoScroll = $true
$pnlAddons.Anchor = "Top, Left, Right, Bottom"
$grpAddons.Controls.Add($pnlAddons)

$addonCheckboxes = @{}
$addonStatusLabels = @{}
$yPos = 4
foreach ($addon in @($PackManifest.addons)) {
    $id = [string]$addon.id
    $isReady = ([string]$addon.status -eq "ready")

    $chk = New-Object System.Windows.Forms.CheckBox
    $chk.Location = New-Object System.Drawing.Point(4, $yPos)
    $chk.Size = New-Object System.Drawing.Size(520, 22)
    $chk.Font = if ($isReady) { $fontBold } else { $fontRegular }
    $chk.Enabled = $isReady
    $chk.Checked = $isReady -and ([bool]$addon.enabled_by_default)
    $stageTag = if ($isReady) { "Этап $($addon.stage)" } else { "Скоро — Этап $($addon.stage)" }
    $chk.Text = "[$stageTag] $($addon.title)"
    $chk.Tag = $id
    $pnlAddons.Controls.Add($chk)
    $addonCheckboxes[$id] = $chk

    $lblSt = New-Object System.Windows.Forms.Label
    $lblSt.Location = New-Object System.Drawing.Point(528, ($yPos + 2))
    $lblSt.Size = New-Object System.Drawing.Size(142, 20)
    $lblSt.TextAlign = "MiddleRight"
    $lblSt.Text = if ($isReady) { "" } else { "В планах" }
    $lblSt.ForeColor = [System.Drawing.Color]::Gray
    $pnlAddons.Controls.Add($lblSt)
    $addonStatusLabels[$id] = $lblSt

    $yPos += 22
    $descText = if ($addon.PSObject.Properties["description"]) { [string]$addon.description } else { "" }
    if (-not [string]::IsNullOrWhiteSpace($descText)) {
        $lblDesc = New-Object System.Windows.Forms.Label
        $lblDesc.Location = New-Object System.Drawing.Point(24, $yPos)
        $lblDesc.Size = New-Object System.Drawing.Size(646, 28)
        $lblDesc.ForeColor = [System.Drawing.Color]::DimGray
        $lblDesc.Text = $descText
        $pnlAddons.Controls.Add($lblDesc)
        $yPos += 32
    } else {
        $yPos += 6
    }
}

# Options
$grpOptions = New-Object System.Windows.Forms.GroupBox
$grpOptions.Text = "3. Дополнительные действия"
$grpOptions.Location = New-Object System.Drawing.Point(16, 348)
$grpOptions.Size = New-Object System.Drawing.Size(712, 82)
$grpOptions.Anchor = "Top, Left, Right"
$form.Controls.Add($grpOptions)

$chkPip = New-Object System.Windows.Forms.CheckBox
$chkPip.Text = "Установить Python-зависимости во встроенный Python (например, Kandinsky ImageSR)"
$chkPip.Location = New-Object System.Drawing.Point(12, 22)
$chkPip.Size = New-Object System.Drawing.Size(680, 22)
$chkPip.Checked = $false
$grpOptions.Controls.Add($chkPip)

$chkDownloadBin = New-Object System.Windows.Forms.CheckBox
$chkDownloadBin.Text = "Докачать бинарники (DLL) из GitHub Releases, если их нет локально"
$chkDownloadBin.Location = New-Object System.Drawing.Point(12, 48)
$chkDownloadBin.Size = New-Object System.Drawing.Size(430, 22)
$chkDownloadBin.Checked = $true
$grpOptions.Controls.Add($chkDownloadBin)

$chkSmoke = New-Object System.Windows.Forms.CheckBox
$chkSmoke.Text = "Проверить импорт после установки"
$chkSmoke.Location = New-Object System.Drawing.Point(452, 48)
$chkSmoke.Size = New-Object System.Drawing.Size(248, 22)
$chkSmoke.Checked = $true
$grpOptions.Controls.Add($chkSmoke)

# Action buttons
$btnInstall = New-Object System.Windows.Forms.Button
$btnInstall.Text = "Установить / Обновить"
$btnInstall.Font = $fontBold
$btnInstall.Location = New-Object System.Drawing.Point(16, 440)
$btnInstall.Size = New-Object System.Drawing.Size(195, 34)
$form.Controls.Add($btnInstall)

$btnVerify = New-Object System.Windows.Forms.Button
$btnVerify.Text = "Проверить установку"
$btnVerify.Location = New-Object System.Drawing.Point(220, 440)
$btnVerify.Size = New-Object System.Drawing.Size(165, 34)
$form.Controls.Add($btnVerify)

$btnUninstall = New-Object System.Windows.Forms.Button
$btnUninstall.Text = "Удалить все аддоны"
$btnUninstall.Location = New-Object System.Drawing.Point(394, 440)
$btnUninstall.Size = New-Object System.Drawing.Size(160, 34)
$form.Controls.Add($btnUninstall)

$btnReleases = New-Object System.Windows.Forms.Button
$btnReleases.Text = "GitHub Releases"
$btnReleases.Location = New-Object System.Drawing.Point(568, 440)
$btnReleases.Size = New-Object System.Drawing.Size(160, 34)
$btnReleases.Anchor = "Top, Right"
$form.Controls.Add($btnReleases)

# Log box
$txtLog = New-Object System.Windows.Forms.TextBox
$txtLog.Multiline = $true
$txtLog.ReadOnly = $true
$txtLog.ScrollBars = "Vertical"
$txtLog.Font = $fontMono
$txtLog.BackColor = [System.Drawing.Color]::FromArgb(24, 24, 28)
$txtLog.ForeColor = [System.Drawing.Color]::FromArgb(230, 230, 235)
$txtLog.Location = New-Object System.Drawing.Point(16, 484)
$txtLog.Size = New-Object System.Drawing.Size(712, 108)
$txtLog.Anchor = "Top, Bottom, Left, Right"
$form.Controls.Add($txtLog)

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
    $btnInstall.Enabled = (-not $Busy) -and (Test-ChaiNNerFolder $txtTarget.Text)
    $btnVerify.Enabled = (-not $Busy) -and (Test-ChaiNNerFolder $txtTarget.Text)
    $btnUninstall.Enabled = (-not $Busy) -and (Test-ChaiNNerFolder $txtTarget.Text)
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
Refresh-TargetStatus
Append-Log "Менеджер готов. Выберите папку chaiNNer-C и нажмите «Установить / Обновить»."

if ($CheckOnly) {
    Write-Output "MANAGER_GUI_OK ready_addons=$($addonCheckboxes.Count) detected_target=$initialTarget"
    $form.Dispose()
    exit 0
}

[void]$form.ShowDialog()
$form.Dispose()
