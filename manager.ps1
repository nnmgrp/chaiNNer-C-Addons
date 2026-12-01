<#
.SYNOPSIS
    Modern WPF GUI manager for chaiNNer-C-Addons (DirectX hardware-accelerated,
    flicker-free, DPI/AA-crisp, zero external dependencies on Windows 10/11).
#>
[CmdletBinding()]
param(
    [string]$Target,
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Add-Type -AssemblyName PresentationFramework
Add-Type -AssemblyName PresentationCore
Add-Type -AssemblyName WindowsBase
Add-Type -AssemblyName System.Windows.Forms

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
    if ([string]::IsNullOrWhiteSpace($Folder)) { return }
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
    if (-not (Test-ChaiNNerFolder $FolderPath)) { return $null }
    try {
        $jsonText = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $InstallerScript -Target $FolderPath -CheckStatus 2>$null
        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace(($jsonText -join ""))) {
            return (($jsonText -join "`n") | ConvertFrom-Json)
        }
    } catch {
    }
    return $null
}

function New-Brush {
    param([string]$Hex)
    return ([System.Windows.Media.BrushConverter]::new()).ConvertFromString($Hex)
}

# ------------------------------------------------------------------ WPF XAML UI

[xml]$xaml = @"
<Window
    xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
    xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
    Title="chaiNNer-C Addons Manager"
    Width="840" Height="740"
    MinWidth="680" MinHeight="620"
    WindowStartupLocation="CenterScreen"
    Background="#161920"
    Foreground="#E6EAF2"
    FontFamily="Segoe UI"
    FontSize="13"
    UseLayoutRounding="True"
    SnapsToDevicePixels="True"
    TextOptions.TextFormattingMode="Display"
    TextOptions.TextRenderingMode="ClearType">

    <Window.Resources>
        <Style TargetType="Button">
            <Setter Property="Background" Value="#252A36"/>
            <Setter Property="Foreground" Value="#E6EAF2"/>
            <Setter Property="BorderBrush" Value="#363D4E"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="Padding" Value="14,7"/>
            <Setter Property="Cursor" Value="Hand"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="Button">
                        <Border x:Name="Bd"
                                Background="{TemplateBinding Background}"
                                BorderBrush="{TemplateBinding BorderBrush}"
                                BorderThickness="{TemplateBinding BorderThickness}"
                                CornerRadius="6"
                                Padding="{TemplateBinding Padding}">
                            <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsMouseOver" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#2F3646"/>
                                <Setter TargetName="Bd" Property="BorderBrush" Value="#4B556B"/>
                            </Trigger>
                            <Trigger Property="IsPressed" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#1E232E"/>
                            </Trigger>
                            <Trigger Property="IsEnabled" Value="False">
                                <Setter TargetName="Bd" Property="Opacity" Value="0.45"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>

        <Style x:Key="PrimaryButton" TargetType="Button" BasedOn="{StaticResource {x:Type Button}}">
            <Setter Property="Background" Value="#2563EB"/>
            <Setter Property="BorderBrush" Value="#3B82F6"/>
            <Setter Property="Foreground" Value="#FFFFFF"/>
            <Setter Property="FontWeight" Value="SemiBold"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="Button">
                        <Border x:Name="Bd"
                                Background="{TemplateBinding Background}"
                                BorderBrush="{TemplateBinding BorderBrush}"
                                BorderThickness="{TemplateBinding BorderThickness}"
                                CornerRadius="6"
                                Padding="{TemplateBinding Padding}">
                            <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsMouseOver" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#3B82F6"/>
                            </Trigger>
                            <Trigger Property="IsPressed" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#1D4ED8"/>
                            </Trigger>
                            <Trigger Property="IsEnabled" Value="False">
                                <Setter TargetName="Bd" Property="Opacity" Value="0.45"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>

        <Style TargetType="CheckBox">
            <Setter Property="Foreground" Value="#E6EAF2"/>
            <Setter Property="VerticalContentAlignment" Value="Center"/>
            <Setter Property="Cursor" Value="Hand"/>
        </Style>
    </Window.Resources>

    <Grid Margin="18">
        <Grid.RowDefinitions>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="*" MinHeight="220"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="155" MinHeight="110"/>
        </Grid.RowDefinitions>

        <!-- Row 0: Header -->
        <StackPanel Grid.Row="0" Margin="0,0,0,14">
            <TextBlock Text="chaiNNer-C Addons Manager" FontSize="20" FontWeight="SemiBold" Foreground="#F3F6FC"/>
            <TextBlock Text="Аддитивный установщик поверх портативной сборки Rift73 v0.3.14+ — оригинальные файлы не изменяются."
                       Foreground="#94A0B8" FontSize="12.5" Margin="0,3,0,0" TextWrapping="Wrap"/>
        </StackPanel>

        <!-- Row 1: Target folder -->
        <Border Grid.Row="1" Background="#1D212B" BorderBrush="#2D3342" BorderThickness="1" CornerRadius="8" Padding="14" Margin="0,0,0,12">
            <Grid>
                <Grid.RowDefinitions>
                    <RowDefinition Height="Auto"/>
                    <RowDefinition Height="Auto"/>
                    <RowDefinition Height="Auto"/>
                </Grid.RowDefinitions>
                <Grid.ColumnDefinitions>
                    <ColumnDefinition Width="*"/>
                    <ColumnDefinition Width="Auto"/>
                </Grid.ColumnDefinitions>

                <TextBlock Grid.Row="0" Grid.ColumnSpan="2" Text="1. Папка с chaiNNer-C (портативная сборка Rift73)"
                           FontWeight="SemiBold" Foreground="#CFD6E6" Margin="0,0,0,8"/>

                <TextBox x:Name="TxtTarget" Grid.Row="1" Grid.Column="0"
                         Background="#12151B" Foreground="#E6EAF2" BorderBrush="#343B4D" BorderThickness="1"
                         Padding="10,6" VerticalContentAlignment="Center" Margin="0,0,10,0"/>
                <Button x:Name="BtnBrowse" Grid.Row="1" Grid.Column="1" Content="Обзор..." MinWidth="96"/>

                <TextBlock x:Name="LblTargetStatus" Grid.Row="2" Grid.ColumnSpan="2"
                           FontSize="12" Margin="0,8,0,0" TextWrapping="Wrap"/>
            </Grid>
        </Border>

        <!-- Row 2: Addons list -->
        <Border Grid.Row="2" Background="#1D212B" BorderBrush="#2D3342" BorderThickness="1" CornerRadius="8" Padding="14,12" Margin="0,0,0,12">
            <Grid>
                <Grid.RowDefinitions>
                    <RowDefinition Height="Auto"/>
                    <RowDefinition Height="*"/>
                </Grid.RowDefinitions>

                <TextBlock Grid.Row="0" Text="2. Выберите аддоны (из addons.json)"
                           FontWeight="SemiBold" Foreground="#CFD6E6" Margin="0,0,0,10"/>

                <ScrollViewer Grid.Row="1"
                              VerticalScrollBarVisibility="Auto"
                              HorizontalScrollBarVisibility="Disabled"
                              CanContentScroll="False"
                              PanningMode="VerticalOnly">
                    <StackPanel x:Name="AddonsHost" Margin="0,0,6,0"/>
                </ScrollViewer>
            </Grid>
        </Border>

        <!-- Row 3: Options -->
        <Border Grid.Row="3" Background="#1D212B" BorderBrush="#2D3342" BorderThickness="1" CornerRadius="8" Padding="14,10" Margin="0,0,0,12">
            <StackPanel>
                <TextBlock Text="3. Дополнительные действия" FontWeight="SemiBold" Foreground="#CFD6E6" Margin="0,0,0,8"/>
                <CheckBox x:Name="ChkPip" Margin="0,0,0,6"
                          Content="Установить Python-зависимости во встроенный Python (например, Kandinsky ImageSR)"/>
                <WrapPanel>
                    <CheckBox x:Name="ChkDownloadBin" IsChecked="True" Margin="0,0,22,2"
                              Content="Докачать бинарники (DLL) из GitHub Releases, если их нет локально"/>
                    <CheckBox x:Name="ChkSmoke" IsChecked="True" Margin="0,0,0,2"
                              Content="Проверить импорт после установки"/>
                </WrapPanel>
            </StackPanel>
        </Border>

        <!-- Row 4: Action buttons -->
        <Grid Grid.Row="4" Margin="0,0,0,12">
            <Grid.ColumnDefinitions>
                <ColumnDefinition Width="Auto"/>
                <ColumnDefinition Width="Auto"/>
                <ColumnDefinition Width="Auto"/>
                <ColumnDefinition Width="*"/>
                <ColumnDefinition Width="Auto"/>
            </Grid.ColumnDefinitions>

            <Button x:Name="BtnInstall" Grid.Column="0" Style="{StaticResource PrimaryButton}"
                    Content="Установить / Обновить" Margin="0,0,10,0" MinWidth="185"/>
            <Button x:Name="BtnVerify" Grid.Column="1" Content="Проверить установку" Margin="0,0,10,0" MinWidth="160"/>
            <Button x:Name="BtnUninstall" Grid.Column="2" Content="Удалить все аддоны" Margin="0,0,10,0" MinWidth="155"/>
            <Button x:Name="BtnReleases" Grid.Column="4" Content="GitHub Releases" MinWidth="135"/>
        </Grid>

        <!-- Row 5: Output log -->
        <Border Grid.Row="5" Background="#101218" BorderBrush="#2D3342" BorderThickness="1" CornerRadius="8" Padding="4">
            <TextBox x:Name="TxtLog"
                     IsReadOnly="True"
                     TextWrapping="Wrap"
                     AcceptsReturn="True"
                     VerticalScrollBarVisibility="Auto"
                     Background="Transparent"
                     Foreground="#D5DCE8"
                     BorderThickness="0"
                     FontFamily="Consolas"
                     FontSize="12"
                     Padding="8"/>
        </Border>
    </Grid>
</Window>
"@

$reader = New-Object System.Xml.XmlNodeReader $xaml
$window = [Windows.Markup.XamlReader]::Load($reader)

$txtTarget = $window.FindName("TxtTarget")
$btnBrowse = $window.FindName("BtnBrowse")
$lblTargetStatus = $window.FindName("LblTargetStatus")
$addonsHost = $window.FindName("AddonsHost")
$chkPip = $window.FindName("ChkPip")
$chkDownloadBin = $window.FindName("ChkDownloadBin")
$chkSmoke = $window.FindName("ChkSmoke")
$btnInstall = $window.FindName("BtnInstall")
$btnVerify = $window.FindName("BtnVerify")
$btnUninstall = $window.FindName("BtnUninstall")
$btnReleases = $window.FindName("BtnReleases")
$txtLog = $window.FindName("TxtLog")

# Populate addon cards dynamically from addons.json
$addonCheckboxes = @{}
$addonStatusBadges = @{}

$brushReadyBg = New-Brush "#232938"
$brushReadyBorder = New-Brush "#33415C"
$brushPlannedBg = New-Brush "#191C24"
$brushPlannedBorder = New-Brush "#262B38"
$brushTextPrimary = New-Brush "#EEF2FA"
$brushTextMuted = New-Brush "#8E99B0"
$brushTextDim = New-Brush "#6B7387"
$brushBadgeOk = New-Brush "#4ADE80"
$brushBadgeWarn = New-Brush "#FBBF24"
$brushBadgeNeutral = New-Brush "#94A3B8"

foreach ($addon in @($PackManifest.addons)) {
    $id = [string]$addon.id
    $isReady = ([string]$addon.status -eq "ready")

    $card = New-Object System.Windows.Controls.Border
    $card.Background = if ($isReady) { $brushReadyBg } else { $brushPlannedBg }
    $card.BorderBrush = if ($isReady) { $brushReadyBorder } else { $brushPlannedBorder }
    $card.BorderThickness = New-Object System.Windows.Thickness(1)
    $card.CornerRadius = New-Object System.Windows.CornerRadius(6)
    $card.Padding = New-Object System.Windows.Thickness(12, 10, 12, 10)
    $card.Margin = New-Object System.Windows.Thickness(0, 0, 0, 8)

    $grid = New-Object System.Windows.Controls.Grid
    $col0 = New-Object System.Windows.Controls.ColumnDefinition
    $col0.Width = New-Object System.Windows.GridLength(1, [System.Windows.GridUnitType]::Star)
    $col1 = New-Object System.Windows.Controls.ColumnDefinition
    $col1.Width = [System.Windows.GridLength]::Auto
    [void]$grid.ColumnDefinitions.Add($col0)
    [void]$grid.ColumnDefinitions.Add($col1)

    $row0 = New-Object System.Windows.Controls.RowDefinition
    $row0.Height = [System.Windows.GridLength]::Auto
    $row1 = New-Object System.Windows.Controls.RowDefinition
    $row1.Height = [System.Windows.GridLength]::Auto
    [void]$grid.RowDefinitions.Add($row0)
    [void]$grid.RowDefinitions.Add($row1)

    $chk = New-Object System.Windows.Controls.CheckBox
    $chk.IsEnabled = $isReady
    $chk.IsChecked = ($isReady -and ([bool]$addon.enabled_by_default))
    $chk.Foreground = if ($isReady) { $brushTextPrimary } else { $brushTextDim }
    $chk.FontWeight = if ($isReady) { [System.Windows.FontWeights]::SemiBold } else { [System.Windows.FontWeights]::Normal }
    $stageTag = if ($isReady) { "Этап $($addon.stage)" } else { "Скоро — Этап $($addon.stage)" }
    $chkText = New-Object System.Windows.Controls.TextBlock
    $chkText.Text = "[$stageTag] $($addon.title)"
    $chkText.TextWrapping = [System.Windows.TextWrapping]::Wrap
    $chk.Content = $chkText
    $chk.Tag = $id
    [System.Windows.Controls.Grid]::SetRow($chk, 0)
    [System.Windows.Controls.Grid]::SetColumn($chk, 0)
    [void]$grid.Children.Add($chk)
    $addonCheckboxes[$id] = $chk

    $badge = New-Object System.Windows.Controls.TextBlock
    $badge.Text = if ($isReady) { "" } else { "В планах" }
    $badge.Foreground = $brushTextDim
    $badge.FontSize = 12
    $badge.VerticalAlignment = [System.Windows.VerticalAlignment]::Center
    $badge.Margin = New-Object System.Windows.Thickness(12, 0, 0, 0)
    [System.Windows.Controls.Grid]::SetRow($badge, 0)
    [System.Windows.Controls.Grid]::SetColumn($badge, 1)
    [void]$grid.Children.Add($badge)
    $addonStatusBadges[$id] = $badge

    $descText = if ($addon.PSObject.Properties["description"]) { [string]$addon.description } else { "" }
    if (-not [string]::IsNullOrWhiteSpace($descText)) {
        $desc = New-Object System.Windows.Controls.TextBlock
        $desc.Text = $descText
        $desc.Foreground = if ($isReady) { $brushTextMuted } else { $brushTextDim }
        $desc.FontSize = 12
        $desc.TextWrapping = [System.Windows.TextWrapping]::Wrap
        $desc.Margin = New-Object System.Windows.Thickness(22, 5, 0, 0)
        [System.Windows.Controls.Grid]::SetRow($desc, 1)
        [System.Windows.Controls.Grid]::SetColumn($desc, 0)
        [System.Windows.Controls.Grid]::SetColumnSpan($desc, 2)
        [void]$grid.Children.Add($desc)
    }

    $card.Child = $grid
    [void]$addonsHost.Children.Add($card)
}

# ------------------------------------------------------------------ Logic

$script:IsBusy = $false

function Append-Log {
    param([string]$Line)
    $null = $window.Dispatcher.BeginInvoke([Action[string]]{
        param($s)
        $txtLog.AppendText("$s`r`n")
        $txtLog.ScrollToEnd()
    }, $Line)
}

function Set-BusyState {
    param([bool]$Busy)
    $script:IsBusy = $Busy
    $btnBrowse.IsEnabled = -not $Busy
    $txtTarget.IsEnabled = -not $Busy
    $valid = Test-ChaiNNerFolder $txtTarget.Text.Trim()
    $btnInstall.IsEnabled = (-not $Busy) -and $valid
    $btnVerify.IsEnabled = (-not $Busy) -and $valid
    $btnUninstall.IsEnabled = (-not $Busy) -and $valid
}

function Refresh-TargetStatus {
    $folder = $txtTarget.Text.Trim()
    if (-not (Test-ChaiNNerFolder $folder)) {
        $lblTargetStatus.Text = "Укажите папку с распакованным chaiNNer-C (должна содержать resources\src\packages\chaiNNer_pytorch)."
        $lblTargetStatus.Foreground = $brushBadgeWarn
        foreach ($addon in @($PackManifest.addons)) {
            if ([string]$addon.status -eq "ready") {
                $addonStatusBadges[[string]$addon.id].Text = ""
            }
        }
        Set-BusyState -Busy $script:IsBusy
        return
    }

    $status = Get-TargetStatus -FolderPath $folder
    if ($null -eq $status) {
        $lblTargetStatus.Text = "Папка chaiNNer-C найдена, но статус прочитать не удалось."
        $lblTargetStatus.Foreground = $brushBadgeWarn
        Set-BusyState -Busy $script:IsBusy
        return
    }

    Save-LastTarget -Folder $folder
    $pyText = if ($status.embedded_python) { "встроенный Python найден" } else { "встроенный Python не найден" }
    $lblTargetStatus.Text = "OK: найден chaiNNer-C ($($status.layout_kind), $pyText)"
    $lblTargetStatus.Foreground = $brushBadgeOk

    foreach ($item in @($status.addons)) {
        $id = [string]$item.id
        if (-not $addonStatusBadges.ContainsKey($id)) { continue }
        if ([string]$item.status -ne "ready") { continue }
        if ($item.installed) {
            $binTag = if ($item.has_binary -eq $true) { " + DLL" } elseif ($item.has_binary -eq $false) { " (без DLL)" } else { "" }
            $addonStatusBadges[$id].Text = "Установлен$binTag"
            $addonStatusBadges[$id].Foreground = $brushBadgeOk
        } else {
            $addonStatusBadges[$id].Text = "Не установлен"
            $addonStatusBadges[$id].Foreground = $brushBadgeNeutral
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
        $null = $window.Dispatcher.BeginInvoke([Action[int]]{
            param($code)
            if ($code -eq 0) {
                Append-Log "[ГОТОВО] Операция успешно завершена."
            } else {
                Append-Log "[ОШИБКА] Завершено с кодом $code."
            }
            Set-BusyState -Busy $false
            Refresh-TargetStatus
        }, $exitCode)
        $Sender.Dispose()
    }
    Register-ObjectEvent -InputObject $proc -EventName Exited -Action $onExit | Out-Null

    [void]$proc.Start()
    $proc.BeginOutputReadLine()
    $proc.BeginErrorReadLine()
}

# Events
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

$txtTarget.Add_LostFocus({ Refresh-TargetStatus })

$btnInstall.Add_Click({
    $folder = $txtTarget.Text.Trim()
    $selectedIds = @()
    foreach ($entry in $addonCheckboxes.GetEnumerator()) {
        if ($entry.Value.IsEnabled -and ($entry.Value.IsChecked -eq $true)) {
            $selectedIds += [string]$entry.Key
        }
    }
    if ($selectedIds.Count -eq 0) {
        [System.Windows.MessageBox]::Show(
            "Выберите хотя бы один готовый аддон.",
            "chaiNNer-C Addons",
            [System.Windows.MessageBoxButton]::OK,
            [System.Windows.MessageBoxImage]::Information
        ) | Out-Null
        return
    }
    $argsList = @("-Target", "`"$folder`"", "-Addons", ($selectedIds -join ","))
    if ($chkPip.IsChecked -eq $true) { $argsList += "-InstallPip" }
    if ($chkDownloadBin.IsChecked -eq $true) { $argsList += "-DownloadBinaries" }
    if ($chkSmoke.IsChecked -eq $true) { $argsList += "-SmokeTest" }
    Invoke-InstallerAsync -Arguments $argsList -ActionLabel "Установка аддонов ($($selectedIds -join ', '))"
})

$btnVerify.Add_Click({
    $folder = $txtTarget.Text.Trim()
    Invoke-InstallerAsync -Arguments @("-Target", "`"$folder`"", "-VerifyOnly") -ActionLabel "Проверка установленных аддонов"
})

$btnUninstall.Add_Click({
    $folder = $txtTarget.Text.Trim()
    $confirm = [System.Windows.MessageBox]::Show(
        "Удалить все установленные аддоны из:`n$folder`n`nФайлы самого chaiNNer-C затронуты не будут.",
        "Удаление аддонов",
        [System.Windows.MessageBoxButton]::YesNo,
        [System.Windows.MessageBoxImage]::Question
    )
    if ($confirm -eq [System.Windows.MessageBoxResult]::Yes) {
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
$txtLog.AppendText("Менеджер готов. Выберите папку chaiNNer-C и нажмите «Установить / Обновить».`r`n")

if ($CheckOnly) {
    Write-Output "MANAGER_GUI_OK ready_addons=$($addonCheckboxes.Count) detected_target=$initialTarget"
    exit 0
}

[void]$window.ShowDialog()
