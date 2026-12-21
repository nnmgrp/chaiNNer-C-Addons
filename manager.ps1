<#
.SYNOPSIS
    Modern WPF GUI manager for chaiNNer-C-Addons (DirectX hardware-accelerated,
    flicker-free, DPI/AA-crisp, non-blocking async runner with live log & cancel).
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

# Native C# process runner so OutputDataReceived / Exited NEVER depend on the
# PowerShell Runspace event queue (which is paused during Window.ShowDialog()).
Add-Type -TypeDefinition @"
using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Text;

public sealed class AddonProcessRunner : IDisposable {
    private readonly Process _proc;
    private readonly ConcurrentQueue<string> _lines = new ConcurrentQueue<string>();
    private readonly object _fileLock = new object();
    private readonly string _logPath;
    private volatile bool _exited = false;
    private volatile bool _cancelled = false;
    private int _exitCode = -1;

    public bool HasExited { get { return _exited; } }
    public bool WasCancelled { get { return _cancelled; } }
    public int ExitCode { get { return _exitCode; } }

    public AddonProcessRunner(string fileName, string arguments, string logPath) {
        _logPath = logPath;
        if (!string.IsNullOrEmpty(_logPath)) {
            string dir = Path.GetDirectoryName(_logPath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        }

        _proc = new Process();
        _proc.StartInfo.FileName = fileName;
        _proc.StartInfo.Arguments = arguments;
        _proc.StartInfo.UseShellExecute = false;
        _proc.StartInfo.CreateNoWindow = true;
        _proc.StartInfo.RedirectStandardOutput = true;
        _proc.StartInfo.RedirectStandardError = true;
        _proc.StartInfo.StandardOutputEncoding = Encoding.UTF8;
        _proc.StartInfo.StandardErrorEncoding = Encoding.UTF8;
        _proc.EnableRaisingEvents = true;

        _proc.OutputDataReceived += (s, e) => { if (e.Data != null) Enqueue(e.Data); };
        _proc.ErrorDataReceived += (s, e) => { if (e.Data != null) Enqueue("[ERR] " + e.Data); };
        _proc.Exited += (s, e) => {
            try { _exitCode = _proc.ExitCode; } catch { _exitCode = -1; }
            _exited = true;
        };
    }

    private void Enqueue(string line) {
        _lines.Enqueue(line);
        if (!string.IsNullOrEmpty(_logPath)) {
            try {
                lock (_fileLock) {
                    string stamp = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss");
                    File.AppendAllText(_logPath, "[" + stamp + "] " + line + "\r\n", new UTF8Encoding(false));
                }
            } catch {
            }
        }
    }

    public void Start() {
        _proc.Start();
        _proc.BeginOutputReadLine();
        _proc.BeginErrorReadLine();
    }

    public string[] DrainLines() {
        var list = new System.Collections.Generic.List<string>();
        string item;
        while (_lines.TryDequeue(out item)) {
            list.Add(item);
        }
        return list.ToArray();
    }

    public void Cancel() {
        _cancelled = true;
        try {
            if (!_proc.HasExited) {
                _proc.Kill();
            }
        } catch {
        }
        _exited = true;
    }

    public void Dispose() {
        try { _proc.Dispose(); } catch { }
    }
}
"@

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ManifestPath = Join-Path $RepoRoot "addons.json"
$InstallerScript = Join-Path $RepoRoot "install.ps1"
$SettingsDir = Join-Path $env:LOCALAPPDATA "chaiNNer-C-Addons"
$SettingsFile = Join-Path $SettingsDir "settings.json"
$LogsDir = Join-Path $SettingsDir "logs"
$ManagerLogFile = Join-Path $LogsDir "manager.log"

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
    param(
        [string]$Folder,
        [string]$Backend = "cuda12"
    )
    if ([string]::IsNullOrWhiteSpace($Folder)) { return }
    try {
        New-Item -ItemType Directory -Force -Path $SettingsDir | Out-Null
        $data = [ordered]@{
            last_target   = $Folder
            sdcpp_backend = $Backend
        } | ConvertTo-Json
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
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = "powershell.exe"
        $psi.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$InstallerScript`" -Target `"$FolderPath`" -CheckStatus"
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
        $p = [System.Diagnostics.Process]::Start($psi)
        $out = $p.StandardOutput.ReadToEnd()
        $p.WaitForExit(15000) | Out-Null
        if ($p.ExitCode -eq 0 -and -not [string]::IsNullOrWhiteSpace($out)) {
            return ($out | ConvertFrom-Json)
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
    Width="860" Height="760"
    MinWidth="720" MinHeight="640"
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
            <Setter Property="Padding" Value="12,7"/>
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
                                <Setter TargetName="Bd" Property="Opacity" Value="0.42"/>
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
                                <Setter TargetName="Bd" Property="Opacity" Value="0.42"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>

        <Style x:Key="DangerButton" TargetType="Button" BasedOn="{StaticResource {x:Type Button}}">
            <Setter Property="Background" Value="#7F1D1D"/>
            <Setter Property="BorderBrush" Value="#B91C1C"/>
            <Setter Property="Foreground" Value="#FEE2E2"/>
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
            <RowDefinition Height="*" MinHeight="200"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="175" MinHeight="120"/>
        </Grid.RowDefinitions>

        <!-- Row 0: Header -->
        <StackPanel Grid.Row="0" Margin="0,0,0,12">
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
                <TextBlock x:Name="LblCompatWarning" Grid.Row="3" Grid.ColumnSpan="2"
                           FontSize="12" Margin="0,4,0,0" TextWrapping="Wrap" Visibility="Collapsed"/>
            </Grid>
        </Border>

        <!-- Row 2: Addons list -->
        <Border Grid.Row="2" Background="#1D212B" BorderBrush="#2D3342" BorderThickness="1" CornerRadius="8" Padding="14,12" Margin="0,0,0,12">
            <Grid>
                <Grid.RowDefinitions>
                    <RowDefinition Height="Auto"/>
                    <RowDefinition Height="*"/>
                </Grid.RowDefinitions>

                <Grid Grid.Row="0" Margin="0,0,0,10">
                    <Grid.ColumnDefinitions>
                        <ColumnDefinition Width="*"/>
                        <ColumnDefinition Width="Auto"/>
                        <ColumnDefinition Width="Auto"/>
                    </Grid.ColumnDefinitions>
                    <TextBlock Grid.Column="0" Text="2. Выберите аддоны (из addons.json)"
                               FontWeight="SemiBold" Foreground="#CFD6E6" VerticalAlignment="Center"/>
                    <Button x:Name="BtnSelectAll" Grid.Column="1" Content="Выбрать все" Padding="8,3" FontSize="11.5" Margin="0,0,6,0"/>
                    <Button x:Name="BtnSelectNone" Grid.Column="2" Content="Снять все" Padding="8,3" FontSize="11.5"/>
                </Grid>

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
                <WrapPanel Margin="0,0,0,6">
                    <CheckBox x:Name="ChkDownloadBin" IsChecked="True" Margin="0,0,22,2"
                              Content="Скачать официальные DLL SD.cpp (C API v2) из leejet/stable-diffusion.cpp (с кэшем)"/>
                    <CheckBox x:Name="ChkSmoke" IsChecked="True" Margin="0,0,0,2"
                              Content="Проверить импорт после установки"/>
                </WrapPanel>
                <StackPanel Orientation="Horizontal" VerticalAlignment="Center">
                    <TextBlock Text="Бэкенд SD.cpp (DLL):" Foreground="#CFD6E6" VerticalAlignment="Center" Margin="0,0,10,0"/>
                    <ComboBox x:Name="CmbSdCppBackend" Width="320" SelectedIndex="0" Padding="8,4">
                        <ComboBoxItem Content="CUDA 12 — NVIDIA GPU (~430 MB)" Tag="cuda12"/>
                        <ComboBoxItem Content="Vulkan — любой GPU (~31 MB)" Tag="vulkan"/>
                        <ComboBoxItem Content="CPU — без GPU (~19 MB)" Tag="cpu"/>
                    </ComboBox>
                </StackPanel>
            </StackPanel>
        </Border>

        <!-- Row 4: Action buttons -->
        <Grid Grid.Row="4" Margin="0,0,0,12">
            <Grid.ColumnDefinitions>
                <ColumnDefinition Width="Auto"/>
                <ColumnDefinition Width="Auto"/>
                <ColumnDefinition Width="Auto"/>
                <ColumnDefinition Width="Auto"/>
                <ColumnDefinition Width="Auto"/>
                <ColumnDefinition Width="*"/>
                <ColumnDefinition Width="Auto"/>
                <ColumnDefinition Width="Auto"/>
            </Grid.ColumnDefinitions>

            <Button x:Name="BtnInstall" Grid.Column="0" Style="{StaticResource PrimaryButton}"
                    Content="Установить / Обновить" Margin="0,0,8,0" MinWidth="175"/>
            <Button x:Name="BtnVerify" Grid.Column="1" Content="Проверить" Margin="0,0,8,0" MinWidth="96"/>
            <Button x:Name="BtnUninstall" Grid.Column="2" Content="Удалить выбранные" Margin="0,0,8,0" MinWidth="135"/>
            <Button x:Name="BtnUninstallAll" Grid.Column="3" Content="Удалить все" Margin="0,0,8,0" MinWidth="96"/>
            <Button x:Name="BtnCancel" Grid.Column="4" Style="{StaticResource DangerButton}"
                    Content="Отмена" Margin="0,0,8,0" MinWidth="85" Visibility="Collapsed"/>
            <Button x:Name="BtnOpenLog" Grid.Column="6" Content="Открыть лог" Margin="0,0,8,0" MinWidth="105"/>
            <Button x:Name="BtnReleases" Grid.Column="7" Content="Releases" MinWidth="90"/>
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
$lblCompatWarning = $window.FindName("LblCompatWarning")
$addonsHost = $window.FindName("AddonsHost")
$chkPip = $window.FindName("ChkPip")
$chkDownloadBin = $window.FindName("ChkDownloadBin")
$chkSmoke = $window.FindName("ChkSmoke")
$cmbSdCppBackend = $window.FindName("CmbSdCppBackend")
$btnInstall = $window.FindName("BtnInstall")
$btnVerify = $window.FindName("BtnVerify")
$btnUninstall = $window.FindName("BtnUninstall")
$btnUninstallAll = $window.FindName("BtnUninstallAll")
$btnSelectAll = $window.FindName("BtnSelectAll")
$btnSelectNone = $window.FindName("BtnSelectNone")
$btnCancel = $window.FindName("BtnCancel")
$btnOpenLog = $window.FindName("BtnOpenLog")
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
$brushBadgeErr = New-Brush "#F87171"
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
    $chk.Add_Checked({ Update-OptionsAvailability })
    $chk.Add_Unchecked({ Update-OptionsAvailability })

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

# ------------------------------------------------------------------ Logic & Polling

$script:IsBusy = $false
$script:CurrentRunner = $null
$script:LastCompatOk = $true
$script:AllowBinary = $true
$script:AllowPip = $true

function Append-Log {
    param([string]$Line)
    $txtLog.AppendText("$Line`r`n")
    $txtLog.ScrollToEnd()
    try {
        if (-not (Test-Path -LiteralPath $LogsDir -PathType Container)) {
            New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
        }
        $stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::AppendAllText($ManagerLogFile, "[$stamp] $Line`r`n", $utf8NoBom)
    } catch {
    }
}

function Get-SelectedSdCppBackend {
    if ($null -ne $cmbSdCppBackend -and $null -ne $cmbSdCppBackend.SelectedItem) {
        return [string]$cmbSdCppBackend.SelectedItem.Tag
    }
    return "cuda12"
}

function Get-SelectedAddonDefs {
    $defs = @()
    foreach ($entry in $addonCheckboxes.GetEnumerator()) {
        if ($entry.Value.IsEnabled -and ($entry.Value.IsChecked -eq $true)) {
            $id = [string]$entry.Key
            $match = $PackManifest.addons | Where-Object { [string]$_.id -eq $id }
            if ($match) { $defs += $match }
        }
    }
    return $defs
}

function Update-OptionsAvailability {
    <#
    .SYNOPSIS
        Enable the SD.cpp DLL controls only when a selected ready addon ships a
        binary_release, and the optional-pip control only when a selected addon
        declares optional_pip. Keeps the UI honest per-addon (e.g. DiffSynth-only
        installs never touch site-packages or download SD.cpp DLLs).
    #>
    $selected = @(Get-SelectedAddonDefs)
    $allowBinary = $false
    $allowPip = $false
    foreach ($addon in $selected) {
        if ($addon.PSObject.Properties["binary_release"] -and $null -ne $addon.binary_release) {
            $allowBinary = $true
        }
        if ($addon.PSObject.Properties["optional_pip"] -and $null -ne $addon.optional_pip -and @($addon.optional_pip).Count -gt 0) {
            $allowPip = $true
        }
    }
    $script:AllowBinary = $allowBinary
    $script:AllowPip = $allowPip

    if ($null -ne $chkDownloadBin) {
        $chkDownloadBin.IsEnabled = (-not $script:IsBusy) -and $allowBinary
    }
    if ($null -ne $cmbSdCppBackend) {
        $cmbSdCppBackend.IsEnabled = (-not $script:IsBusy) -and $allowBinary
    }
    if ($null -ne $chkPip) {
        $chkPip.IsEnabled = (-not $script:IsBusy) -and $allowPip
        $chkPip.Content = "Установить опциональные Python-пакеты (optional_pip, например Kandinsky ImageSR). DiffSynth-Studio ставит зависимости в _vendor и НЕ трогает site-packages."
    }

    if ($null -ne $btnInstall) {
        if ($selected.Count -le 1) {
            $btnInstall.Content = "Установить / Обновить"
        } else {
            $btnInstall.Content = "Установить / Обновить ($($selected.Count))"
        }
    }
}

function Set-BusyState {
    param([bool]$Busy)
    $script:IsBusy = $Busy
    $btnBrowse.IsEnabled = -not $Busy
    $txtTarget.IsEnabled = -not $Busy
    $cmbSdCppBackend.IsEnabled = (-not $Busy) -and $script:AllowBinary
    $chkDownloadBin.IsEnabled = (-not $Busy) -and $script:AllowBinary
    $chkPip.IsEnabled = (-not $Busy) -and $script:AllowPip
    $valid = Test-ChaiNNerFolder $txtTarget.Text.Trim()
    $btnInstall.IsEnabled = (-not $Busy) -and $valid -and $script:LastCompatOk
    $btnVerify.IsEnabled = (-not $Busy) -and $valid
    $btnUninstall.IsEnabled = (-not $Busy) -and $valid
    if ($null -ne $btnUninstallAll) { $btnUninstallAll.IsEnabled = (-not $Busy) -and $valid }
    if ($null -ne $btnSelectAll) { $btnSelectAll.IsEnabled = -not $Busy }
    if ($null -ne $btnSelectNone) { $btnSelectNone.IsEnabled = -not $Busy }
    $btnCancel.Visibility = if ($Busy) { [System.Windows.Visibility]::Visible } else { [System.Windows.Visibility]::Collapsed }
}

function Refresh-TargetStatus {
    $folder = $txtTarget.Text.Trim()
    $lblCompatWarning.Visibility = [System.Windows.Visibility]::Collapsed
    $lblCompatWarning.Text = ""
    $script:LastCompatOk = $true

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

    Save-LastTarget -Folder $folder -Backend (Get-SelectedSdCppBackend)
    $pyText = if ($status.embedded_python) { "встроенный Python найден" } else { "встроенный Python не найден" }
    $uiText = if ($status.compatibility) { $status.compatibility.ui_kind } else { $status.layout_kind }
    $lblTargetStatus.Text = "OK: найден chaiNNer-C ($uiText, $pyText)"
    $lblTargetStatus.Foreground = $brushBadgeOk

    if ($status.compatibility) {
        $blockers = @($status.compatibility.blockers)
        $warnings = @($status.compatibility.warnings)
        if ($blockers.Count -gt 0) {
            $script:LastCompatOk = $false
            $lblCompatWarning.Text = "Несовместимость: " + ($blockers -join " | ")
            $lblCompatWarning.Foreground = $brushBadgeErr
            $lblCompatWarning.Visibility = [System.Windows.Visibility]::Visible
        } elseif ($warnings.Count -gt 0) {
            $lblCompatWarning.Text = "Предупреждение: " + ($warnings -join " | ")
            $lblCompatWarning.Foreground = $brushBadgeWarn
            $lblCompatWarning.Visibility = [System.Windows.Visibility]::Visible
        }
    }

    foreach ($item in @($status.addons)) {
        $id = [string]$item.id
        if (-not $addonStatusBadges.ContainsKey($id)) { continue }
        if ([string]$item.status -ne "ready") { continue }
        if ($item.installed) {
            $backendSuffix = if ($item.PSObject.Properties["binary_backend"] -and -not [string]::IsNullOrWhiteSpace([string]$item.binary_backend)) { " ($($item.binary_backend))" } else { "" }
            $binTag = if ($item.has_binary -eq $true) { " + DLL$backendSuffix" } elseif ($item.has_binary -eq $false) { " (без DLL)" } else { "" }
            $addonStatusBadges[$id].Text = "Установлен$binTag"
            $addonStatusBadges[$id].Foreground = $brushBadgeOk
        } else {
            $addonStatusBadges[$id].Text = "Не установлен"
            $addonStatusBadges[$id].Foreground = $brushBadgeNeutral
        }
    }
    Set-BusyState -Busy $script:IsBusy
}

$pollTimer = New-Object System.Windows.Threading.DispatcherTimer
$pollTimer.Interval = [TimeSpan]::FromMilliseconds(80)
$pollTimer.Add_Tick({
    $runner = $script:CurrentRunner
    if ($null -eq $runner) {
        $pollTimer.Stop()
        return
    }
    foreach ($line in $runner.DrainLines()) {
        $txtLog.AppendText("$line`r`n")
        $txtLog.ScrollToEnd()
    }
    if ($runner.HasExited) {
        $pollTimer.Stop()
        foreach ($line in $runner.DrainLines()) {
            $txtLog.AppendText("$line`r`n")
            $txtLog.ScrollToEnd()
        }
        $wasCancelled = $runner.WasCancelled
        $code = $runner.ExitCode
        $runner.Dispose()
        $script:CurrentRunner = $null

        if ($wasCancelled) {
            Append-Log "[ОТМЕНЕНО] Операция прервана пользователем."
        } elseif ($code -eq 0) {
            Append-Log "[ГОТОВО] Операция успешно завершена."
        } else {
            Append-Log "[ОШИБКА] Завершено с кодом $code. Подробности: $ManagerLogFile"
        }
        Set-BusyState -Busy $false
        Refresh-TargetStatus
    }
})

function Invoke-InstallerAsync {
    param(
        [string[]]$Arguments,
        [string]$ActionLabel
    )
    if ($script:IsBusy) { return }
    Set-BusyState -Busy $true
    Append-Log "=== $ActionLabel ==="

    $quotedArgs = @(
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", "`"$InstallerScript`"",
        "-SkipSelfLog"
    ) + $Arguments

    try {
        $runner = New-Object AddonProcessRunner("powershell.exe", ($quotedArgs -join " "), $ManagerLogFile)
        $script:CurrentRunner = $runner
        $runner.Start()
        $pollTimer.Start()
    } catch {
        Append-Log "[ОШИБКА] Не удалось запустить процесс: $($_.Exception.Message)"
        $script:CurrentRunner = $null
        Set-BusyState -Busy $false
    }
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
    $selectedBackend = Get-SelectedSdCppBackend
    Save-LastTarget -Folder $folder -Backend $selectedBackend
    $argsList = @("-Target", "`"$folder`"", "-Addons", ($selectedIds -join ","))
    if ($script:AllowPip -and ($chkPip.IsChecked -eq $true)) { $argsList += "-InstallPip" }
    if ($script:AllowBinary -and ($chkDownloadBin.IsChecked -eq $true)) {
        $argsList += "-DownloadBinaries"
        $argsList += "-SdCppBackend"
        $argsList += $selectedBackend
    }
    if ($chkSmoke.IsChecked -eq $true) { $argsList += "-SmokeTest" }
    $backendLabel = if ($script:AllowBinary) { ", SD.cpp: $selectedBackend" } else { "" }
    Invoke-InstallerAsync -Arguments $argsList -ActionLabel "Установка аддонов ($($selectedIds -join ', ')$backendLabel)"
})

$btnVerify.Add_Click({
    $folder = $txtTarget.Text.Trim()
    Invoke-InstallerAsync -Arguments @("-Target", "`"$folder`"", "-VerifyOnly") -ActionLabel "Проверка установленных аддонов"
})

$btnSelectAll.Add_Click({
    foreach ($entry in $addonCheckboxes.GetEnumerator()) {
        if ($entry.Value.IsEnabled) { $entry.Value.IsChecked = $true }
    }
    Update-OptionsAvailability
})

$btnSelectNone.Add_Click({
    foreach ($entry in $addonCheckboxes.GetEnumerator()) {
        if ($entry.Value.IsEnabled) { $entry.Value.IsChecked = $false }
    }
    Update-OptionsAvailability
})

$btnUninstall.Add_Click({
    $folder = $txtTarget.Text.Trim()
    $selectedIds = @()
    foreach ($entry in $addonCheckboxes.GetEnumerator()) {
        if ($entry.Value.IsEnabled -and ($entry.Value.IsChecked -eq $true)) {
            $selectedIds += [string]$entry.Key
        }
    }
    if ($selectedIds.Count -eq 0) {
        [System.Windows.MessageBox]::Show(
            "Отметьте галочками аддоны, которые нужно удалить.",
            "Удаление выбранных аддонов",
            [System.Windows.MessageBoxButton]::OK,
            [System.Windows.MessageBoxImage]::Information
        ) | Out-Null
        return
    }
    $listText = $selectedIds -join ", "
    $confirm = [System.Windows.MessageBox]::Show(
        "Удалить выбранные аддоны ($listText) из:`n$folder`n`nОстальные аддоны и файлы chaiNNer-C затронуты не будут.",
        "Удаление выбранных аддонов",
        [System.Windows.MessageBoxButton]::YesNo,
        [System.Windows.MessageBoxImage]::Question
    )
    if ($confirm -eq [System.Windows.MessageBoxResult]::Yes) {
        Invoke-InstallerAsync -Arguments @("-Target", "`"$folder`"", "-Uninstall", "-Addons", ($selectedIds -join ",")) -ActionLabel "Удаление выбранных аддонов ($listText)"
    }
})

$btnUninstallAll.Add_Click({
    $folder = $txtTarget.Text.Trim()
    $confirm = [System.Windows.MessageBox]::Show(
        "Удалить ВСЕ установленные аддоны из:`n$folder`n`nФайлы самого chaiNNer-C затронуты не будут (проверяется автоматически).",
        "Удаление всех аддонов",
        [System.Windows.MessageBoxButton]::YesNo,
        [System.Windows.MessageBoxImage]::Question
    )
    if ($confirm -eq [System.Windows.MessageBoxResult]::Yes) {
        Invoke-InstallerAsync -Arguments @("-Target", "`"$folder`"", "-Uninstall") -ActionLabel "Удаление всех аддонов"
    }
})

$btnCancel.Add_Click({
    if ($null -ne $script:CurrentRunner) {
        $script:CurrentRunner.Cancel()
    }
})

$btnOpenLog.Add_Click({
    if (-not (Test-Path -LiteralPath $ManagerLogFile -PathType Leaf)) {
        Append-Log "Файл лога создан: $ManagerLogFile"
    }
    Start-Process notepad.exe "`"$ManagerLogFile`""
})

$btnReleases.Add_Click({
    if (-not [string]::IsNullOrWhiteSpace($RepoSlug)) {
        Start-Process "https://github.com/$RepoSlug/releases"
    }
})

$window.Add_Closing({
    $pollTimer.Stop()
    if ($null -ne $script:CurrentRunner) {
        $script:CurrentRunner.Cancel()
        $script:CurrentRunner.Dispose()
        $script:CurrentRunner = $null
    }
})

# Initialize
$savedSettings = Load-SavedSettings
if ($savedSettings -and $savedSettings.PSObject.Properties["sdcpp_backend"]) {
    $savedBe = [string]$savedSettings.sdcpp_backend
    for ($i = 0; $i -lt $cmbSdCppBackend.Items.Count; $i++) {
        if ([string]$cmbSdCppBackend.Items[$i].Tag -eq $savedBe) {
            $cmbSdCppBackend.SelectedIndex = $i
            break
        }
    }
}
$initialTarget = Find-DefaultChaiNNerTarget
if (-not [string]::IsNullOrWhiteSpace($initialTarget)) {
    $txtTarget.Text = $initialTarget
}
Refresh-TargetStatus
Update-OptionsAvailability
$txtLog.AppendText("Менеджер готов. Лог: $ManagerLogFile`r`n")

if ($CheckOnly) {
    Write-Output "MANAGER_GUI_OK ready_addons=$($addonCheckboxes.Count) detected_target=$initialTarget"
    exit 0
}

[void]$window.ShowDialog()
