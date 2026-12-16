[CmdletBinding()]
param(
    [string]$BackupDir = ""
)

$ErrorActionPreference = "Stop"

$steamVrSettingsPath = "C:\Program Files (x86)\Steam\config\steamvr.vrsettings"
$openVrPathsFile = Join-Path $env:LOCALAPPDATA "openvr\openvrpaths.vrpath"
$steamVrNullDir = "C:\Program Files (x86)\Steam\steamapps\common\SteamVR\drivers\null"

if ([string]::IsNullOrWhiteSpace($BackupDir)) {
    $backupBase = Join-Path $PSScriptRoot "steamvr_backup"
    if (-not (Test-Path $backupBase)) {
        throw "Backup root not found: $backupBase"
    }
    $latest = Get-ChildItem -Path $backupBase -Directory | Sort-Object Name -Descending | Select-Object -First 1
    if ($null -eq $latest) {
        throw "No timestamped backup folders found inside $backupBase"
    }
    $BackupDir = $latest.FullName
}

if (-not (Test-Path $BackupDir)) {
    throw "Specified backup directory does not exist: $BackupDir"
}

$vrChatProc = Get-Process -Name "VRChat" -ErrorAction SilentlyContinue
if ($vrChatProc) {
    Write-Warning "VRChat.exe is currently running (PID: $($vrChatProc.Id -join ', ')). Please exit VRChat manually before restarting SteamVR."
}

$steamVrProcs = Get-Process -Name "vrserver", "vrmonitor" -ErrorAction SilentlyContinue
if ($steamVrProcs) {
    Write-Warning "Stopping running SteamVR processes (vrserver/vrmonitor) before restoring..."
    $steamVrProcs | Stop-Process -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
}

$bakSettings = Join-Path $BackupDir "steamvr.vrsettings"
$bakOpenVr = Join-Path $BackupDir "openvrpaths.vrpath"
$bakNullDir = Join-Path $BackupDir "null"

if (-not (Test-Path $bakSettings)) { throw "Missing backup file: $bakSettings" }
if (-not (Test-Path $bakOpenVr)) { throw "Missing backup file: $bakOpenVr" }
if (-not (Test-Path $bakNullDir)) { throw "Missing backup directory: $bakNullDir" }

Write-Host "[restore] Restoring SteamVR backup from: $BackupDir"
Copy-Item -Path $bakSettings -Destination $steamVrSettingsPath -Force
Copy-Item -Path $bakOpenVr -Destination $openVrPathsFile -Force

if (Test-Path $steamVrNullDir) {
    Remove-Item -Path $steamVrNullDir -Recurse -Force
}
Copy-Item -Path $bakNullDir -Destination $steamVrNullDir -Recurse -Force

# Validate JSON integrity of restored steamvr.vrsettings
python -c "import json, sys; json.load(open(sys.argv[1], encoding='utf-8')); print('[restore] Validated JSON:', sys.argv[1])" $steamVrSettingsPath
if ($LASTEXITCODE -ne 0) {
    throw "Restored steamvr.vrsettings failed JSON validation!"
}

Write-Host "[restore] SteamVR successfully restored to pre-change state."
