[CmdletBinding()]
param(
    [ValidateSet("audit", "driver4vr", "driver4vr_slimevr", "slimevr", "emulator", "restore")]
    [string]$Mode = "audit",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$steamVrSettingsPath = "C:\Program Files (x86)\Steam\config\steamvr.vrsettings"
$openVrPathsFile = Join-Path $env:LOCALAPPDATA "openvr\openvrpaths.vrpath"
$steamVrNullDir = "C:\Program Files (x86)\Steam\steamapps\common\SteamVR\drivers\null"
$origBackupDir = Join-Path $PSScriptRoot "steamvr_backup\20261212_043741"
$emulatorSrcDir = Join-Path $PSScriptRoot "vr_emulator_staging\extracted"
$localSlimeVrDir = Join-Path $PSScriptRoot "drivers\slimevr"
$steamSlimeVrDir = "C:\Program Files (x86)\Steam\steamapps\common\SlimeVR"

function Assert-SafeProcesses {
    param([switch]$AllowStopSteamVR)

    $vrChat = Get-Process -Name "VRChat" -ErrorAction SilentlyContinue
    if ($vrChat) {
        throw "VRChat.exe is running (PID: $($vrChat.Id -join ', ')). Close VRChat manually first; this script never force-kills VRChat.exe."
    }

    $vrProcs = Get-Process -Name "vrserver", "vrmonitor" -ErrorAction SilentlyContinue
    if ($vrProcs) {
        if (-not $AllowStopSteamVR) {
            throw "SteamVR (vrserver/vrmonitor) is running (PID: $($vrProcs.Id -join ', ')). Close SteamVR first or pass -Force."
        }
        Write-Warning "Stopping running SteamVR processes (vrserver/vrmonitor) because -Force was specified..."
        $vrProcs | Stop-Process -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 2
    }
}

function New-PreSwitchBackup {
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $destDir = Join-Path $PSScriptRoot "steamvr_backup\pre_switch_$ts"
    New-Item -ItemType Directory -Path $destDir -Force | Out-Null

    if (Test-Path $steamVrSettingsPath) {
        Copy-Item -Path $steamVrSettingsPath -Destination (Join-Path $destDir "steamvr.vrsettings") -Force
    }
    if (Test-Path $openVrPathsFile) {
        Copy-Item -Path $openVrPathsFile -Destination (Join-Path $destDir "openvrpaths.vrpath") -Force
    }
    if (Test-Path $steamVrNullDir) {
        Copy-Item -Path $steamVrNullDir -Destination (Join-Path $destDir "null") -Recurse -Force
    }
    Write-Host "[backup] Saved pre-switch backup -> $destDir"
}

function Invoke-SteamVrJsonValidation {
    param([string]$Path)
    if (-not (Test-Path $Path)) {
        throw "Missing SteamVR settings file: $Path"
    }
    python -c "import json, sys; json.load(open(sys.argv[1], encoding='utf-8')); print('[OK] Valid JSON:', sys.argv[1])" $Path
    if ($LASTEXITCODE -ne 0) {
        throw "JSON validation failed for $Path"
    }
}

function Resolve-SlimeVrDriverDir {
    if (Test-Path (Join-Path $localSlimeVrDir "driver.vrdrivermanifest")) {
        return $localSlimeVrDir
    }
    if (Test-Path (Join-Path $steamSlimeVrDir "driver.vrdrivermanifest")) {
        return $steamSlimeVrDir
    }
    throw @"
SlimeVR OpenVR driver not found in '$localSlimeVrDir' or '$steamSlimeVrDir'.
Manual 3-step install:
  1) Download slimevr-openvr-driver-win64.zip from https://github.com/SlimeVR/SlimeVR-OpenVR-Driver/releases/latest
  2) Extract it so 'driver.vrdrivermanifest' and 'bin\win64\driver_slimevr.dll' live in '$localSlimeVrDir'
  3) Re-run: powershell -ExecutionPolicy Bypass -File .\steamvr_mode.ps1 -Mode $Mode
"@
}

function Register-SlimeVrExternalDriver {
    param([string]$DriverDir)
    if (-not (Test-Path $openVrPathsFile)) {
        throw "Missing OpenVR paths file: $openVrPathsFile"
    }
    $regPy = @'
import json, os, sys
ovp_path, target_dir = sys.argv[1], os.path.normpath(sys.argv[2])
with open(ovp_path, "r", encoding="utf-8") as f:
    data = json.load(f)
ext = list(data.get("external_drivers") or [])
norm_target = os.path.normcase(target_dir)
cleaned = []
already = False
for entry in ext:
    norm_entry = os.path.normcase(os.path.normpath(str(entry)))
    if norm_entry == norm_target:
        if not already:
            cleaned.append(target_dir)
            already = True
    else:
        cleaned.append(entry)
if not already:
    cleaned.append(target_dir)
data["external_drivers"] = cleaned
with open(ovp_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent="\t", ensure_ascii=False)
    f.write("\n")
print(f"[slimevr] Registered external driver -> {target_dir}")
'@
    $regPy | python - $openVrPathsFile $DriverDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed registering SlimeVR driver in $openVrPathsFile"
    }
    Invoke-SteamVrJsonValidation -Path $openVrPathsFile
}

function Invoke-SteamVrSettingsPatch {
    param(
        [ValidateSet("driver4vr", "driver4vr_slimevr", "slimevr", "emulator")]
        [string]$TargetMode
    )

    $pyScript = @'
import json, sys
path, mode = sys.argv[1], sys.argv[2]
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

steamvr = data.setdefault("steamvr", {})
power = data.setdefault("power", {})
drv_null = data.setdefault("driver_null", {})
drv_d4vr = data.setdefault("driver_driver4vr", {})
drv_slime = data.setdefault("driver_slimevr", {})

# Standby mitigation for virtual HMD sessions
power["pauseCompositorOnStandby"] = False
power["turnOffScreensTimeout"] = 3600.0

if mode == "driver4vr":
    drv_d4vr.pop("blocked_by_safe_mode", None)
    drv_d4vr["enable"] = True
    drv_slime["enable"] = False
    drv_null["enable"] = False
    steamvr["forcedDriver"] = ""
    if "enableSafeMode" in steamvr:
        steamvr["enableSafeMode"] = False
elif mode == "driver4vr_slimevr":
    drv_d4vr.pop("blocked_by_safe_mode", None)
    drv_slime.pop("blocked_by_safe_mode", None)
    drv_d4vr["enable"] = True
    drv_slime["enable"] = True
    drv_null["enable"] = False
    steamvr["forcedDriver"] = ""
    steamvr["activateMultipleDrivers"] = True
    if "enableSafeMode" in steamvr:
        steamvr["enableSafeMode"] = False
elif mode == "slimevr":
    drv_slime.pop("blocked_by_safe_mode", None)
    drv_d4vr["enable"] = False
    drv_slime["enable"] = True
    drv_null["enable"] = False
    steamvr["forcedDriver"] = ""
    steamvr["activateMultipleDrivers"] = True
    if "enableSafeMode" in steamvr:
        steamvr["enableSafeMode"] = False
elif mode == "emulator":
    drv_null["enable"] = True
    drv_d4vr["enable"] = False
    drv_slime["enable"] = False
    steamvr["forcedDriver"] = "null"
    steamvr["requireHmd"] = False
    steamvr["activateMultipleDrivers"] = True

with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=3, ensure_ascii=False)
    f.write("\n")
'@
    $pyScript | python - $steamVrSettingsPath $TargetMode
    if ($LASTEXITCODE -ne 0) {
        throw "Failed updating $steamVrSettingsPath for mode '$TargetMode'"
    }
    Invoke-SteamVrJsonValidation -Path $steamVrSettingsPath
}

if ($Mode -eq "audit") {
    Write-Host "=== SteamVR Virtual-VR Audit ==="
    if (Test-Path $steamVrSettingsPath) {
        $auditPy = @'
import hashlib, json, os, sys
settings_path, dll_path = sys.argv[1], sys.argv[2]
with open(settings_path, "r", encoding="utf-8") as f:
    d = json.load(f)
sv = d.get("steamvr", {})
pw = d.get("power", {})
dn = d.get("driver_null", {})
d4 = d.get("driver_driver4vr", {})
ds = d.get("driver_slimevr", {})
print(f"[OK] steamvr.vrsettings JSON valid: {settings_path}")
print(f"  steamvr.forcedDriver          = {sv.get('forcedDriver')!r}")
print(f"  steamvr.requireHmd            = {sv.get('requireHmd')!r}")
print(f"  steamvr.activateMultipleDrivers = {sv.get('activateMultipleDrivers')!r}")
print(f"  steamvr.enableSafeMode        = {sv.get('enableSafeMode')!r}")
print(f"  driver_null                   = {dn}")
print(f"  driver_driver4vr              = {d4}")
print(f"  driver_slimevr                = {ds}")
print(f"  power.pauseCompositorOnStandby = {pw.get('pauseCompositorOnStandby')!r}")
print(f"  power.turnOffScreensTimeout   = {pw.get('turnOffScreensTimeout')!r}")

blocked = []
for k, v in d.items():
    if isinstance(k, str) and k.startswith("driver_") and isinstance(v, dict):
        if v.get("blocked_by_safe_mode"):
            blocked.append((k, v.get("blocked_by_safe_mode")))
print(f"  blocked_by_safe_mode flags    = {blocked if blocked else 'none'}")

if os.path.isfile(dll_path):
    raw = open(dll_path, "rb").read()
    sz = len(raw)
    sha = hashlib.sha256(raw).hexdigest()[:16]
    if sz == 37528 or sha == "ccbc0152f37d52c5":
        kind = "Stock Valve null driver"
    elif sz == 2193920 or sha == "6374d16f2a13212d":
        kind = "VR-Emulator-Driver V1"
    else:
        kind = "Custom / Unknown"
    print(f"  installed driver_null.dll     = {kind} ({sz} bytes, sha256={sha})")
else:
    print(f"  installed driver_null.dll     = MISSING ({dll_path})")
'@
        $nullDll = Join-Path $steamVrNullDir "bin\win64\driver_null.dll"
        $auditPy | python - $steamVrSettingsPath $nullDll
        if ($LASTEXITCODE -ne 0) {
            throw "Audit inspection failed for $steamVrSettingsPath"
        }
    } else {
        Write-Warning "steamvr.vrsettings not found at $steamVrSettingsPath"
    }

    $procs = Get-Process -Name "vrserver", "vrmonitor", "VRChat", "Driver4VR" -ErrorAction SilentlyContinue
    if ($procs) {
        Write-Host "  running VR processes:"
        foreach ($p in $procs) {
            Write-Host "    - $($p.ProcessName) (PID $($p.Id))"
        }
    } else {
        Write-Host "  running VR processes          = none"
    }

    $udp9000 = Get-NetUDPEndpoint -LocalPort 9000 -ErrorAction SilentlyContinue
    if ($udp9000) {
        foreach ($ep in $udp9000) {
            $owner = Get-Process -Id $ep.OwningProcess -ErrorAction SilentlyContinue
            $oname = if ($owner) { $owner.ProcessName } else { "PID $($ep.OwningProcess)" }
            Write-Host "  UDP port 9000 owner           = $oname (PID $($ep.OwningProcess), $($ep.LocalAddress):$($ep.LocalPort))"
        }
    } else {
        Write-Host "  UDP port 9000 owner           = free (no active listener)"
    }

    if (Test-Path $openVrPathsFile) {
        $ovpAuditPy = @'
import json, os, sys
ovp_path, local_dir = sys.argv[1], sys.argv[2]
with open(ovp_path, "r", encoding="utf-8") as f:
    data = json.load(f)
ext = [str(x) for x in (data.get("external_drivers") or [])]
slime_paths = [x for x in ext if "slimevr" in x.lower()]
print(f"  openvrpaths external_drivers  = {ext}")
print(f"  slimevr registered            = {bool(slime_paths)} ({slime_paths if slime_paths else 'none'})")
print(f"  local .\\drivers\\slimevr       = {'present' if os.path.isfile(os.path.join(local_dir, 'driver.vrdrivermanifest')) else 'absent'}")
'@
        $ovpAuditPy | python - $openVrPathsFile $localSlimeVrDir
    } else {
        Write-Warning "openvrpaths.vrpath not found at $openVrPathsFile"
    }

    $pipeDriver = [System.IO.Directory]::GetFiles("\\.\pipe\", "SlimeVRDriver").Count -gt 0
    $pipeInput = [System.IO.Directory]::GetFiles("\\.\pipe\", "SlimeVRInput").Count -gt 0
    Write-Host "  pipe \\.\pipe\SlimeVRDriver   = $(if ($pipeDriver) {'LISTENING'} else {'not listening'})"
    Write-Host "  pipe \\.\pipe\SlimeVRInput    = $(if ($pipeInput) {'LISTENING'} else {'not listening'})"
    exit 0
}

if ($Mode -eq "driver4vr") {
    if (-not (Test-Path (Join-Path $origBackupDir "null"))) {
        throw "Original Valve null driver backup not found: $origBackupDir\null"
    }
    Assert-SafeProcesses -AllowStopSteamVR:$Force
    New-PreSwitchBackup

    if (Test-Path $steamVrNullDir) {
        Remove-Item -Path $steamVrNullDir -Recurse -Force
    }
    Copy-Item -Path (Join-Path $origBackupDir "null") -Destination $steamVrNullDir -Recurse -Force
    Write-Host "[driver4vr] Restored stock Valve drivers\null from $origBackupDir\null"

    Invoke-SteamVrSettingsPatch -TargetMode "driver4vr"
    Write-Host "[driver4vr] Switched SteamVR to Driver4VR mode (driver_driver4vr.enable=true, Safe Mode unblocked, forcedDriver cleared, standby mitigated)."
    exit 0
}

if ($Mode -eq "driver4vr_slimevr" -or $Mode -eq "slimevr") {
    if (-not (Test-Path (Join-Path $origBackupDir "null"))) {
        throw "Original Valve null driver backup not found: $origBackupDir\null"
    }
    $slimeDir = Resolve-SlimeVrDriverDir
    Assert-SafeProcesses -AllowStopSteamVR:$Force
    New-PreSwitchBackup

    if (Test-Path $steamVrNullDir) {
        Remove-Item -Path $steamVrNullDir -Recurse -Force
    }
    Copy-Item -Path (Join-Path $origBackupDir "null") -Destination $steamVrNullDir -Recurse -Force
    Write-Host "[$Mode] Restored stock Valve drivers\null from $origBackupDir\null"

    Register-SlimeVrExternalDriver -DriverDir $slimeDir
    Invoke-SteamVrSettingsPatch -TargetMode $Mode
    Write-Host "[$Mode] Switched SteamVR to $Mode mode (driver_slimevr.enable=true, activateMultipleDrivers=true, Safe Mode unblocked, standby mitigated)."
    exit 0
}

if ($Mode -eq "emulator") {
    if (-not (Test-Path $emulatorSrcDir)) {
        throw "VR-Emulator-Driver staging folder not found: $emulatorSrcDir"
    }
    Assert-SafeProcesses -AllowStopSteamVR:$Force
    New-PreSwitchBackup

    if (Test-Path $steamVrNullDir) {
        Remove-Item -Path $steamVrNullDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $steamVrNullDir -Force | Out-Null
    Copy-Item -Path (Join-Path $emulatorSrcDir "*") -Destination $steamVrNullDir -Recurse -Force
    Write-Host "[emulator] Installed VR-Emulator-Driver V1 into $steamVrNullDir"

    Invoke-SteamVrSettingsPatch -TargetMode "emulator"
    Write-Host "[emulator] Switched SteamVR to VR-Emulator-Driver mode (forcedDriver=null, standby mitigated)."
    Write-Host ""
    Write-Warning "VR-Emulator-Driver V1 known binary quirks:"
    Write-Host "  1) Right Controller (CTRL2) uses TOP-ROW digits '1' (TriggerClick) & '4' (TriggerHold/TrackpadTouch), NOT Numpad!"
    Write-Host "  2) V1 lacks '{null}/input/mycontroller_profile.json' (falls back to vive_controller, ignoring A/B/X/Y/D-pad) and collides on X/2/3."
    Write-Host "  3) Verified working keys -> Left: W=AppMenu Q=Sys S=TrigClick X=TrigHold E=Grip | Right: J=AppMenu H=Sys 1=TrigClick 4=TrigHold K=Grip"
    Write-Host "  4) If VRChat FBT calibration still cannot trigger right hand, switch with: powershell -ExecutionPolicy Bypass -File .\steamvr_mode.ps1 -Mode driver4vr"
    exit 0
}

if ($Mode -eq "restore") {
    $bakSettings = Join-Path $origBackupDir "steamvr.vrsettings"
    $bakOpenVr = Join-Path $origBackupDir "openvrpaths.vrpath"
    $bakNullDir = Join-Path $origBackupDir "null"
    if (-not (Test-Path $bakSettings)) { throw "Missing backup file: $bakSettings" }
    if (-not (Test-Path $bakOpenVr)) { throw "Missing backup file: $bakOpenVr" }
    if (-not (Test-Path $bakNullDir)) { throw "Missing backup directory: $bakNullDir" }

    Assert-SafeProcesses -AllowStopSteamVR:$Force
    Copy-Item -Path $bakSettings -Destination $steamVrSettingsPath -Force
    Copy-Item -Path $bakOpenVr -Destination $openVrPathsFile -Force
    if (Test-Path $steamVrNullDir) {
        Remove-Item -Path $steamVrNullDir -Recurse -Force
    }
    Copy-Item -Path $bakNullDir -Destination $steamVrNullDir -Recurse -Force
    Invoke-SteamVrJsonValidation -Path $steamVrSettingsPath
    Write-Host "[restore] Restored original SteamVR configuration from $origBackupDir"
    exit 0
}
