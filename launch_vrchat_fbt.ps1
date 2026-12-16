[CmdletBinding()]
param(
    [ValidateSet("3pt", "6pt", "8pt")]
    [string]$Profile = "3pt",
    [ValidateSet("steamvr", "osc")]
    [string]$TrackerBackend = "steamvr",
    [int]$OscPort = 9000,
    [switch]$AutoPort,
    [switch]$DryRun,
    [switch]$SafeHotkeys,
    [switch]$NoGestures,
    [switch]$NoOscGestures,
    [switch]$NoBeep,
    [switch]$SkipSteamCheck,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$calPath = Join-Path $PSScriptRoot "calibration.toml"
$alignPath = Join-Path $PSScriptRoot "tpose_alignment.json"
$gesturesPath = Join-Path $PSScriptRoot "gestures_config.json"
$steamVrSettingsPath = "C:\Program Files (x86)\Steam\config\steamvr.vrsettings"
$openVrPathsFile = Join-Path $env:LOCALAPPDATA "openvr\openvrpaths.vrpath"
$nullDriverDll = "C:\Program Files (x86)\Steam\steamapps\common\SteamVR\drivers\null\bin\win64\driver_null.dll"

Write-Host "=== Stage 2 VRChat FBT Preflight ==="
if (-not (Test-Path $calPath)) {
    throw "Missing required calibration file: $calPath"
}
Write-Host "[OK] Found calibration.toml"

if (-not (Test-Path $alignPath)) {
    Write-Warning "tpose_alignment.json not found! Stand in neutral/T-pose and press 'T' (or F1 with -SafeHotkeys) inside the Stage 2 GUI."
} else {
    Write-Host "[OK] Found tpose_alignment.json"
}

if (Test-Path $steamVrSettingsPath) {
    $modePy = @'
import hashlib, json, os, sys
sv_path, dll_path = sys.argv[1], sys.argv[2]
with open(sv_path, "r", encoding="utf-8") as f:
    d = json.load(f)
s = d.get("steamvr", {})
p = d.get("power", {})
dn = d.get("driver_null", {})
d4 = d.get("driver_driver4vr", {})
ds = d.get("driver_slimevr", {})

dll_kind = "missing"
if os.path.isfile(dll_path):
    raw = open(dll_path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    if len(raw) == 37528 or sha == "ccbc0152f37d52c5":
        dll_kind = "stock"
    elif len(raw) == 2193920 or sha == "6374d16f2a13212d":
        dll_kind = "vr-emulator-v1"
    else:
        dll_kind = f"custom({len(raw)}B)"

d4_on = bool(d4.get("enable", False) and not d4.get("blocked_by_safe_mode"))
ds_on = bool(ds.get("enable", False) and not ds.get("blocked_by_safe_mode"))

if s.get("forcedDriver") == "null" and dn.get("enable", False):
    active_mode = f"emulator ({dll_kind})"
elif d4_on and ds_on:
    active_mode = "driver4vr_slimevr"
elif ds_on:
    active_mode = "slimevr"
elif d4_on:
    active_mode = "driver4vr"
else:
    active_mode = f"custom (forced={s.get('forcedDriver')!r}, d4vr={d4.get('enable')}, slimevr={ds.get('enable')}, null={dn.get('enable')})"

print(
    f"mode={active_mode} | requireHmd={s.get('requireHmd')} | multiDrv={s.get('activateMultipleDrivers')} | "
    f"pauseOnStandby={p.get('pauseCompositorOnStandby')} | screensTimeout={p.get('turnOffScreensTimeout')}"
)
'@
    $svCheck = $modePy | python - $steamVrSettingsPath $nullDriverDll
    if ($LASTEXITCODE -ne 0) {
        throw "SteamVR config is invalid JSON: $steamVrSettingsPath"
    }
    Write-Host "[OK] SteamVR mode: $svCheck"
    if ($TrackerBackend -eq "steamvr" -and $svCheck -notmatch "slimevr") {
        Write-Warning "TrackerBackend='steamvr' selected, but driver_slimevr is not active in steamvr.vrsettings. Run: powershell -ExecutionPolicy Bypass -File .\steamvr_mode.ps1 -Mode driver4vr_slimevr"
    }
} else {
    Write-Warning "steamvr.vrsettings not found at $steamVrSettingsPath"
}

if (Test-Path $openVrPathsFile) {
    $ovpPy = @'
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
ext = p.get("external_drivers", [])
sl = [x for x in ext if "slimevr" in str(x).lower()]
print(", ".join(sl) if sl else "NOT REGISTERED")
'@
    $slReg = $ovpPy | python - $openVrPathsFile
    Write-Host "[OK] SlimeVR external_drivers: $slReg"
}
$pipeListening = [System.IO.Directory]::GetFiles("\\.\pipe\", "SlimeVR*").Count -gt 0
Write-Host "[OK] Backend: tracker=$TrackerBackend | osc_gestures=$(if ($NoOscGestures) {'OFF'} else {'ON'}) | pipe_listening=$pipeListening"

if (-not $NoGestures -and (Test-Path $gesturesPath)) {
    $gestSummary = @'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    cfg = json.load(f)
enabled = [f"{g['name']}->{g['action']}" for g in cfg.get("gestures", []) if g.get("enabled", False)]
print(", ".join(enabled) if enabled else "none")
'@ | python - $gesturesPath
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[OK] Gestures enabled: $gestSummary"
    }
} elseif ($NoGestures) {
    Write-Host "[OK] Gestures disabled (-NoGestures)"
} else {
    Write-Warning "gestures_config.json not found at $gesturesPath"
}

if (-not $SkipSteamCheck) {
    $vrSrv = Get-Process -Name "vrserver" -ErrorAction SilentlyContinue
    if ($vrSrv) {
        Write-Host "[OK] SteamVR (vrserver.exe) is running (PID: $($vrSrv.Id -join ', '))"
    } else {
        Write-Warning "SteamVR (vrserver.exe) is NOT running. Launch SteamVR before starting VRChat in VR mode."
    }

    $vrChat = Get-Process -Name "VRChat" -ErrorAction SilentlyContinue
    $portOwners = Get-NetUDPEndpoint -LocalPort $OscPort -ErrorAction SilentlyContinue

    if ($vrChat) {
        $vrcPids = @($vrChat.Id)
        $vrcPorts = Get-NetUDPEndpoint -ErrorAction SilentlyContinue | Where-Object { $vrcPids -contains $_.OwningProcess }
        $vrcUniquePorts = @($vrcPorts | Select-Object -ExpandProperty LocalPort -Unique | Sort-Object)
        $vrcPortList = $vrcUniquePorts -join ", "
        Write-Host "[OK] VRChat.exe is running (PID: $($vrcPids -join ', '))"

        $vrcOwnsOsc = $portOwners | Where-Object { $vrcPids -contains $_.OwningProcess }
        if ($vrcOwnsOsc) {
            Write-Host "[OK] VRChat owns UDP port $OscPort"
        } else {
            if ($portOwners) {
                $otherPid = ($portOwners | Select-Object -First 1).OwningProcess
                $otherProc = Get-Process -Id $otherPid -ErrorAction SilentlyContinue
                Write-Warning "UDP port $OscPort is occupied by '$($otherProc.Name)' (PID $otherPid), NOT VRChat! VRChat UDP ports: [$vrcPortList]"
            } else {
                Write-Warning "VRChat is running, but NOT listening on UDP port $OscPort. VRChat UDP ports: [$vrcPortList]"
            }

            if ($AutoPort) {
                if ($vrcUniquePorts.Count -eq 1) {
                    $OscPort = [int]$vrcUniquePorts[0]
                    Write-Host "[AUTO] -AutoPort selected single VRChat UDP port -> $OscPort"
                } elseif ($vrcUniquePorts.Count -gt 1) {
                    Write-Warning "-AutoPort found multiple VRChat UDP sockets [$vrcPortList] and will NOT guess blindly; pass -OscPort <port> explicitly."
                } else {
                    Write-Warning "-AutoPort found no active VRChat UDP sockets (enable OSC in VRChat Action Menu -> Options -> OSC -> Enabled)."
                }
            }
        }
    } else {
        Write-Warning "VRChat.exe is NOT running. Launch VRChat in SteamVR mode (NOT Desktop)."
        if ($portOwners) {
            $otherPid = ($portOwners | Select-Object -First 1).OwningProcess
            $otherProc = Get-Process -Id $otherPid -ErrorAction SilentlyContinue
            Write-Warning "UDP port $OscPort is currently held by '$($otherProc.Name)' (PID $otherPid)."
        } else {
            Write-Host "[OK] UDP port $OscPort is currently free for VRChat OSC."
        }
    }
}

Write-Host ""
Write-Host "=== Virtual-VR & Hands-Free Controls Cheatsheet ==="
Write-Host "  Mode switcher       : powershell -ExecutionPolicy Bypass -File .\steamvr_mode.ps1 -Mode audit|driver4vr|driver4vr_slimevr|slimevr|emulator|restore"
Write-Host "  VR-Emulator-Driver  : Left: W=App Q=Sys S=TrigClick X=TrigHold E=Grip | Right: J=App H=Sys 1=TrigClick 4=TrigHold K=Grip (TOP-ROW digits!)"
Write-Host "  Calibrate FBT       : Hold S+X (Left) AND 1+4 (Right) simultaneously (or use Driver4VR mode)"
Write-Host "  3D Macro-Gestures   : BothHandsAboveHead=HeadPulse | CrossedWristsChest=OSC Pause | R-HandToEar=Mic(/input/Voice) | L-HandToEar=QuickMenu"
if ($SafeHotkeys) {
    Write-Host "  GUI Hotkeys (SAFE)  : F1=T-pose(3s) | F2=HeadPulse | F3=Profile | F4=Smooth | F5=OSC | [/]=Delay+-2ms | F6/ESC=Quit"
} else {
    Write-Host "  GUI Hotkeys         : T=T-pose(3s) | H=HeadPulse | P=Profile | F=Smooth | [/]=Delay+-2ms | O=OSC | Q/ESC=Quit (use -SafeHotkeys for F1..F6)"
}
Write-Host ""

if ($CheckOnly) {
    Write-Host "[check] Preflight complete (-CheckOnly). Exiting cleanly."
    exit 0
}

$pyArgs = @(
    ".\run_stage2_fbt.py",
    "--profile", $Profile,
    "--tracker-backend", $TrackerBackend,
    "--osc-host", "127.0.0.1",
    "--osc-port", "$OscPort"
)
if ($DryRun) { $pyArgs += "--dry-run" }
if ($SafeHotkeys) { $pyArgs += "--safe-hotkeys" }
if ($NoGestures) { $pyArgs += "--no-gestures" }
if ($NoOscGestures) { $pyArgs += "--no-osc-gestures" }
if ($NoBeep) { $pyArgs += "--no-beep" }

Write-Host "[launch] python $($pyArgs -join ' ')"
& python @pyArgs
exit $LASTEXITCODE
