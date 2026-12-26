# Makes TwinPose-<version>.zip for another Windows PC from the files committed to git. Usage: .\build_release.ps1 [-OutDir <folder>]
# The zip is checked before it gets its final name: local state, keys, user folder paths and private IP addresses stop the build.
param([string]$OutDir = (Join-Path $PSScriptRoot "dist"))
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem

# Only these committed files are shipped. Tests, developer notes and the author's calibration are left out on purpose.
$shipped = @(
    "LICENSE", "README.md", "STAGE2_README.md", "requirements*.txt", "gestures_config.json", "docs/media/twinpose_demo.webp", "docs/media/calibration_board_A4.pdf",
    "install.ps1", "launch_vrchat_fbt.ps1", "steamvr_mode.ps1", "restore_steamvr.ps1",
    "twinpose_launcher.py", "twincam_control.py", "run_stage1_tracker.py", "run_stage2_fbt.py",
    "calibrate_stereo.py", "cam_sync_probe.py", "benchmark_stage2_replay.py",
    "tools/blender_fbt_viewer.py", "tools/replay_to_blender.py", "tools/session_report.py", "tools/steamvr_pipe_check.py", "tracker_stage1/*.py", "tracker_stage2/*.py",
    "android/twincam/README.md", "android/twincam/AndroidManifest.xml", "android/twincam/build.ps1", "android/twincam/res", "android/twincam/src"
)
$apk = Join-Path $PSScriptRoot "android\twincam\build\TwinCam.apk"

$forbiddenFile = '(^|/)(calibration[^/]*\.toml|(intrinsics|tpose_alignment|twinpose_config|twincam_profiles|camera_settings)[^/]*\.json|CLAUDE[^/]*\.md|\.env[^/]*' +
    '|[^/]*\.(bak|keystore|jks|p12|pfx|pem|key|onnx|npz|mp4|avi|mkv))$' +
    '|(^|/)(\.git|\.claude|\.venv|recordings|models|steamvr_backup|vr_emulator_staging|capamo[^/]*|freemocap_probe[^/]*|[^/]*_out(_[^/]*)?)/'
$forbiddenText = [ordered]@{
    "user folder path"   = '[a-z]:[\\/]+Users[\\/]+(?!Public\b)\w[^\\/\s"'']*|/(home|Users)/\w[^/\s"'']*'
    "private IP address" = '(?<![\d.])(192\.168|10\.\d{1,3}|172\.(1[6-9]|2\d|3[01])|169\.254|100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d{1,3}\.\d{1,3}(?!\d|\.\d)'
    "private key"        = '-----BEGIN [A-Z ]*PRIVATE KEY-----'
}

function Invoke-Git {
    & git -C $PSScriptRoot @args
    if ($LASTEXITCODE -ne 0) { throw "git $($args[0]) failed with exit code $LASTEXITCODE" }
}

function Read-Entry($Entry) {
    $memory = New-Object IO.MemoryStream
    $stream = $Entry.Open()
    try { $stream.CopyTo($memory) } finally { $stream.Dispose() }
    , $memory.ToArray()
}

# Lists every problem in a zip; an APK is a zip too, so its files are checked the same way.
function Find-PrivateData($Archive, [string]$Prefix = "") {
    foreach ($entry in $Archive.Entries) {
        $name = $Prefix + $entry.FullName
        if ($entry.FullName -match $forbiddenFile) { "${name}: forbidden file" }
        $bytes = Read-Entry $entry
        # Latin-1 keeps every byte; without the zero bytes UTF-16 text reads like ASCII.
        $lines = [Text.Encoding]::GetEncoding(28591).GetString($bytes).Replace("`0", "") -split "`n"
        foreach ($kind in $forbiddenText.Keys) {
            for ($i = 0; $i -lt $lines.Count; $i++) {
                if ($lines[$i] -match $forbiddenText[$kind]) { "${name}:$($i + 1): $kind '$($Matches[0])'" }
            }
        }
        if ($name -match '\.(apk|zip)$') {
            $inner = New-Object IO.Compression.ZipArchive (New-Object IO.MemoryStream (, $bytes))
            try { Find-PrivateData $inner "$name!" } finally { $inner.Dispose() }
        }
    }
}

$versionLine = @(Invoke-Git show "HEAD:./twinpose_launcher.py") -match '^APP_VERSION\s*=\s*"\d+(\.\d+)+[\w.-]*"'
if (-not $versionLine) { throw "APP_VERSION was not found in twinpose_launcher.py" }
$version = ($versionLine[0] -split '"')[1]
$commit = Invoke-Git rev-parse --short HEAD
$uncommitted = Invoke-Git status --porcelain "--" @shipped
if ($uncommitted) { Write-Warning ("Uncommitted changes are NOT in the zip:`n" + ($uncommitted -join "`n")) }

$OutDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)
New-Item $OutDir -ItemType Directory -Force | Out-Null
$name = "TwinPose-$version"
$zip = Join-Path $OutDir "$name.zip"
$unchecked = Join-Path $OutDir "$name.unchecked.zip"
$fileList = Join-Path $OutDir "$name.files.txt"
Remove-Item -LiteralPath $zip, "$zip.sha256", $fileList, $unchecked -ErrorAction SilentlyContinue

try {
    Invoke-Git archive --format=zip "--prefix=$name/" "--output=$unchecked" HEAD "--" @shipped

    if (Test-Path -LiteralPath $apk) {
        $newer = Get-ChildItem "$PSScriptRoot\android\twincam\src", "$PSScriptRoot\android\twincam\res" -Recurse -File | Where-Object LastWriteTime -gt (Get-Item -LiteralPath $apk).LastWriteTime
        if ($newer) { Write-Warning "TwinCam.apk is older than its sources; run android\twincam\build.ps1 first if they changed." }
        $archive = [IO.Compression.ZipFile]::Open($unchecked, "Update")
        try { [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $apk, "$name/TwinCam.apk") | Out-Null } finally { $archive.Dispose() }
    } else {
        Write-Warning "TwinCam.apk has not been built, so the zip has only its sources."
    }

    $archive = [IO.Compression.ZipFile]::OpenRead($unchecked)
    try {
        $problems = @(Find-PrivateData $archive)
        if ($problems) { throw "Private data in the release, nothing was written:`n  " + ($problems -join "`n  ") }
        $sha = [Security.Cryptography.SHA256]::Create()
        $rows = foreach ($entry in $archive.Entries | Where-Object Name | Sort-Object FullName) {
            $hash = [BitConverter]::ToString($sha.ComputeHash((Read-Entry $entry))).Replace("-", "").ToLower()
            "$hash $($entry.Length.ToString().PadLeft(9)) $($entry.FullName)"
        }
    } finally {
        $archive.Dispose()
    }
    Move-Item -LiteralPath $unchecked $zip
} finally {
    Remove-Item -LiteralPath $unchecked -ErrorAction SilentlyContinue
}

$utf8 = New-Object Text.UTF8Encoding $false
[IO.File]::WriteAllText($fileList, "# $name, commit $commit`n" + ($rows -join "`n") + "`n", $utf8)
$zipHash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLower()
[IO.File]::WriteAllText("$zip.sha256", "$zipHash *$name.zip`n", $utf8)
Write-Host "Built $zip ($($rows.Count) files, SHA-256 $zipHash)"
