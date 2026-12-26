# Builds TwinCam.apk with the plain Android SDK tools (no Gradle). Usage: .\build.ps1 [-Install] [-Serial <adb serial>]
param([switch]$Install, [string]$Serial)
$ErrorActionPreference = "Stop"

function Invoke-Tool([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE" }
}

$sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { "$env:LOCALAPPDATA\Android\Sdk" }
$tools = Get-ChildItem "$sdk\build-tools" -Directory | Sort-Object { [version]($_.Name -replace '[^\d.].*', '') } | Select-Object -Last 1 -ExpandProperty FullName
$androidJar = Get-ChildItem "$sdk\platforms\android-*\android.jar" | Sort-Object { [int]($_.Directory.Name -replace 'android-(\d+).*', '$1') } | Select-Object -Last 1 -ExpandProperty FullName
if (-not $tools -or -not $androidJar) { throw "Install Android SDK build-tools and a platform first (looked in $sdk)." }

Push-Location $PSScriptRoot
try {
    Remove-Item build -Recurse -Force -ErrorAction SilentlyContinue
    New-Item build\classes, build\dex -ItemType Directory | Out-Null
    Invoke-Tool "$tools\aapt2.exe" @("compile", "--dir", "res", "-o", "build\res.zip")
    Invoke-Tool "$tools\aapt2.exe" @("link", "-I", $androidJar, "--manifest", "AndroidManifest.xml", "-o", "build\base.apk", "build\res.zip")
    $sources = Get-ChildItem src -Recurse -Filter *.java | ForEach-Object FullName
    Invoke-Tool "javac" (@("-nowarn", "-Xlint:-options", "-encoding", "UTF-8", "--release", "8", "-classpath", $androidJar, "-d", "build\classes") + $sources)
    Invoke-Tool "javac" @("-encoding", "UTF-8", "-classpath", "build\classes", "-d", "build\test", "test\BatchClockTest.java")
    Invoke-Tool "java" @("-classpath", "build\classes;build\test", "org.twinpose.cam.BatchClockTest")
    $classes = Get-ChildItem build\classes -Recurse -Filter *.class | ForEach-Object FullName
    Invoke-Tool "$tools\d8.bat" (@("--release", "--min-api", "26", "--lib", $androidJar, "--output", "build\dex") + $classes)
    Copy-Item build\base.apk build\unaligned.apk
    Invoke-Tool "jar" @("uf", "build\unaligned.apk", "-C", "build\dex", "classes.dex")
    Invoke-Tool "$tools\zipalign.exe" @("-f", "4", "build\unaligned.apk", "build\aligned.apk")

    # A debug key is enough for sideloading; updates need the same key, so it is kept in the user profile.
    $keystore = "$env:USERPROFILE\.android\debug.keystore"
    if (-not (Test-Path $keystore)) {
        New-Item (Split-Path $keystore) -ItemType Directory -Force | Out-Null
        Invoke-Tool "keytool" @("-genkeypair", "-keystore", $keystore, "-storepass", "android", "-keypass", "android", "-alias", "androiddebugkey", "-keyalg", "RSA", "-keysize", "2048", "-validity", "10000", "-dname", "CN=Android Debug,O=Android,C=US")
    }
    Invoke-Tool "$tools\apksigner.bat" @("sign", "--ks", $keystore, "--ks-pass", "pass:android", "--out", "build\TwinCam.apk", "build\aligned.apk")
    Write-Host "Built $PSScriptRoot\build\TwinCam.apk"

    if ($Install) {
        $target = if ($Serial) { @("-s", $Serial) } else { @() }
        Invoke-Tool "$sdk\platform-tools\adb.exe" ($target + @("install", "-r", "-g", "build\TwinCam.apk"))
        Invoke-Tool "$sdk\platform-tools\adb.exe" ($target + @("shell", "am", "start", "-n", "org.twinpose.cam/.MainActivity"))
    }
} finally {
    Pop-Location
}
