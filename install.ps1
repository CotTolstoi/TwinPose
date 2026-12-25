<#
.SYNOPSIS
    Installs TwinPose dependencies for Windows + NVIDIA CUDA.

.DESCRIPTION
    Locates Python (py launcher or python), creates/uses .venv (unless -UseSystemPython is set),
    removes conflicting ONNX Runtime CPU/DirectML packages, installs requirements.txt,
    reinstalls onnxruntime-gpu[cuda,cudnn] if rtmlib pulled CPU onnxruntime over it,
    and runs a CUDAExecutionProvider smoke-check.

.PARAMETER UseSystemPython
    Install directly into the detected system Python instead of creating/using .venv.
#>
[CmdletBinding()]
param(
    [switch]$UseSystemPython
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

function Resolve-PythonCommand {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($argsCandidate in @(@("-3.12"), @("-3"), @())) {
            & py @argsCandidate --version *> $null
            if ($LASTEXITCODE -eq 0) {
                return @{ Exe = "py"; Args = $argsCandidate }
            }
        }
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        & python --version *> $null
        if ($LASTEXITCODE -eq 0) {
            return @{ Exe = "python"; Args = @() }
        }
    }
    throw "Python was not found. Install Python 3.12 (https://www.python.org/downloads/) and re-run install.ps1."
}

$basePy = Resolve-PythonCommand
$baseVer = (& $basePy.Exe @($basePy.Args) --version) 2>&1
Write-Host "[install] Detected base Python: $baseVer" -ForegroundColor Cyan

if ($UseSystemPython) {
    $targetPy = (& $basePy.Exe @($basePy.Args) -c "import sys; print(sys.executable)").Trim()
    if (-not $targetPy -or $LASTEXITCODE -ne 0) {
        throw "Failed to resolve system Python executable."
    }
    Write-Host "[install] Using system Python: $targetPy" -ForegroundColor Yellow
} else {
    $venvDir = Join-Path $RepoRoot ".venv"
    $targetPy = Join-Path $venvDir "Scripts\python.exe"
    if (-not (Test-Path $targetPy)) {
        Write-Host "[install] Creating virtual environment at $venvDir ..." -ForegroundColor Cyan
        & $basePy.Exe @($basePy.Args) -m venv $venvDir
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create virtual environment at $venvDir."
        }
    } else {
        Write-Host "[install] Reusing existing virtual environment at $venvDir" -ForegroundColor Cyan
    }
}

Write-Host "[install] Removing conflicting onnxruntime / onnxruntime-directml packages (if present)..." -ForegroundColor Cyan
& $targetPy -m pip uninstall -y onnxruntime onnxruntime-directml
if ($LASTEXITCODE -ne 0) {
    Write-Host "[install] Warning: pip uninstall returned exit code $LASTEXITCODE (continuing)." -ForegroundColor Yellow
}

$requirementsPath = Join-Path $RepoRoot "requirements.txt"
Write-Host "[install] Installing dependencies from $requirementsPath ..." -ForegroundColor Cyan
& $targetPy -m pip install -r $requirementsPath
if ($LASTEXITCODE -ne 0) {
    throw "pip install -r requirements.txt failed with exit code $LASTEXITCODE."
}

# Verify rtmlib did not pull CPU 'onnxruntime' over 'onnxruntime-gpu'.
$ortCheckScript = @"
import importlib.metadata as md
names = {d.metadata['Name'].lower() for d in md.distributions() if 'Name' in d.metadata}
print('HAS_CPU_ORT=' + ('1' if 'onnxruntime' in names else '0'))
print('HAS_DML_ORT=' + ('1' if 'onnxruntime-directml' in names else '0'))
"@
$ortState = (& $targetPy -c $ortCheckScript) -join "`n"
if ($ortState -match "HAS_CPU_ORT=1" -or $ortState -match "HAS_DML_ORT=1") {
    Write-Host "[install] Detected conflicting ONNX Runtime package pulled by a dependency; restoring onnxruntime-gpu[cuda,cudnn]..." -ForegroundColor Yellow
    & $targetPy -m pip uninstall -y onnxruntime onnxruntime-directml
    & $targetPy -m pip install --force-reinstall --no-deps "onnxruntime-gpu[cuda,cudnn]>=1.32.0"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to reinstall onnxruntime-gpu[cuda,cudnn]."
    }
}

Write-Host "[install] Running ONNX Runtime CUDA smoke-check..." -ForegroundColor Cyan
$smokeScript = @"
import os, sys
from pathlib import Path
import onnxruntime as ort

dll_handles = []
if sys.platform == 'win32':
    extra_dirs = []
    for sp in sys.path:
        nvidia_dir = Path(sp) / 'nvidia'
        if not nvidia_dir.is_dir():
            continue
        for bin_dir in nvidia_dir.glob('**/bin'):
            for candidate in (bin_dir, bin_dir / 'x64', bin_dir / 'x86_64'):
                if candidate.is_dir():
                    s = str(candidate)
                    if s not in extra_dirs:
                        extra_dirs.append(s)
                    try:
                        dll_handles.append(os.add_dll_directory(s))
                    except OSError:
                        pass
    if extra_dirs:
        cur = os.environ.get('PATH', '')
        cur_parts = [p for p in cur.split(os.pathsep) if p]
        prefix = [d for d in extra_dirs if d not in cur_parts]
        if prefix:
            os.environ['PATH'] = os.pathsep.join(prefix + cur_parts)

print('ort.__version__:', ort.__version__)
if hasattr(ort, 'preload_dlls'):
    try:
        ort.preload_dlls()
        print('ort.preload_dlls(): OK')
    except Exception as exc:
        print(f'ort.preload_dlls(): FAILED ({exc})')
else:
    print('ort.preload_dlls(): not available in this ORT build')

providers = ort.get_available_providers()
print('ort.get_available_providers():', providers)
if 'CUDAExecutionProvider' in providers:
    print('CUDA_STATUS=ACTIVE')
    sys.exit(0)
else:
    print('CUDA_STATUS=INACTIVE')
    sys.exit(2)
"@
& $targetPy -c $smokeScript
$smokeExit = $LASTEXITCODE

if ($smokeExit -eq 0) {
    Write-Host "[install] SUCCESS: CUDAExecutionProvider is active!" -ForegroundColor Green
    if (-not $UseSystemPython) {
        Write-Host "[install] Launch TwinPose with: .\.venv\Scripts\python.exe twinpose_launcher.py" -ForegroundColor Green
    } else {
        Write-Host "[install] Launch TwinPose with: python twinpose_launcher.py" -ForegroundColor Green
    }
} else {
    Write-Host "[install] WARNING: CUDAExecutionProvider is NOT active." -ForegroundColor Yellow
    Write-Host "[install] Check that:" -ForegroundColor Yellow
    Write-Host "  1) An NVIDIA GPU driver supporting CUDA 13 (for onnxruntime-gpu 1.32+) is installed." -ForegroundColor Yellow
    Write-Host "  2) onnxruntime-gpu[cuda,cudnn] installed cleanly (re-run install.ps1 if needed)." -ForegroundColor Yellow
    exit 1
}
