param(
    [string]$Python = "3.12",
    [string]$TorchIndexUrl = $env:TORCH_INDEX_URL,
    [switch]$UseSystemSitePackages
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not $TorchIndexUrl) {
    $TorchIndexUrl = "https://download.pytorch.org/whl/cu132"
}

$PythonPath = ""
$IsWindowsOs = [System.Runtime.InteropServices.RuntimeInformation]::IsOSPlatform(
    [System.Runtime.InteropServices.OSPlatform]::Windows
)
if ($IsWindowsOs -and $Python -match '^\d+(\.\d+)?$') {
    try {
        $PythonPath = (& py "-$Python" -c "import sys; print(sys.executable)" 2>$null).Trim()
    } catch {
        $PythonPath = ""
    }
}
if (-not $PythonPath) {
    $PythonPath = (uv python find $Python).Trim()
}
if ($PythonPath -like "*\.venv\*") {
    $SystemPython = (Get-Command python -ErrorAction Stop).Source
    $SystemVersion = (& $SystemPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").Trim()
    if ($SystemVersion -eq $Python) {
        $PythonPath = $SystemPython
    }
}
Write-Host "Using Python: $PythonPath"

if (Test-Path .venv) {
    Write-Host "Using existing .venv. Remove it first to recreate from scratch."
} elseif ($UseSystemSitePackages) {
    uv venv --python $PythonPath --system-site-packages .venv
} else {
    uv venv --python $PythonPath .venv
}
uv pip install --python .venv --upgrade pip

if (-not $UseSystemSitePackages) {
    uv pip install --python .venv torch torchvision --index-url $TorchIndexUrl
}

uv pip install --python .venv -e . --no-deps
uv pip install --python .venv pytest

try {
    uv pip install --python .venv torchcodec --index-url $TorchIndexUrl
} catch {
    Write-Warning "TorchCodec install failed from $TorchIndexUrl. The benchmark will mark TorchCodec backends as skipped."
}

$OptionalPackages = @("av", "decord", "imageio", "imageio-ffmpeg", "pypng")
foreach ($Package in $OptionalPackages) {
    try {
        uv pip install --python .venv $Package
    } catch {
        Write-Warning "Optional package '$Package' failed to install. Its backend will be skipped."
    }
}

$verify = @'
import importlib
import torch

print(f"torch={torch.__version__}")
print(f"torch.cuda={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"cuda_device={torch.cuda.get_device_name(0)}")

try:
    importlib.import_module("torchcodec")
    print("torchcodec=ok")
except Exception as exc:
    message = " ".join(str(exc).split())
    print(f"torchcodec=unavailable: {type(exc).__name__}: {message[:400]}")
'@

$verify | .\.venv\Scripts\python.exe -
