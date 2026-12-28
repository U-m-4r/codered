# One-time laptop setup. Run from PowerShell in the repo folder:   .\setup.ps1
# Installs uv, Python 3.11, the project venv, the laptop packages and the MediaPipe hand model.
# Everything goes inside this folder (tools\, cache\, .venv\, models\); nothing system-wide.
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$env:UV_CACHE_DIR          = "$root\cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$root\tools\python"
$env:UV_PYTHON_BIN_DIR     = "$root\tools\python\bin"
$uv = "$root\tools\uv\bin\uv.exe"

# 1. uv (needs any existing Python with pip, only for this bootstrap step)
if (-not (Test-Path $uv)) {
    Write-Host "Installing uv into tools\uv ..."
    python -m pip install --quiet --target "$root\tools\uv" uv
}

# 2. Python 3.11 + venv
& $uv python install 3.11
if (-not (Test-Path "$root\.venv\Scripts\python.exe")) {
    & $uv venv "$root\.venv" --python 3.11
} else {
    # The environment stores full paths, so it stops working when the folder is moved or renamed. This repairs it and keeps the packages.
    $works = $false
    try { & "$root\.venv\Scripts\python.exe" -c "pass" 2>$null; $works = $LASTEXITCODE -eq 0 } catch {}
    if (-not $works) {
        Write-Host "The folder was moved: repairing .venv ..."
        & $uv venv "$root\.venv" --python 3.11 --allow-existing
    }
}

# 3. Packages
& $uv pip install --python "$root\.venv\Scripts\python.exe" -r "$root\requirements-laptop.txt"

# 4. MediaPipe hand-landmarker model
$model = "$root\models\hand_landmarker.task"
if (-not (Test-Path $model)) {
    New-Item -ItemType Directory -Force "$root\models" | Out-Null
    Write-Host "Downloading MediaPipe hand model ..."
    Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile $model
}

# 5. Smoke test
& "$root\.venv\Scripts\python.exe" -c "import cv2, mediapipe; assert hasattr(cv2, 'aruco'); print('OK: opencv', cv2.__version__, '| mediapipe', mediapipe.__version__)"
Write-Host "Setup done. Activate with:  . .\activate.ps1" -ForegroundColor Green
