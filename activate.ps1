# Run from PowerShell in the repo folder:   . .\activate.ps1
# Activates the project venv and keeps every cache/download inside the repo folder.
$root = $PSScriptRoot
$env:UV_CACHE_DIR          = "$root\cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$root\tools\python"
$env:UV_PYTHON_BIN_DIR     = "$root\tools\python\bin"
$env:UV_TOOL_DIR           = "$root\tools\uv-tools"
$env:PIP_CACHE_DIR         = "$root\cache\pip"
$env:HF_HOME               = "$root\cache\huggingface"
$env:TORCH_HOME            = "$root\cache\torch"
$env:MPLCONFIGDIR          = "$root\cache\matplotlib"
$env:GLOG_minloglevel      = "2"   # quiet MediaPipe logs
$env:PATH = "$root\tools\uv\bin;$env:PATH"

if (-not (Test-Path "$root\.venv\Scripts\Activate.ps1")) {
    Write-Host "No .venv found. Run .\setup.ps1 first." -ForegroundColor Yellow
    return
}
. "$root\.venv\Scripts\Activate.ps1"
$works = $false
try { python -c "pass" 2>$null; $works = $LASTEXITCODE -eq 0 } catch {}
if (-not $works) {
    Write-Host "The environment does not start. Was the folder moved? Run .\setup.ps1 again, it repairs this." -ForegroundColor Yellow
    return
}
Write-Host "codered env active ($(python --version 2>&1)) - caches in $root" -ForegroundColor Green
