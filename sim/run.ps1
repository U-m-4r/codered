# Run a simulator script with the Isaac environment:  sim\run.ps1 replay.py --kind human --limit 1
# Isaac Sim is expected in a folder "isaacsim" next to this repo. If yours is elsewhere, set the environment variable ISAAC_HOME to its folder.
$isaac = if ($env:ISAAC_HOME) { $env:ISAAC_HOME } else { Join-Path (Split-Path (Split-Path $PSScriptRoot)) "isaacsim" }
if (-not (Test-Path "$isaac\activate.ps1")) {
    Write-Host "STOP: no Isaac Sim environment in $isaac. Set ISAAC_HOME to its folder." -ForegroundColor Red
    exit 1
}
. "$isaac\activate.ps1" | Out-Null
$env:PYTHONUNBUFFERED = "1"
python "$PSScriptRoot\$($args[0])" @($args | Select-Object -Skip 1)
