& "$PSScriptRoot\run.ps1" replay.py --kind control
& "$PSScriptRoot\run.ps1" replay.py --kind human --jitter_mm 5
& "$PSScriptRoot\run.ps1" replay.py --kind "$(Split-Path $PSScriptRoot)\tests\out\test_plans"
