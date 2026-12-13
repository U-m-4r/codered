# Run a simulator script with the Isaac environment:  sim\run.ps1 replay.py --kind human --limit 1
. E:\isaacsim\activate.ps1 | Out-Null
$env:PYTHONUNBUFFERED = "1"
python "$PSScriptRoot\$($args[0])" @($args | Select-Object -Skip 1)
