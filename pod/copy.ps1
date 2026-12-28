# Run on the laptop, from the repo folder. Address and port are on the pod's page under Connect > "SSH over exposed TCP".
#   pod\copy.ps1 upload   -Address 1.2.3.4 -Port 12345        demos -> pod (about 175 MB)
#   pod\copy.ps1 download -Address 1.2.3.4 -Port 12345        results, videos, reports -> outputs\
#   pod\copy.ps1 weights  -Address 1.2.3.4 -Port 12345        the two trained brains -> outputs\ (about 13 GB)
param([Parameter(Mandatory)][ValidateSet("upload", "download", "weights")]$What, [Parameter(Mandatory)]$Address, [Parameter(Mandatory)][int]$Port, $Key = "$HOME\.ssh\runpod")
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot
$Remote = "/workspace/codered"
function Invoke-Pod($Command) { ssh -i $Key -p $Port "root@$Address" $Command; if ($LASTEXITCODE) { throw "The pod reported an error" } }
function Copy-Pod($From, $To) { scp -i $Key -P $Port $From $To; if ($LASTEXITCODE) { throw "Copying failed" } }
New-Item -ItemType Directory -Force "$Root\outputs" | Out-Null
$Tar = "$Root\outputs\transfer.tar"
if ($What -eq "upload") {
    tar -cf $Tar -C "$Root\data" lerobot
    if ($LASTEXITCODE) { throw "Packing failed" }
    Copy-Pod $Tar "root@${Address}:/workspace/transfer.tar"
    Invoke-Pod "tar -xf /workspace/transfer.tar -C $Remote/data && rm /workspace/transfer.tar && ls $Remote/data/lerobot"
} else {
    $Pick = if ($What -eq "download") { "--exclude='checkpoint-*' --exclude=transfer.tar outputs" } else { "outputs/human/checkpoint-5000 outputs/control/checkpoint-5000" }
    Invoke-Pod "tar -cf /workspace/transfer.tar -C $Remote $Pick"
    Copy-Pod "root@${Address}:/workspace/transfer.tar" $Tar
    tar -xf $Tar -C $Root
    if ($LASTEXITCODE) { throw "Unpacking failed" }
    Invoke-Pod "rm /workspace/transfer.tar"
}
Remove-Item $Tar
Write-Host "Done: $What" -ForegroundColor Green
