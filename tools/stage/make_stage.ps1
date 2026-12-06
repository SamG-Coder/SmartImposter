# Make a private staging folder for engine captures (tools/stage/README.md).
#
#   powershell -ExecutionPolicy Bypass -File tools\stage\make_stage.ps1 D:\SmartImposter-stage-<name>
#
# The engine prunes and rewrites assets\cache while it runs, so it never runs on the shared
# D:\SmartImposter\assets. A stage has its own assets\cache and shots; the large read-only asset
# folders are directory junctions to the shared ones; the few cache files the engine needs at
# start-up are copies.
param(
    [Parameter(Mandatory = $true)][string]$Stage,
    [string]$Shared = "D:\SmartImposter\assets"
)
$ErrorActionPreference = "Stop"
if (Test-Path $Stage) { throw "$Stage exists: pick a new folder (a stage is never shared)" }
New-Item -ItemType Directory -Force "$Stage\assets\cache", "$Stage\shots", "$Stage\bin" | Out-Null
foreach ($name in @("aircraft", "dlss", "earth", "grass", "megaplants", "procedural", "props", "rider", "species", "species_palm", "species_snow", "textures")) {
    New-Item -ItemType Junction -Path "$Stage\assets\$name" -Target "$Shared\$name" | Out-Null
}
Copy-Item "$Shared\black_alder.mtree" "$Stage\assets\"
foreach ($f in @("cloud_noise.bin", "erosion_v2_1024_72000.bin", "weather_map.bin")) {
    Copy-Item "$Shared\cache\$f" "$Stage\assets\cache\"
}
foreach ($d in @("forest", "tex")) {
    Copy-Item -Recurse "$Shared\cache\$d" "$Stage\assets\cache\$d"
}
Write-Output "stage ready: $Stage"
