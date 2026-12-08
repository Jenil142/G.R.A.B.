param(
    [string]$IsaacLabDir = $env:ISAACLAB_PATH
)

$ErrorActionPreference = "Stop"

if (-not $IsaacLabDir) {
    Write-Error "Set -IsaacLabDir <path-to-IsaacLab> or define ISAACLAB_PATH environment variable."
    exit 1
}

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$UrdfPath = Join-Path $RepoRoot "ros2_ws\src\grab_usd_description\urdf\grab_usd_robot.urdf"
$UsdOut = Join-Path $PSScriptRoot "assets\grab_robot_92cm.usd"
$IsaacLabBat = Join-Path $IsaacLabDir "isaaclab.bat"
$ConvertScript = Join-Path $IsaacLabDir "scripts\tools\convert_urdf.py"

if (-not (Test-Path $IsaacLabBat)) {
    Write-Error "isaaclab.bat not found at $IsaacLabBat"
    exit 1
}

Write-Host "Converting $UrdfPath -> $UsdOut"
& $IsaacLabBat -p $ConvertScript `
    $UrdfPath `
    $UsdOut `
    --joint-stiffness 0.0 `
    --joint-damping 0.0 `
    --joint-target-type none

Write-Host "Done. USD saved to $UsdOut"
