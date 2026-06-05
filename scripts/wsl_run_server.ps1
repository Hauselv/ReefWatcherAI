param(
    [string]$Distro = "Ubuntu",
    [int]$Port = 8001,
    [switch]$ExperimentalRocm6700XT
)

$ErrorActionPreference = "Stop"
$projectWindowsPath = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$projectLinuxPath = (wsl -d $Distro -- wslpath -a "$projectWindowsPath").Trim()
$quotedProjectPath = $projectLinuxPath.Replace("'", "'\''")
$venvPath = "/root/.venvs/aquarium-sam3"
$rocmEnv = ""
if ($ExperimentalRocm6700XT) {
    $venvPath = "/root/.venvs/aquarium-sam3-rocm"
    $rocmEnv = "HSA_ENABLE_DXG_DETECTION=1 HSA_OVERRIDE_GFX_VERSION=10.3.0 ROCPROFILER_REGISTER_ENABLED=0 GLOG_minloglevel=3 "
    Write-Host "Running ROCm kernel smoke before starting the server..."
    & (Join-Path $PSScriptRoot "wsl_rocm6700_probe.ps1") -Distro $Distro -RocmVenv $venvPath
    if ($LASTEXITCODE -ne 0) {
        throw "ROCm kernel smoke failed. Start without -ExperimentalRocm6700XT for the CPU fallback."
    }
}

wsl -d $Distro -- bash -lc "cd '$quotedProjectPath' && YOLO_CONFIG_DIR=/tmp ${rocmEnv}${venvPath}/bin/python -m aquarium_monitor.app --host 0.0.0.0 --port $Port"
