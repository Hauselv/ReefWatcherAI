param(
    [string]$Distro = "Ubuntu",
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
}

wsl -d $Distro -- bash -lc "cd '$quotedProjectPath' && YOLO_CONFIG_DIR=/tmp ${rocmEnv}${venvPath}/bin/aquarium-sam3-check --config config.yaml"
exit $LASTEXITCODE
