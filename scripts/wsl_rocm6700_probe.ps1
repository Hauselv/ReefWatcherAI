param(
    [string]$Distro = "Ubuntu",
    [string]$RocmVenv = "/root/.venvs/aquarium-sam3-rocm"
)

$ErrorActionPreference = "Stop"

$driverInfo = Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\Video\*\*" -ErrorAction SilentlyContinue |
    Where-Object { $_.DriverDesc -like "*AMD Radeon RX 6700 XT*" } |
    Select-Object -First 1 DriverDesc, DriverVersion, DriverDate, RadeonSoftwareVersion, ReleaseVersion

Write-Host "== Windows AMD driver =="
if ($driverInfo) {
    $driverInfo | Format-List
} else {
    Write-Host "No RX 6700 XT driver registry entry found."
}

$probeScript = @'
set -u
ROCM_VENV="__ROCM_VENV__"
export YOLO_CONFIG_DIR=/tmp
export HSA_ENABLE_DXG_DETECTION=1
export HSA_OVERRIDE_GFX_VERSION=10.3.0
export ROCPROFILER_REGISTER_ENABLED=0
export GLOG_minloglevel=3

echo "== WSL devices =="
ls -l /dev/dxg /dev/kfd /dev/dri 2>/dev/null || true

echo
echo "== ROCm tools =="
if command -v rocminfo >/dev/null 2>&1; then
  rocminfo | grep -E "Agent [0-9]|Name:|Marketing Name:|Device Type:|Chip ID:|Compute Unit:|gfx" | head -100 || true
  echo
  echo "== ROCm agent enumerator =="
  rocm_agent_enumerator 2>&1 || true
else
  echo "rocminfo not found. Install ROCm/ROCDXG before this probe can see a GPU."
fi

echo
echo "== PyTorch ROCm enumeration =="
if [ ! -x "$ROCM_VENV/bin/python" ]; then
  echo "ROCm venv not found: $ROCM_VENV"
  exit 2
fi

timeout 25s "$ROCM_VENV/bin/python" - <<'PY'
import torch
print("torch", torch.__version__)
print("torch.version.hip", torch.version.hip)
print("torch.cuda.is_available()", torch.cuda.is_available())
print("torch.cuda.device_count()", torch.cuda.device_count())
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY
enum_status=$?
echo "enumeration_exit=$enum_status"

echo
echo "== PyTorch ROCm kernel smoke =="
timeout 25s "$ROCM_VENV/bin/python" - <<'PY'
import torch
print("before tiny tensor", flush=True)
x = torch.zeros((1,), device="cuda")
torch.cuda.synchronize()
print("after zeros", x.cpu().tolist(), flush=True)
PY
kernel_status=$?
echo "kernel_exit=$kernel_status"
if [ "$kernel_status" -ne 0 ]; then
  echo "ROCm enumerates the RX 6700 XT, but a real GPU operation did not complete."
  echo "Do not run SAM3 on ROCm until this kernel smoke exits with 0."
fi
exit "$kernel_status"
'@

$tempScript = New-TemporaryFile
$exitCode = 1
try {
    $probeScript = $probeScript.Replace("__ROCM_VENV__", $RocmVenv.Replace("'", "'\''"))
    [System.IO.File]::WriteAllText(
        $tempScript.FullName,
        ($probeScript -replace "`r`n", "`n"),
        [System.Text.Encoding]::ASCII
    )
    $tempWindowsPath = $tempScript.FullName.Replace("\", "\\")
    $tempLinuxPath = (wsl -d $Distro -- wslpath -a "$tempWindowsPath").Trim()
    wsl -d $Distro -- bash "$tempLinuxPath"
    $exitCode = $LASTEXITCODE
} finally {
    Remove-Item -LiteralPath $tempScript.FullName -Force -ErrorAction SilentlyContinue
}
exit $exitCode
