param(
    [string]$RepoId = "facebook/sam3",
    [string]$Filename = "sam3.pt",
    [string]$OutputPath = "models/sam3.pt",
    [string]$Python = ".\.venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonPath = if ([System.IO.Path]::IsPathRooted($Python)) { $Python } else { Join-Path $projectRoot $Python }
$outputFullPath = if ([System.IO.Path]::IsPathRooted($OutputPath)) { $OutputPath } else { Join-Path $projectRoot $OutputPath }
$outputDir = Split-Path -Parent $outputFullPath
New-Item -ItemType Directory -Force -Path $outputDir | Out-Null

$downloadScript = @'
import os
from pathlib import Path
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError

repo_id = "__REPO_ID__"
filename = "__FILENAME__"
output_path = Path(r"__OUTPUT_PATH__")

try:
    downloaded = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(output_path.parent),
            token=os.environ.get("HF_TOKEN"),
        )
    )
except GatedRepoError as exc:
    print("SAM3 weights are gated on Hugging Face.")
    if getattr(exc, "response", None) is not None:
        message = exc.response.headers.get("x-error-message")
        if message:
            print(message)
    print("Open https://huggingface.co/facebook/sam3, log in, accept Meta's terms, then set HF_TOKEN and rerun this script.")
    raise SystemExit(2)

if downloaded.resolve() != output_path.resolve():
    if output_path.exists():
        output_path.unlink()
    downloaded.replace(output_path)

size_gb = output_path.stat().st_size / (1024 ** 3)
print(f"Downloaded {output_path} ({size_gb:.2f} GB)")
'@

$downloadScript = $downloadScript.Replace("__REPO_ID__", $RepoId)
$downloadScript = $downloadScript.Replace("__FILENAME__", $Filename)
$downloadScript = $downloadScript.Replace("__OUTPUT_PATH__", $outputFullPath)

$tempPython = New-TemporaryFile
try {
    [System.IO.File]::WriteAllText(
        $tempPython.FullName,
        ($downloadScript -replace "`r`n", "`n"),
        [System.Text.Encoding]::UTF8
    )
    & $pythonPath $tempPython.FullName
    $exitCode = $LASTEXITCODE
} finally {
    Remove-Item -LiteralPath $tempPython.FullName -Force -ErrorAction SilentlyContinue
}
exit $exitCode
