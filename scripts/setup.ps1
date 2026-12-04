# One-time setup for FRIDAY on Windows. Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

Write-Host "== FRIDAY setup ==" -ForegroundColor Cyan

# 1. Python 3.12 (best supported by the speech and OpenVINO libraries)
$py = $null
try { & py -3.12 --version *> $null; if ($LASTEXITCODE -eq 0) { $py = "py -3.12" } } catch {}
if (-not $py) {
    Write-Host "Python 3.12 not found. Installing it with winget..."
    winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
    $py = "py -3.12"
}

# 2. A private Python environment inside the project folder
if (-not (Test-Path .venv)) { Invoke-Expression "$py -m venv .venv" }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip --quiet
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt --quiet

# 3. Models: speech (~850 MB) and the offline brain (~2.5 GB)
& .\.venv\Scripts\python.exe -m friday.setup_models --local

# 4. Settings files
if (-not (Test-Path config.toml)) { Copy-Item config.example.toml config.toml }
if (-not (Test-Path .env)) { Copy-Item .env.example .env }

Write-Host ""
Write-Host "Done. Next:" -ForegroundColor Green
Write-Host "  1. Put your free Groq key in .env (https://console.groq.com/keys). Optional: FRIDAY works offline without it."
Write-Host "  2. Start FRIDAY:  scripts\start.ps1"
