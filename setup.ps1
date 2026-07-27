# One-shot setup: backend deps, frontend deps, Ollama, and the model.
# Run from the project root:
#   powershell -ExecutionPolicy Bypass -File setup.ps1
# or:
#   npm run setup

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot

function Write-Step($n, $msg) { Write-Host "`n== $n == $msg" -ForegroundColor Cyan }

# --- Read MODEL from .env (default llama3.1:8b) -----------------------------
$model = 'llama3.1:8b'
if (Test-Path '.env') {
    $line = Get-Content '.env' | Where-Object { $_ -match '^\s*MODEL=' } | Select-Object -First 1
    if ($line) { $model = ($line -replace '^\s*MODEL=', '').Trim() }
}

# --- 1. Python backend ------------------------------------------------------
Write-Step '1/4' 'Python backend (.venv + dependencies)'
if (-not (Test-Path '.venv')) { python -m venv .venv }
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $py -m pip install --upgrade pip
& $py -m pip install -e ".[dev]"

# --- 2. Frontend ------------------------------------------------------------
Write-Step '2/4' 'Frontend (npm install)'
Push-Location frontend
try { npm install } finally { Pop-Location }

# --- 3. Ollama --------------------------------------------------------------
Write-Step '3/4' 'Ollama runtime'
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host 'Installing Ollama via winget...'
        winget install --id Ollama.Ollama -e --silent `
            --accept-source-agreements --accept-package-agreements
        # Refresh PATH so `ollama` is usable in this same session.
        $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' +
                    [Environment]::GetEnvironmentVariable('Path', 'User')
    }
    else {
        Write-Warning 'winget not found. Install Ollama manually from https://ollama.com/download, then re-run.'
        exit 1
    }
}

# --- 4. Model ---------------------------------------------------------------
Write-Step '4/4' "Model: $model"
function Test-Ollama {
    try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 http://127.0.0.1:11434/api/tags | Out-Null; $true }
    catch { $false }
}
if (-not (Test-Ollama)) {
    Write-Host 'Starting Ollama server...'
    Start-Process -WindowStyle Hidden ollama -ArgumentList 'serve'
    for ($i = 0; $i -lt 20 -and -not (Test-Ollama); $i++) { Start-Sleep -Seconds 1 }
}
ollama pull $model

Write-Host "`nSetup complete. Start the app with:  npm run dev" -ForegroundColor Green
