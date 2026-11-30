# Start the onboarding portal on Windows: Kokoro on the GPU, local models through Ollama.
# Usage (PowerShell, from the project folder):  .\run.ps1
# Then open http://localhost:8000
param(
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "No .venv found. Create it with:  python -m venv .venv  then  .venv\Scripts\pip install -e "".[serve,kokoro-gpu]""" -ForegroundColor Red
    exit 1
}

# Defaults for this machine; anything already set in the environment wins.
$defaults = @{
    KOKORO_ENGINE      = "kokoro"
    KOKORO_PHONEMIZER  = "espeak"
    KOKORO_MODEL_PATH  = "models/kokoro-v1.0.onnx"
    KOKORO_VOICES_PATH = "models/voices-v1.0.bin"
    KOKORO_VOCAB_PATH  = "models/config.json"
}
foreach ($name in $defaults.Keys) {
    if (-not [Environment]::GetEnvironmentVariable($name)) { Set-Item -Path "env:$name" -Value $defaults[$name] }
}
$env:PYTHONIOENCODING = "utf-8"

# The app looks for Ollama once, when it starts. Right after Windows starts, Ollama can still be
# loading, so start it if needed and wait until it answers; otherwise the app runs in offline mode.
function Test-Ollama {
    try { Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}
if (-not (Test-Ollama)) {
    $ollamaApp = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama app.exe"
    if (-not (Get-Process "ollama" -ErrorAction SilentlyContinue) -and (Test-Path $ollamaApp)) {
        Write-Host "Starting Ollama..." -ForegroundColor Cyan
        Start-Process -FilePath $ollamaApp
    }
    Write-Host "Waiting for Ollama" -NoNewline -ForegroundColor Cyan
    $ready = $false
    foreach ($i in 1..60) {
        if (Test-Ollama) { $ready = $true; break }
        Write-Host "." -NoNewline
        Start-Sleep -Seconds 1
    }
    Write-Host ""
    if (-not $ready) {
        Write-Host "Ollama did not start within 60 s. The app will run in offline mode (quoting the docs); start Ollama and run this script again." -ForegroundColor Yellow
    }
}
if (Test-Ollama) { Write-Host "Ollama is ready." -ForegroundColor Green }

Write-Host "Starting on http://localhost:$Port  (first start takes ~30 s while models load; Ctrl+C to stop)" -ForegroundColor Green
& $python -m flask --app kokoro_stream.wsgi run --host 127.0.0.1 --port $Port --with-threads
