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

try {
    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -TimeoutSec 2 | Out-Null
} catch {
    Write-Host "Ollama is not running. Start the Ollama app first; answers fall back to quoting the docs until it is up." -ForegroundColor Yellow
}

Write-Host "Starting on http://localhost:$Port  (first start takes ~30 s while models load; Ctrl+C to stop)" -ForegroundColor Green
& $python -m flask --app kokoro_stream.wsgi run --host 127.0.0.1 --port $Port --with-threads
