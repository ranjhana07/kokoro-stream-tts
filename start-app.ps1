# Start the onboarding portal website (Kokoro voice on the GPU, next to Qwen and Llama in Ollama).
# Usage (PowerShell, from the project folder):  .\start-app.ps1   then open http://localhost:8000
# Start Ollama first (.\start-ollama.ps1) for model-written answers; if it starts later, the app
# notices within 15 seconds and switches from offline mode by itself.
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
# The GPU runs the models: Qwen and Llama (in Ollama) and the Kokoro voice. Text processing,
# phonemizing and search stay on the CPU.
$defaults = @{
    KOKORO_ENGINE           = "kokoro"
    KOKORO_PROVIDERS        = "auto"
    KOKORO_PHONEMIZER       = "espeak"
    KOKORO_MODEL_PATH       = "models/kokoro-v1.0.onnx"
    KOKORO_VOICES_PATH      = "models/voices-v1.0.bin"
    KOKORO_VOCAB_PATH       = "models/config.json"
}
foreach ($name in $defaults.Keys) {
    if (-not [Environment]::GetEnvironmentVariable($name)) { Set-Item -Path "env:$name" -Value $defaults[$name] }
}
$env:PYTHONIOENCODING = "utf-8"

# An older server still holding the port would keep answering the browser with old code.
$holder = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($holder) {
    $old = Get-Process -Id $holder.OwningProcess -ErrorAction SilentlyContinue
    Write-Host "Port $Port is already in use by $($old.ProcessName) (started $($old.StartTime))." -ForegroundColor Yellow
    Write-Host "That older server would keep answering your browser. Stop it with:" -ForegroundColor Yellow
    Write-Host "  Stop-Process -Id $($holder.OwningProcess) -Force" -ForegroundColor Yellow
    Write-Host "then run this script again, or pick another port: .\start-app.ps1 -Port 8001" -ForegroundColor Yellow
    exit 1
}

Write-Host "Starting on http://localhost:$Port  (first start takes ~30 s while models load; Ctrl+C to stop)" -ForegroundColor Green
& $python -m flask --app kokoro_stream.wsgi run --host 127.0.0.1 --port $Port --with-threads
