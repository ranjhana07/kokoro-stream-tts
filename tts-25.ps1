# Speech only, no LLM: 25 concurrent text-to-speech streams against the running app.
# Usage (PowerShell, from the project folder, with the app running via .\run.ps1 or .\start-app.ps1):
#   .\tts-25.ps1                         25 streams of the medium prompt, two rounds
#   .\tts-25.ps1 -Levels "1,5,10,25"     the full ramp
#   .\tts-25.ps1 -Prompt long            short, medium or long (benchmarks\prompts\)
# Each stream is a real POST /v1/tts/stream; time to first audio is measured when the first audio
# frame arrives. The report cross-checks the server's own tts_time_to_first_audio_seconds in /metrics.
# Results: benchmarks\results\tts-25-streams.json and .csv
param(
    [string]$Levels = "25",
    [string]$Prompt = "medium",
    [int]$Rounds = 2,
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$url = "http://127.0.0.1:$Port"
try {
    $health = Invoke-RestMethod "$url/healthz" -TimeoutSec 5
    Write-Host "Server: $($health.engine) on $($health.device)"
} catch {
    Write-Host "The app is not answering at $url. Start it first with .\start-app.ps1 (Ollama is not needed)" -ForegroundColor Red
    exit 1
}

$env:PYTHONPATH = "src"
$env:PYTHONIOENCODING = "utf-8"
& (Join-Path $PSScriptRoot ".venv\Scripts\python.exe") -m kokoro_stream.bench `
    --scenario concurrency --url $url --prompts $Prompt --streams $Levels --rounds $Rounds --name tts-25-streams --unique-text
exit $LASTEXITCODE
