# Speech only, no LLM: 25 concurrent text-to-speech streams, printed as a table.
# Usage (PowerShell, from the project folder):
#   .\tts-25.ps1                         25 streams against the running app (start it with .\start-app.ps1)
#   .\tts-25.ps1 -Levels "1,5,10,25"     the full ramp
#   .\tts-25.ps1 -Prompt long            short, medium or long (benchmarks\prompts\)
#   .\tts-25.ps1 -Standalone             start a separate speech server with the current code (no app needed)
# Each stream is a real POST /v1/tts/stream with its own text (so no cache hits); time to first
# audio is measured when the first audio frame arrives. The report cross-checks the server's own
# tts_time_to_first_audio_seconds in /metrics. Results: benchmarks\results\tts-25-streams.json/.csv
param(
    [string]$Levels = "25",
    [string]$Prompt = "medium",
    [int]$Rounds = 2,
    [int]$Port = 8000,
    [switch]$Standalone
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONPATH = "src"
$env:PYTHONIOENCODING = "utf-8"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$common = @("--scenario", "concurrency", "--prompts", $Prompt, "--streams", $Levels, "--rounds", $Rounds, "--unique-text", "--name", "tts-25-streams")

if ($Standalone) {
    Write-Host "Starting a standalone speech server on the GPU (takes a few seconds)..."
    # onnxruntime's start-up warnings go to the error stream; hide them so the table stays readable.
    # Windows PowerShell turns native stderr into errors when ErrorActionPreference is Stop.
    $ErrorActionPreference = "Continue"
    & $python -m kokoro_stream.bench @common --providers auto 2>$null
    exit $LASTEXITCODE
}

$url = "http://127.0.0.1:$Port"
try {
    Invoke-RestMethod "$url/healthz" -TimeoutSec 5 | Out-Null
} catch {
    Write-Host "The app is not answering at $url. Start it with .\start-app.ps1, or run .\tts-25.ps1 -Standalone" -ForegroundColor Red
    exit 1
}
& $python -m kokoro_stream.bench @common --url $url
exit $LASTEXITCODE
