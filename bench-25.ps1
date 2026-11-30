# 25 concurrent voice questions about one sample document, end to end through the running app.
# Usage (PowerShell, from the project folder, with the app already running via .\run.ps1):
#   .\bench-25.ps1                      25 streams, about benchmarks\sample-project.md
#   .\bench-25.ps1 -Levels "1,5,10,25"  the full ramp
#   .\bench-25.ps1 -Doc my-doc.pdf      any .txt, .md, .pdf or .docx
# Every question is a real POST /v1/projects/<id>/ask, timed at the client when the first audio
# arrives. The report also reads /metrics before and after, so its numbers can be checked against
# the server's own histograms. Raw rows go to benchmarks\results\assistant-25-streams.json.
param(
    [string]$Levels = "25",
    [string]$Doc = "benchmarks\sample-project.md",
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$url = "http://127.0.0.1:$Port"
try {
    Invoke-RestMethod "$url/healthz" -TimeoutSec 5 | Out-Null
} catch {
    Write-Host "The app is not answering at $url. Start it first with .\run.ps1" -ForegroundColor Red
    exit 1
}

$env:PYTHONPATH = "src"
$env:PYTHONIOENCODING = "utf-8"
& (Join-Path $PSScriptRoot ".venv\Scripts\python.exe") -m kokoro_stream.assistant.bench `
    --url $url --doc $Doc --concurrency $Levels --json benchmarks\results\assistant-25-streams.json
exit $LASTEXITCODE
