# Start Ollama (the local language models) and wait until it answers.
# Usage (PowerShell, from the project folder):  .\start-ollama.ps1
# Ollama normally starts with Windows; this makes sure it is running and ready.
$ErrorActionPreference = "Stop"

function Test-Ollama {
    try { Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

if (Test-Ollama) {
    Write-Host "Ollama is ready." -ForegroundColor Green
    exit 0
}

$ollamaApp = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama app.exe"
if (-not (Get-Process "ollama" -ErrorAction SilentlyContinue)) {
    if (-not (Test-Path $ollamaApp)) {
        Write-Host "Ollama is not installed. Get it from https://ollama.com, then run: ollama pull qwen2.5:1.5b and ollama pull llama3.2" -ForegroundColor Red
        exit 1
    }
    Write-Host "Starting Ollama..." -ForegroundColor Cyan
    Start-Process -FilePath $ollamaApp
}

Write-Host "Waiting for Ollama" -NoNewline -ForegroundColor Cyan
foreach ($i in 1..60) {
    if (Test-Ollama) {
        Write-Host ""
        Write-Host "Ollama is ready." -ForegroundColor Green
        exit 0
    }
    Write-Host "." -NoNewline
    Start-Sleep -Seconds 1
}
Write-Host ""
Write-Host "Ollama did not answer within 60 s. The app still works in offline mode and switches to Ollama by itself once it is up." -ForegroundColor Yellow
exit 1
