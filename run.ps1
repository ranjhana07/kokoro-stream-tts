# Start everything: Ollama first (waits until it is ready), then the website.
# Usage (PowerShell, from the project folder):  .\run.ps1   then open http://localhost:8000
# The same two steps on their own:  .\start-ollama.ps1  and  .\start-app.ps1
param(
    [int]$Port = 8000
)
Set-Location $PSScriptRoot
& (Join-Path $PSScriptRoot "start-ollama.ps1")
& (Join-Path $PSScriptRoot "start-app.ps1") -Port $Port
