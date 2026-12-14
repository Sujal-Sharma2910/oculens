# OcuLens AI — Single-Command Production Launcher (Windows PowerShell)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

# 1. Build React production bundle if not already built
if (-not (Test-Path "frontend\dist\index.html")) {
    Write-Host "[1/3] Building React production UI (frontend\dist)..." -ForegroundColor Cyan
    Push-Location "frontend"
    npm run build
    Pop-Location
} else {
    Write-Host "[1/3] Found built React UI at frontend\dist\index.html" -ForegroundColor Green
}

# 2. Launch browser once server starts listening
Write-Host "[2/3] Opening http://127.0.0.1:8080 in your browser..." -ForegroundColor Cyan
Start-Job -ScriptBlock {
    Start-Sleep -Seconds 5
    Start-Process "http://127.0.0.1:8080"
} | Out-Null

# 3. Start single unified FastAPI + UI server on CUDA
Write-Host "[3/3] Starting OcuLens AI (Ensemble + Stage-0 Gatekeeper + OD/OC U-Net) on http://127.0.0.1:8080 ..." -ForegroundColor Green
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8080

