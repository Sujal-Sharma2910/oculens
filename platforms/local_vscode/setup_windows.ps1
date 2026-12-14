# OcuLens AI v3.3.11 — Windows VS Code + RTX 4050 Setup Script (PowerShell)
$ErrorActionPreference = "Stop"
Write-Host "=== OcuLens AI v3.3.11 — Creating local .venv for RTX 4050 ===" -ForegroundColor Cyan

if (-Not (Test-Path ".venv")) {
    python -m venv .venv
}
.\.venv\Scripts\python.exe -m pip install --upgrade pip

Write-Host "Installing PyTorch with CUDA 12.4 support for RTX 4050..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

Write-Host "Installing project dependencies..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "Verifying RTX 4050 CUDA visibility..." -ForegroundColor Green
.\.venv\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
