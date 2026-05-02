# GradViz Production Launcher (Unified)
Write-Host "--- GradViz Unified Production Build ---" -ForegroundColor Magenta

# 1. Build Frontend
Write-Host "[1/2] Building Frontend..." -ForegroundColor Cyan
if (-not (Test-Path "frontend/node_modules")) {
    Write-Host "Installing dependencies..." -ForegroundColor Yellow
    Push-Location frontend
    npm install
    Pop-Location
}

Push-Location frontend
npm run build
Pop-Location

# 2. Start Unified Server
Write-Host "[2/2] Launching Unified Backend (Serving API + Frontend)..." -ForegroundColor Green
Write-Host "App will be available at http://localhost:8000" -ForegroundColor White

# Ensure backend folder is in python path
$env:PYTHONPATH = "."
python backend/main.py
