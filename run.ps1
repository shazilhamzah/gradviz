# GradViz Automation Script

Write-Host "--- GradViz Launcher ---" -ForegroundColor Magenta

# 1. Start Backend
Write-Host "[1/2] Launching Backend (FastAPI)..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd backend; python main.py"

# 2. Start Frontend
Write-Host "[2/2] Launching Frontend (Vite)..." -ForegroundColor Cyan
if (-not (Test-Path "frontend/node_modules")) {
    Write-Host "node_modules not found. Running npm install first..." -ForegroundColor Yellow
    Start-Process powershell -Wait -ArgumentList "-Command", "cd frontend; npm install"
}
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd frontend; npm run dev"

Write-Host "`nAll systems go! Check the new windows for logs." -ForegroundColor White
