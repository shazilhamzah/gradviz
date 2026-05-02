# GradViz Test Runner

Write-Host "--- Running All Tests ---" -ForegroundColor Magenta

# Set PYTHONPATH to project root so imports like 'from backend.core.engine import Value' work
$env:PYTHONPATH = (Get-Item .).FullName

$testFiles = Get-ChildItem -Path "backend/tests" -Filter "test_*.py"

foreach ($file in $testFiles) {
    Write-Host "`n>> Running $($file.Name)..." -ForegroundColor Cyan
    & .\venv\Scripts\python.exe $file.FullName
    if ($LASTEXITCODE -eq 0) {
        Write-Host "PASS" -ForegroundColor Green
    } else {
        Write-Host "FAIL (Exit Code: $LASTEXITCODE)" -ForegroundColor Red
    }
}

Write-Host "`n--- Done ---" -ForegroundColor Magenta
