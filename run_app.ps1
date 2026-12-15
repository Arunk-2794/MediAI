# Run this script in PowerShell to setup and launch MediAI

Write-Host "Starting MediAI Setup..." -ForegroundColor Green

# Ensure we are in the project directory
Set-Location -Path $PSScriptRoot

$PythonExe = if (Test-Path "..\.venv\Scripts\python.exe") { "..\.venv\Scripts\python.exe" } elseif (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

# 1. Install Dependencies
Write-Host "Installing Requirements..." -ForegroundColor Cyan
& $PythonExe -m pip install -r requirements.txt

# 2. Generate Comprehensive Clinical Dataset (if not exists)
if (-not (Test-Path "datasets\disease_dataset.csv")) {
    Write-Host "Generating Comprehensive Clinical Dataset..." -ForegroundColor Cyan
    & $PythonExe generate_comprehensive_data.py
}
else {
    Write-Host "Clinical dataset already exists. Skipping generation." -ForegroundColor Yellow
}

# 3. Train Unified ML Model (if not exists)
if (-not (Test-Path "models\unified_model.pkl")) {
    Write-Host "Training Unified ML Model..." -ForegroundColor Cyan
    & $PythonExe train_models.py
}
else {
    Write-Host "Unified ML model already trained. Skipping training." -ForegroundColor Yellow
}

# 4. Launch Flask App
Write-Host "Launching MediAI Flask App on http://127.0.0.1:5000 ..." -ForegroundColor Green
& $PythonExe app.py
