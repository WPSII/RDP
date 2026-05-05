$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPath = Join-Path $ProjectRoot ".venv"
$PythonPath = Join-Path $VenvPath "Scripts\python.exe"
$RequirementsPath = Join-Path $ProjectRoot "requirements.txt"

function Test-ModelDependencies {
    param([string]$PythonExecutable)

    & $PythonExecutable -c "import matplotlib, numpy, scipy"
}

Set-Location $ProjectRoot

if (-not (Test-Path $VenvPath)) {
    Write-Host "No .venv directory found. Creating project virtual environment..."
    python -m venv $VenvPath
}
else {
    Write-Host "Found existing .venv directory."
}

if (-not (Test-Path $PythonPath)) {
    throw "The .venv directory exists, but Scripts\python.exe was not found. Recreate the virtual environment."
}

Write-Host "Checking Python dependencies..."
$dependenciesReady = $true
try {
    Test-ModelDependencies -PythonExecutable $PythonPath
}
catch {
    $dependenciesReady = $false
}

if (-not $dependenciesReady) {
    Write-Host "Missing one or more dependencies. Installing from requirements.txt..."
    if (-not (Test-Path $RequirementsPath)) {
        throw "requirements.txt was not found."
    }
    & $PythonPath -m pip install -r $RequirementsPath
    Test-ModelDependencies -PythonExecutable $PythonPath
}

# Activate the virtual environment in the current session
$ActivateScript = Join-Path $VenvPath "Scripts\Activate.ps1"
if (Test-Path $ActivateScript) {
    Write-Host "Activating virtual environment..."
    . $ActivateScript
}
else {
    Write-Warning "Activation script not found at $ActivateScript."
}

Write-Host ""
Write-Host "Build check complete. Virtual environment is active."
Write-Host "You can now run the model by typing:"
Write-Host "python .\rdp_530MWth_model.py"
