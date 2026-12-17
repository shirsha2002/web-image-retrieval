$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
  $interpreter = if (Test-Path '.venv/Scripts/python.exe') {'.venv/Scripts/python.exe'} else {'python'}
  foreach ($step in 'download','extract','evaluate','verify','diagnostics','figures','demo') {
    Write-Output "Running $step"
    & $interpreter "source/$step.py"
    if ($LASTEXITCODE -ne 0) {throw "Failed at $step"}
  }
} finally { Pop-Location }

