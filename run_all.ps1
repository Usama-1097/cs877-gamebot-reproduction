# Runs every experiment behind the Deliverable 2 slides and the Deliverable 3 report (about 1.5 h on an RTX 3050). Logs go to logs\.
# Run with:  powershell -ExecutionPolicy Bypass -File .\run_all.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
# Python: $env:CS877_PYTHON if set, else a .venv in this folder, else the environment kept outside OneDrive.
$py = $env:CS877_PYTHON
if (-not $py) {
    $py = @(".\.venv\Scripts\python.exe", "$env:USERPROFILE\.venvs\cs877-gamebot\Scripts\python.exe") |
          Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $py) { throw "No Python environment found; see Setup in README.md" }
Write-Host "Python: $py"
Write-Host "run_all.ps1 started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

& $py reproduce.py --configs "full,stack_only" --splits "random,grouped" --seeds "0,1,2,3,4" --tag headline
if ($LASTEXITCODE -ne 0) { throw "headline run failed" }

& $py reproduce.py --configs "no_ctgan,no_egbad,leak_before_split" --splits random --seeds "0,1,2" --tag ablation
if ($LASTEXITCODE -ne 0) { throw "ablation run failed" }

& $py conformal_triage.py --config full --splits "random,grouped" --seeds "0,1,2,3,4" --tag conformal
if ($LASTEXITCODE -ne 0) { throw "conformal run failed" }

foreach ($r in "0.25", "0.5") {
    & $py reproduce.py --configs full --splits random --seeds "0,1,2" --aug-ratio $r --tag sensitivity
    if ($LASTEXITCODE -ne 0) { throw "sensitivity run failed" }
}

# Deliverable 3
& $py triage_study.py --config full --splits "random,grouped" --seeds "0,1,2,3,4"
if ($LASTEXITCODE -ne 0) { throw "triage study failed" }
& $py cost_benchmark.py
if ($LASTEXITCODE -ne 0) { throw "cost benchmark failed" }
& $py make_report_assets.py
if ($LASTEXITCODE -ne 0) { throw "report assets failed" }

& $py make_figures.py
Write-Host "run_all.ps1 finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
