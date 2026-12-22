# Windows wrapper for the Makefile targets (no make needed):  .\make.ps1 train-audio   or   .\make.ps1 run -Profile local
param([Parameter(Position = 0)][string]$Target = "help", [Alias("Profile")][string]$RunProfile = "hackathon", [string]$Python = "")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not $Python) {
    $venv = Join-Path $env:USERPROFILE ".venvs\echoes-platform\Scripts\python.exe"
    $Python = if (Test-Path $venv) { $venv } else { "python" }
}
$cli = @("data-discover", "data-download", "data-validate", "preprocess", "create-splits", "embed", "train-audio", "train-vision",
    "train-vision-activity", "train-ecology", "train-self-supervised", "train-fusion", "fit-open-set", "calibrate", "evaluate",
    "benchmark", "discover-patterns", "registry-docs", "test", "run", "stop",
    "extend-data", "extend-splits", "extend-vision", "extend-ecology", "compare-vision", "eval-scenes", "refresh-demo", "build-trends", "dataset-report")
$groups = @{
    "train" = @("train-audio", "train-vision", "train-vision-activity", "train-ecology", "fit-open-set", "calibrate", "train-self-supervised", "train-fusion")
    "all"   = @("data-download", "data-validate", "preprocess", "create-splits", "embed", "train", "discover-patterns", "evaluate", "benchmark", "seed", "registry-docs")
}
function Invoke-Target([string]$t) {
    if ($t -eq "setup") { & $Python scripts/setup.py --dev; if ($LASTEXITCODE) { exit $LASTEXITCODE }; return }
    if ($t -eq "ghost") { & $Python -m echoes.ghost.run; if ($LASTEXITCODE) { exit $LASTEXITCODE }; & $Python -m echoes.ghost.docs; if ($LASTEXITCODE) { exit $LASTEXITCODE }; return }
    if ($t -eq "ghost-check") { & $Python -m echoes.ghost.run --check; if ($LASTEXITCODE) { exit $LASTEXITCODE }; return }
    if ($t -eq "seed") { $t = "seed-demo" }
    if ($groups.ContainsKey($t)) { foreach ($s in $groups[$t]) { Invoke-Target $s }; return }
    if ($cli -contains $t -or $t -eq "seed-demo") {
        Write-Host "== $t ($RunProfile)"
        & $Python -m echoes $t --profile $RunProfile
        if ($LASTEXITCODE) { Write-Host "$t failed (exit $LASTEXITCODE)"; exit $LASTEXITCODE }
        return
    }
    Write-Host "targets: setup $($cli -join ' ') seed train all ghost ghost-check"
}
Invoke-Target $Target
