param(
    [ValidateSet('Prepare', 'Smoke', 'All', 'Main', 'Encoding', 'Depth', 'Excitation', 'Parameters', 'Collect')]
    [string]$Mode = 'All',
    [string]$PythonExe = '',
    [ValidateSet('auto', 'cpu', 'cuda')]
    [string]$Device = 'auto',
    [switch]$Execute,
    [switch]$NoTune
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $PythonExe) {
    $localPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $localPython) {
        $PythonExe = $localPython
    } else {
        $PythonExe = (Get-Command python -ErrorAction Stop).Source
    }
}
$entry = Join-Path $projectRoot 'gqce\ppb_experiments.py'
$manifest = Join-Path $projectRoot 'data\ppb_experiments.json'

function Invoke-ComparisonPython([string[]]$Arguments) {
    & $PythonExe $entry @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Comparison command failed with exit code $LASTEXITCODE" }
}

Push-Location -LiteralPath $projectRoot
try {
    if ($Mode -eq 'Prepare') {
        Invoke-ComparisonPython @('prepare')
    } elseif ($Mode -eq 'Collect') {
        Invoke-ComparisonPython @('collect')
    } else {
        $suite = $Mode.ToLowerInvariant()
        if ($Mode -eq 'Smoke') {
            $manifest = Join-Path $projectRoot 'data\ppb_experiments_smoke.json'
            Invoke-ComparisonPython @('prepare', '--smoke', '--seeds', '2022')
            $suite = 'all'
        } elseif (-not (Test-Path -LiteralPath $manifest)) {
            Invoke-ComparisonPython @('prepare')
        }
        $comparisonArguments = @('run', '--manifest', $manifest, '--suite', $suite,
                                  '--device', $Device, '--resume')
        if ($Execute) { $comparisonArguments += '--execute' }
        if ($NoTune) { $comparisonArguments += '--no-tune' }
        Invoke-ComparisonPython $comparisonArguments
    }
} finally {
    Pop-Location
}
