[CmdletBinding()]
param(
    [string]$PythonExe = '',
    [ValidateSet('auto', 'cpu', 'cuda')][string]$Device = 'auto',
    [ValidateSet('quantum', 'identity')][string]$Variant = 'quantum',
    [int[]]$Seeds = @(2022, 2032, 2042),
    [int]$SplitSeed = 2022,
    [string]$Csv = '',
    [ValidateSet('published', 'deduplicated')][string]$Cleaning = 'published',
    [ValidateRange(1, 1000000)][int]$Epochs = 400,
    [ValidateRange(1, 1000000)][int]$BatchSize = 16,
    [switch]$PrepareOnly,
    [switch]$Plan,
    [switch]$Smoke,
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$entryPoint = Join-Path $projectRoot 'gqce\bbbp_experiments.py'
$manifest = Join-Path $projectRoot 'data\bbbp\manifest.json'
if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $localPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
    $PythonExe = if (Test-Path -LiteralPath $localPython) { $localPython } else { 'python' }
}

if ($PrepareOnly -or -not (Test-Path -LiteralPath $manifest) -or
    $PSBoundParameters.ContainsKey('Csv') -or $PSBoundParameters.ContainsKey('SplitSeed') -or
    $PSBoundParameters.ContainsKey('Cleaning')) {
    $prepareArgs = @($entryPoint, 'prepare', '--split-seed', $SplitSeed.ToString(), '--cleaning', $Cleaning)
    if (-not [string]::IsNullOrWhiteSpace($Csv)) { $prepareArgs += @('--csv', $Csv) }
    & $PythonExe @prepareArgs
    if ($LASTEXITCODE -ne 0) { throw "BBBP preparation failed ($LASTEXITCODE)." }
}
if ($PrepareOnly) { return }

$mode = if ($Plan) { 'plan' } else { 'train' }
$runArgs = @($entryPoint, $mode, '--manifest', $manifest, '--device', $Device,
             '--variant', $Variant, '--epochs', $Epochs.ToString(), '--batch-size', $BatchSize.ToString(),
             '--seeds')
$runArgs += @($Seeds | ForEach-Object { $_.ToString() })
if ($Smoke) { $runArgs += '--smoke' }
if ($Resume) { $runArgs += '--resume' }
& $PythonExe @runArgs
if ($LASTEXITCODE -ne 0) { throw "BBBP $mode failed ($LASTEXITCODE)." }
