[CmdletBinding()]
param(
    [string]$PythonExe = '',
    [ValidateSet('quantum', 'dephased', 'identity', 'classical')]
    [string]$Variant = 'quantum',
    [ValidateSet('softmax', 'ordinal', 'regression_bins')]
    [string]$HeadType = 'softmax',
    [ValidateRange(1, 1000)]
    [int]$Runs = 1,
    [ValidateRange(1, 1000000)]
    [int]$NumEpochs = 400,
    [ValidateRange(1, 1000000)]
    [int]$BatchSize = 16,
    [ValidateRange(1, 4)]
    [int]$Excitations = 3,
    [ValidateRange(1, 1000)]
    [int]$Layers = 2,
    [ValidateRange(1, 1000)]
    [int]$MessagePassingRounds = 2,
    [ValidateRange(0, 1000000)]
    [int]$MinTrainEpochs = 0,
    [ValidateSet('auto', 'cpu', 'cuda')]
    [string]$Device = 'auto',
    [switch]$Resume,
    [switch]$ValidationOnly,
    [switch]$Help
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$trainingEntry = Join-Path $projectRoot 'gqce\train_ppb.py'
if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $projectPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
    $PythonExe = if (Test-Path -LiteralPath $projectPython) { $projectPython } else { 'python' }
}

if ($Help) {
    & $PythonExe $trainingEntry --help
} else {
    $trainingArguments = @(
        $trainingEntry,
        '--task_name', 'PPB_combined_cleaned',
        '--head_type', $HeadType,
        '--variant', $Variant,
        '--times', $Runs.ToString(),
        '--num_epochs', $NumEpochs.ToString(),
        '--batch_size', $BatchSize.ToString(),
        '--excitations', $Excitations.ToString(),
        '--qmp_layers', $Layers.ToString(),
        '--message_passing_rounds', $MessagePassingRounds.ToString(),
        '--min_train_epochs', $MinTrainEpochs.ToString(),
        '--device', $Device
    )
    if ($Resume) { $trainingArguments += '--resume' }
    if ($ValidationOnly) { $trainingArguments += '--validation_only' }
    & $PythonExe @trainingArguments
}

if ($LASTEXITCODE -ne 0) {
    throw "Python exited with code $LASTEXITCODE. Environment setup and commands are in README.md."
}
