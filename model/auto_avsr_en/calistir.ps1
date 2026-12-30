[CmdletBinding()]
param(
    [Parameter(Mandatory, Position = 0)]
    [string]$Video,

    [ValidateSet('asr', 'vsr', 'avsr', 'all')]
    [string]$Mode = 'avsr',

    [switch]$Cpu,

    [string]$Python
)

$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $relativePythonPath = 'AutoAVSR\venv\Scripts\python.exe'
    $candidates = @(
        (Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) $relativePythonPath),
        (Join-Path $env:USERPROFILE "AppData\Local\$relativePythonPath")
    )
    $Python = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}
if (-not $Python -or -not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Auto-AVSR Python ortami bulunamadi. -Python ile python.exe yolunu belirtin.'
}

$videoPath = (Resolve-Path -LiteralPath $Video -ErrorAction Stop).ProviderPath
$runner = Join-Path $PSScriptRoot 'run_local.py'
$runArgs = @('-B', '-X', 'utf8', $runner, $videoPath, '--mode', $Mode)
if ($Cpu) {
    $runArgs += '--cpu'
}
& $Python @runArgs
exit $LASTEXITCODE
