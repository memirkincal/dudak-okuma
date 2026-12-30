
[CmdletBinding()]
param(
    [ValidateRange(1024,65535)][int]$Port=8765,
    [string]$Python,
    [string]$WhisperRoot=(Join-Path $PSScriptRoot '..\araclar\whisper')
)
$ErrorActionPreference='Stop'
if (-not $Python) {
    $relative='AutoAVSR\venv\Scripts\python.exe'
    $Python=@(
        (Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) $relative),
        (Join-Path $env:USERPROFILE "AppData\Local\$relative")
    ) | Where-Object {Test-Path -LiteralPath $_ -PathType Leaf} | Select-Object -First 1
}
if (-not $Python -or -not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Auto-AVSR Python ortami bulunamadi. -Python ile python.exe yolunu belirtin.'
}
& $Python -B -X utf8 (Join-Path $PSScriptRoot 'demo.py') --port $Port --whisper-root $WhisperRoot
exit $LASTEXITCODE
