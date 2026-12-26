# Register a Windows Task Scheduler job to poll Telegram for HITL subtitle replies every N minutes.
# Runs silently via pythonw.exe (no flashing console window) with MultipleInstances=IgnoreNew.
param(
    [string]$TaskName = "ViralStreamHighlightEditor_SubReplies",
    [int]$IntervalMinutes = 1,
    [string]$PythonExe = "",
    [switch]$StartNow
)

$ErrorActionPreference = "Stop"
if ($IntervalMinutes -lt 1) {
    $IntervalMinutes = 1
}

$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $Candidates = @(
        (Join-Path $ProjectDir ".venv\Scripts\pythonw.exe"),
        (Join-Path $ProjectDir ".venv\Scripts\python.exe"),
        (Join-Path $ProjectDir "venv\Scripts\pythonw.exe"),
        (Join-Path $ProjectDir "venv\Scripts\python.exe")
    )
    $PythonExe = ($Candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1)
    if ([string]::IsNullOrWhiteSpace($PythonExe)) {
        $PythonExe = "python"
    }
}

$ScriptPath = Join-Path $ProjectDir "main_pipeline.py"
$ConfigPath = Join-Path $ProjectDir "config.yaml"
$Arguments = "`"$ScriptPath`" --config `"$ConfigPath`" --process-subtitle-replies"

$Action = New-ScheduledTaskAction -Execute $PythonExe -Argument $Arguments -WorkingDirectory $ProjectDir
$StartAt = (Get-Date).AddMinutes(1)
$Trigger = New-ScheduledTaskTrigger -Once -At $StartAt -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes)
$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 15)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Poll Telegram for HITL subtitle replies, align with stable-ts, burn subtitles, and reply with final MP4" `
    -Force | Out-Null

Write-Host "Registered Windows Scheduled Task '$TaskName' (every ${IntervalMinutes}m, python=$PythonExe)."

if ($StartNow) {
    Start-ScheduledTask -TaskName $TaskName
    Write-Host "Started task '$TaskName' immediately."
}
