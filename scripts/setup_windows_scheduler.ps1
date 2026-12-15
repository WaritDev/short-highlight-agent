# Register a Windows Task Scheduler job to run main_pipeline.py daily at 02:30 AM.
param(
    [string]$TaskName = "ViralStreamHighlightEditor_0230",
    [string]$TriggerTime = "02:30",
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"
$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ScriptPath = Join-Path $ProjectDir "main_pipeline.py"
$ConfigPath = Join-Path $ProjectDir "config.yaml"

$Arguments = "`"$ScriptPath`" --config `"$ConfigPath`""
$Action = New-ScheduledTaskAction -Execute $PythonExe -Argument $Arguments -WorkingDirectory $ProjectDir
$Trigger = New-ScheduledTaskTrigger -Daily -At $TriggerTime
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -WakeToRun -StartWhenAvailable

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Description "Daily 02:30 AM AI Viral Stream Highlight Pipeline" -Force
Write-Host "Registered Windows Scheduled Task '$TaskName' for daily execution at $TriggerTime."
