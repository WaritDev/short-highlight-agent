# Install Hermes Agent SKILL.md and modular sub-agent definitions on Windows.
param(
    [string]$TargetDir = ""
)

$ErrorActionPreference = "Stop"
$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if ([string]::IsNullOrWhiteSpace($TargetDir)) {
    $HomeDir = if ($env:USERPROFILE) { $env:USERPROFILE } else { $HOME }
    $TargetDir = Join-Path $HomeDir "hermes-agents\agent-video-editor"
}

$AgentsTargetDir = Join-Path $TargetDir "agents"
New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
New-Item -ItemType Directory -Path $AgentsTargetDir -Force | Out-Null

$SkillSrc = Join-Path $ProjectDir "hermes\SKILL.md"
$AgentsSrcDir = Join-Path $ProjectDir "hermes\agents"

Copy-Item -Path $SkillSrc -Destination (Join-Path $TargetDir "SKILL.md") -Force
Get-ChildItem -Path $AgentsSrcDir -Filter "*.md" | ForEach-Object {
    Copy-Item -Path $_.FullName -Destination (Join-Path $AgentsTargetDir $_.Name) -Force
}

Write-Host "Installed Hermes SKILL.md and sub-agents -> $TargetDir"
