$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$required = @("PROMPT.md", "PLAN.md", "IMPLEMENT.md", "LOG.md", "AGENTS.md")
$expectedPromptHash = "C95F9EA6437D7BA3A899D0DDA4C608AF75D371131F9BF5307CB73D5AB0C641C9"

foreach ($name in $required) {
    $path = Join-Path $root $name
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Missing required file: $name"
    }
}

$promptPath = Join-Path $root "PROMPT.md"
$promptHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $promptPath).Hash
if ($promptHash -ne $expectedPromptHash) {
    throw "PROMPT.md hash mismatch: expected $expectedPromptHash, got $promptHash"
}

$agentsPath = Join-Path $root "AGENTS.md"
$agentsBytes = (Get-Item -LiteralPath $agentsPath).Length
if ($agentsBytes -ge 32768) {
    throw "AGENTS.md is $agentsBytes bytes; it must remain under 32768 bytes"
}

$agentsText = Get-Content -Raw -LiteralPath $agentsPath
foreach ($needle in @("Source of truth", "Mission and hard gates", "Research and evidence", "Implementation constraints")) {
    if (-not $agentsText.Contains($needle)) {
        throw "AGENTS.md is missing required section: $needle"
    }
}

$gitRoot = (git -C $root rev-parse --show-toplevel 2>$null).Trim()
if (-not $gitRoot) {
    throw "Repository is not initialized"
}

Write-Output "PROMPT.md SHA256: $promptHash"
Write-Output "Required files: $($required.Count)"
Write-Output "AGENTS.md bytes: $agentsBytes"
Write-Output "Git root: $gitRoot"
Write-Output "Phase 0 validation passed."
