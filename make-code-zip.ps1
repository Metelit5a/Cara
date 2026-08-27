$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
$zipName = "cara-clean-code.zip"
$staging = Join-Path $env:TEMP ("cara-code-" + [guid]::NewGuid().ToString("N"))

$include = @(
    "backend",
    "model_service/inference",
    "model_service/preprocessing",
    "model_service/training",
    "model_service/__init__.py",
    "shared",
    "tests",
    "frontend/src",
    "frontend/public",
    "frontend/package.json",
    "frontend/.env.example",
    "docker-compose.yml",
    "Dockerfile.backend",
    "Dockerfile.frontend",
    "nginx.conf",
    "pyproject.toml",
    "requirements.txt"
)

$pruneDirs = @("__pycache__", "node_modules", ".pytest_cache")
$pruneFiles = @("*.pyc", "*.md")

New-Item -ItemType Directory -Path $staging -Force | Out-Null

foreach ($item in $include) {
    $src = Join-Path $root $item
    if (-not (Test-Path $src)) {
        Write-Warning "Skipping missing path: $item"
        continue
    }
    $dest = Join-Path $staging $item
    $destParent = Split-Path $dest -Parent
    if (-not (Test-Path $destParent)) {
        New-Item -ItemType Directory -Path $destParent -Force | Out-Null
    }
    Copy-Item -Path $src -Destination $dest -Recurse -Force
}

foreach ($dir in $pruneDirs) {
    Get-ChildItem -Path $staging -Recurse -Directory -Filter $dir -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}
foreach ($pattern in $pruneFiles) {
    Get-ChildItem -Path $staging -Recurse -File -Filter $pattern -ErrorAction SilentlyContinue |
        Remove-Item -Force -ErrorAction SilentlyContinue
}

$zipPath = Join-Path $root $zipName
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
Compress-Archive -Path (Join-Path $staging "*") -DestinationPath $zipPath

Remove-Item -Path $staging -Recurse -Force

Write-Host "Created $zipPath"
