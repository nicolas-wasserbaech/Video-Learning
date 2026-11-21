# Richtet die Python-Umgebung für Video_Learning ein (mehrfach ausführbar).
#   Aufruf:  powershell -ExecutionPolicy Bypass -File setup.ps1
#   Optional: -Locked   installiert exakt die getesteten Versionen aus requirements-lock.txt
param([switch]$Locked)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "== Python 3.13 suchen"
py -3.13 --version
if (-not $?) { throw "Python 3.13 nicht gefunden (py-Launcher). Bitte von python.org installieren." }

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "== Virtuelle Umgebung .venv anlegen"
    py -3.13 -m venv .venv
}
$py = ".venv\Scripts\python.exe"

Write-Host "== Pakete installieren"
& $py -m pip install --upgrade pip -q
if ($Locked) { & $py -m pip install -r requirements-lock.txt -q }
& $py -m pip install -e ".[dev]" -q
if ($LASTEXITCODE -ne 0) { throw "pip install fehlgeschlagen" }

Write-Host "== Robotermodell (MuJoCo Menagerie) laden"
& $py scripts\setup_assets.py
if ($LASTEXITCODE -ne 0) { throw "Asset-Download fehlgeschlagen (git installiert?)" }

Write-Host "== Tests"
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Tests fehlgeschlagen" }

Write-Host ""
Write-Host "Fertig. Start z. B. mit:  .venv\Scripts\python scripts\view_scene.py"
