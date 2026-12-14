# Richtet die Python-Umgebung für Video_Learning ein (mehrfach ausführbar).
#   Aufruf:  powershell -ExecutionPolicy Bypass -File setup.ps1
#   Optional: -Locked     installiert exakt die getesteten Versionen aus requirements-lock.txt
#             -NoDetect   ohne Objekterkennung und Kamerageometrie (kein PyTorch/Ultralytics/MoGe, spart ~3,5 GB)
#             -Cpu        PyTorch ohne CUDA (Objekterkennung läuft dann deutlich langsamer)
param([switch]$Locked, [switch]$NoDetect, [switch]$Cpu)
$TorchIndex = if ($Cpu) { "https://download.pytorch.org/whl/cpu" } else { "https://download.pytorch.org/whl/cu128" }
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
if ($Locked) { & $py -m pip install -r requirements-lock.txt --extra-index-url $TorchIndex -q }
if ($NoDetect) {
    & $py -m pip install -e ".[dev]" -q
} else {
    # PyTorch zuerst aus dem passenden Index (RTX 50xx / Blackwell braucht CUDA 12.8), dann Ultralytics (YOLOE-26),
    # MoGe-2 (Kamerageometrie) und transformers (SAM 2.1 + DINOv2 für die greifzentrierte Objektverfolgung)
    & $py -m pip install torch torchvision --index-url $TorchIndex -q
    if ($LASTEXITCODE -ne 0) { throw "PyTorch-Installation fehlgeschlagen" }
    & $py -m pip install -e ".[dev,detect,geometry,segment]" -q
    # Ultralytics zieht opencv-python nach, MoGe opencv-python-headless – beide überschreiben die Contrib-Variante
    # (mit CSRT-Tracker, von MediaPipe genutzt); alle teilen sich das Modul cv2. Daher entfernen und Contrib reparieren.
    & $py -m pip uninstall -y opencv-python opencv-python-headless -q 2>$null
    $cv = (& $py -m pip show opencv-contrib-python | Select-String "^Version:").ToString().Split(" ")[-1]
    & $py -m pip install --force-reinstall --no-deps "opencv-contrib-python==$cv" -q
}
if ($LASTEXITCODE -ne 0) { throw "pip install fehlgeschlagen" }
if (-not $NoDetect) {
    & $py -c "import torch; ok = torch.cuda.is_available(); print('PyTorch', torch.__version__, '| CUDA', ok, '|', torch.cuda.get_device_name(0) if ok else 'nur CPU', '|', 'sm_120' in torch.cuda.get_arch_list() if ok else '')"
}

Write-Host "== Modelle laden (Roboter, Handerkennung, Objekterkennung)"
& $py scripts\setup_assets.py
if ($LASTEXITCODE -ne 0) { throw "Asset-Download fehlgeschlagen (git installiert?)" }

Write-Host "== Tests"
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Tests fehlgeschlagen" }

Write-Host ""
Write-Host "Fertig. Start z. B. mit:  .venv\Scripts\python scripts\view_scene.py"
