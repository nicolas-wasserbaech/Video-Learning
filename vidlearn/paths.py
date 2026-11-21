"""Zentrale Pfade (funktionieren auch mit Leerzeichen im Projektpfad)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MENAGERIE_DIR = Path(os.environ.get("VIDLEARN_MENAGERIE", ROOT / "third_party" / "mujoco_menagerie"))
PANDA_XML = MENAGERIE_DIR / "franka_emika_panda" / "panda.xml"
MODEL_DIR = ROOT / "third_party" / "models"
HAND_MODEL = MODEL_DIR / "hand_landmarker.task"
DATA_DIR = ROOT / "data"
DEMO_DIR = DATA_DIR / "demos"
VIDEO_OUT_DIR = DATA_DIR / "from_video"


def require_panda() -> Path:
    if not PANDA_XML.exists():
        raise FileNotFoundError(
            f"Panda-Modell nicht gefunden: {PANDA_XML}\n"
            "Bitte zuerst ausführen:  python scripts/setup_assets.py"
        )
    return PANDA_XML
