"""Lädt externe Assets:
- Franka-Panda-Modell aus MuJoCo Menagerie (Sparse-Checkout, nur benötigter Ordner)
- MediaPipe-Handmodell (hand_landmarker.task) für die Video-Pipeline
- optional: YOLOE-26 (Objekterkennung), MoGe-2 (Kamerageometrie) und Qwen3.5 (Bild-Sprach-Modell), falls installiert

Aufruf:  python scripts/setup_assets.py
         python scripts/setup_assets.py --gremium    # zusätzlich die Zuschauer InternVL3.5, V-JEPA 2 und InternVideo2 (6,6 GB, vidlearn/understand/agents.py)
"""

from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "third_party" / "mujoco_menagerie"
REPO = "https://github.com/google-deepmind/mujoco_menagerie.git"
FOLDERS = ["franka_emika_panda"]
HAND_MODEL = ROOT / "third_party" / "models" / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def setup_menagerie() -> bool:
    if (TARGET / FOLDERS[0] / "panda.xml").exists():
        print(f"Robotermodell bereits vorhanden: {TARGET / FOLDERS[0]}")
        return True
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if not TARGET.exists():
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(TARGET)])
    run(["git", "sparse-checkout", "set", *FOLDERS], cwd=TARGET)
    ok = (TARGET / FOLDERS[0] / "panda.xml").exists()
    print("Robotermodell OK" if ok else "FEHLER: panda.xml nicht gefunden")
    return ok


def setup_hand_model() -> bool:
    if HAND_MODEL.exists() and HAND_MODEL.stat().st_size > 1_000_000:
        print(f"Handmodell bereits vorhanden: {HAND_MODEL}")
        return True
    HAND_MODEL.parent.mkdir(parents=True, exist_ok=True)
    print(f"Lade {HAND_MODEL_URL}")
    tmp = HAND_MODEL.with_suffix(".part")
    urllib.request.urlretrieve(HAND_MODEL_URL, tmp)
    tmp.replace(HAND_MODEL)
    print(f"Handmodell OK ({HAND_MODEL.stat().st_size / 1e6:.1f} MB)")
    return True


def setup_detector() -> bool:
    """YOLOE-26-Gewichte und Textencoder vorab laden (nur wenn Ultralytics installiert ist)."""
    sys.path.insert(0, str(ROOT))
    from vidlearn.video.detector import OpenVocabDetector, detector_available

    if not detector_available():
        print("Objekterkennung nicht installiert (optional) – übersprungen.")
        return True
    det = OpenVocabDetector()
    det.set_prompts(["cube"])
    print(f"Objekterkennung OK ({det.model_name} auf {det.device})")
    return True


def setup_geometry() -> bool:
    """MoGe-2-Gewichte (Kamerageometrie) vorab laden (nur wenn MoGe installiert ist)."""
    sys.path.insert(0, str(ROOT))
    from vidlearn.video.camera import GeometryEstimator, geometry_available

    if not geometry_available():
        print("Kamerageometrie (MoGe) nicht installiert (optional) – übersprungen.")
        return True
    GeometryEstimator()
    print("Kamerageometrie OK")
    return True


def setup_vlm() -> bool:
    """Gewichte des lokalen Bild-Sprach-Modells (Qwen3.5) einmalig laden – nur wenn transformers installiert ist.
    Danach arbeitet vidlearn.video.vlm vollständig offline."""
    sys.path.insert(0, str(ROOT))
    try:
        import transformers  # noqa: F401
    except ImportError:
        print("Bild-Sprach-Modell (transformers) nicht installiert (optional) – übersprungen.")
        return True
    from vidlearn.video.vlm import DEFAULT_VLM, download_model, vlm_available

    if not vlm_available():
        print(f"Lade {DEFAULT_VLM} (einmalig, nur Download) ...")
        download_model()
    print(f"Bild-Sprach-Modell OK ({DEFAULT_VLM}, lokal)")
    return True


def setup_segment() -> bool:
    """Gewichte für die greifzentrierte Objektverfolgung einmalig laden: SAM 2.1 (Segmentierung im Video) und
    DINOv2-small (Aussehen), beide Apache-2.0 – nur wenn transformers installiert ist. Danach offline."""
    sys.path.insert(0, str(ROOT))
    try:
        import transformers  # noqa: F401
    except ImportError:
        print("Segmentierung (transformers) nicht installiert (optional) – übersprungen.")
        return True
    from vidlearn.video.appearance import DEFAULT_ENCODER, download_encoder, encoder_available
    from vidlearn.video.segment import DEFAULT_SEGMENTER, download_segmenter, segmenter_available

    if not segmenter_available():
        print(f"Lade {DEFAULT_SEGMENTER} (einmalig, nur Download) ...")
        download_segmenter()
    if not encoder_available():
        print(f"Lade {DEFAULT_ENCODER} (einmalig, nur Download) ...")
        download_encoder()
    print(f"Segmentierung OK ({DEFAULT_SEGMENTER}, {DEFAULT_ENCODER}, lokal)")
    return True


def setup_committee() -> bool:
    """Weitere Zuschauer für das Gremium einmalig laden: InternVL3.5-2B (Apache-2.0), V-JEPA 2 (MIT) und InternVideo2 L/14 (für die
    Gewichte ist keine Lizenz angegeben, Code Apache-2.0). Danach offline."""
    sys.path.insert(0, str(ROOT))
    from vidlearn.understand import internvideo2
    from vidlearn.understand.action import ACTION_MODEL, action_available, download_action
    from vidlearn.video.vlm import SECOND_VLM, download_model, vlm_available

    if not vlm_available(SECOND_VLM):
        print(f"Lade {SECOND_VLM} (einmalig, nur Download) ...")
        download_model(SECOND_VLM)
    if not action_available():
        print(f"Lade {ACTION_MODEL} (einmalig, nur Download) ...")
        download_action()
    if not internvideo2.available():
        print(f"Lade {internvideo2.REPO}, {internvideo2.FILE} (einmalig, nur Download) ...")
        internvideo2.download()
    print(f"Gremium OK ({SECOND_VLM}, {ACTION_MODEL}, InternVideo2 L/14, lokal)")
    return True


def main() -> int:
    ok = setup_menagerie()
    ok = setup_hand_model() and ok
    ok = setup_detector() and ok
    ok = setup_geometry() and ok
    ok = setup_vlm() and ok
    ok = setup_segment() and ok
    if "--gremium" in sys.argv[1:]:
        ok = setup_committee() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
