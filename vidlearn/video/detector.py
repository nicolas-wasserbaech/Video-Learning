"""Open-Vocabulary-Objekterkennung per Text-Prompt (YOLOE-26 über Ultralytics).

Beispiel:
    det = OpenVocabDetector()            # yoloe-26s-seg.pt, GPU falls vorhanden
    det.set_prompts(["cube"])            # englische Begriffe (CLIP-Textencoder)
    dets = det.detect(rgb)               # Liste von Detection (Box, Score, Maskenschwerpunkt, Maskenfläche)

Hinweise:
- Ultralytics steht unter AGPL-3.0 (private Forschung unproblematisch, bei Weitergabe beachten).
- Gewichte und der beim ersten set_prompts benötigte Textencoder werden automatisch nach
  third_party/models/ geladen.
"""

from __future__ import annotations

import re

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vidlearn.paths import MODEL_DIR

# Getestet (29.11.): yoloe-26l erkennt schwierige Objekte deutlich besser (Messer 0,10 → 0,63, schwarzer Controller
# 0,20 → 0,44) und ist nur ≈ 27 % langsamer, aber die ganze Kette wird schlechter (Trainingsclips Simulation 75 → 62 %,
# Schrittanzahl 19 → 14/22; T1–T23 14 → 13/23; nur Set B 4 → 6/16) – die Objektverfolgung ist auf 26s abgestimmt.
# Daher Standard 26s; 26l per --detector-model wählbar.
DEFAULT_MODEL = "yoloe-26s-seg.pt"
# Mehrere Umschreibungen erhöhen die Trefferquote deutlich: "cube" allein erkennt einen bunten Würfel von oben
# kaum (Score < 0,1), "toy cube" ist in der Schrägansicht stark, "rubik's cube" in der Draufsicht.
DEFAULT_PROMPT = "toy cube,rubik's cube,puzzle cube,cube"


def prompt_groups(prompt: str) -> list[list[str]]:
    """Objektgruppen aus einem Prompt: Objekte mit "/" getrennt, Umschreibungen eines Objekts mit ",".
    "toy cube,rubik's cube / cylinder" → [["toy cube", "rubik's cube"], ["cylinder"]]."""
    groups = [[t.strip() for t in g.split(",") if t.strip()] for g in str(prompt).split("/")]
    return [g for g in groups if g]


_SPELLING = [(re.compile(r"\brubi[ck]'?s?\b", re.I), "rubik's")]  # rubics, rubiks, rubik, rubik's


def normalize_prompt(prompt: str | None) -> str:
    """Prompt aufbereiten (für manuelle Läufe und die Auswertung gleich; mehrfach anwendbar): Leerzeichen und
    Schreibweisen vereinheitlichen ("rubics" → "rubik's"); das erste Würfel-Objekt nutzt den bewährten Würfel-Prompt
    mit mehreren Umschreibungen (ein einzelner Begriff wie "rubics cube" wird deutlich schlechter erkannt), weitere
    Würfel behalten ihre eigene Beschreibung (z. B. "blue rubik's cube") – unterschieden werden die Objekte über ihr
    Farbprofil. Leer → DEFAULT_PROMPT."""
    groups, have_cube = [], False
    for part in str(prompt or "").split("/"):
        terms = []
        for t in part.split(","):
            t = " ".join(t.split())
            for pat, rep in _SPELLING:
                t = pat.sub(rep, t)
            if t and t not in terms:
                terms.append(t)
        if not terms:
            continue
        if any("cube" in t.lower() for t in terms):
            terms = DEFAULT_PROMPT.split(",") if not have_cube else terms
            have_cube = True
        groups.append(",".join(terms))
    return " / ".join(groups) if groups else DEFAULT_PROMPT


def flat_terms(groups: list[list[str]]) -> list[str]:
    """Alle Begriffe der Gruppen ohne Wiederholung (= Klassen des Detektors)."""
    out: list[str] = []
    for g in groups:
        out += [t for t in g if t not in out]
    return out


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x, y, w, h [px]
    score: float
    label: str
    mask_center: tuple[float, float] | None = None  # Schwerpunkt der Segmentierungsmaske [px]
    mask_area: float | None = None  # [px²]
    polygon: np.ndarray | None = None  # Umriss der Maske (K, 2) [px], für das Farbprofil

    @property
    def center(self) -> np.ndarray:
        if self.mask_center is not None:
            return np.asarray(self.mask_center, float)
        x, y, w, h = self.box
        return np.array([x + w / 2, y + h / 2])

    @property
    def size(self) -> float:
        return float(np.sqrt(self.box[2] * self.box[3]))


def detector_available() -> bool:
    try:
        import ultralytics  # noqa: F401

        return True
    except ImportError:
        return False


@contextlib.contextmanager
def _in_dir(path: Path):
    """Ultralytics lädt Hilfsdateien (z. B. den Textencoder) ins aktuelle Verzeichnis – dorthin umleiten."""
    old = os.getcwd()
    path.mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class OpenVocabDetector:
    def __init__(self, model: str = DEFAULT_MODEL, device: str = "auto", imgsz: int = 960, conf: float = 0.05):
        if not detector_available():
            raise ImportError(
                "Ultralytics fehlt. Installation:  powershell -ExecutionPolicy Bypass -File setup.ps1  "
                "(oder: pip install -e \".[detect]\")"
            )
        import torch
        from ultralytics import YOLOE

        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.imgsz = imgsz
        self.conf = conf
        self.model_name = model
        path = Path(model)
        if not path.is_absolute() and path.parent == Path("."):
            path = MODEL_DIR / model
        with _in_dir(MODEL_DIR):
            self.model = YOLOE(str(path))
        self.prompts: list[str] = []
        self.groups: list[list[str]] = []  # Objektgruppen (prompt_groups); leer = jeder Begriff ein Objekt

    def set_prompts(self, prompts: list[str]) -> None:
        prompts = [p.strip() for p in prompts if p.strip()]
        if not prompts:
            raise ValueError("Mindestens ein Prompt nötig, z. B. 'cube'.")
        with _in_dir(MODEL_DIR):
            self.model.set_classes(prompts, self.model.get_text_pe(prompts))
        self.prompts = prompts

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        """Objekte im RGB-Bild; Boxen in Pixeln des Eingabebilds, nach Score absteigend sortiert."""
        if not self.prompts:
            raise RuntimeError("Zuerst set_prompts([...]) aufrufen.")
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        res = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        out: list[Detection] = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy().astype(int)
        polys = res.masks.xy if res.masks is not None else [None] * len(xyxy)
        for (x0, y0, x1, y1), s, c, poly in zip(xyxy, scores, classes, polys):
            center, area = None, None
            if poly is not None and len(poly) >= 3:
                import cv2

                m = cv2.moments(np.asarray(poly, np.float32))
                if m["m00"] > 1e-6:
                    center, area = (m["m10"] / m["m00"], m["m01"] / m["m00"]), float(m["m00"])
            label = self.prompts[c] if 0 <= c < len(self.prompts) else str(c)
            out.append(
                Detection(
                    (float(x0), float(y0), float(x1 - x0), float(y1 - y0)), float(s), label, center, area,
                    np.asarray(poly, np.float32) if poly is not None and len(poly) >= 3 else None,
                )  # fmt: skip
            )
        return sorted(out, key=lambda d: -d.score)
