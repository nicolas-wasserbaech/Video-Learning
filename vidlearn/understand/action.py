"""Zuschauer "Handlung": ein Video-Modell, das Handlungen an der Bewegung erkennt (V-JEPA 2 ViT-L, MIT-Lizenz, lokal).

Das Modell hat auf rund 220 000 kurzen Videos (Something-Something v2) gelernt, was Menschen mit Gegenständen tun – aufheben,
hinstellen, stapeln, verschieben, nur berühren. Es kennt keine Sprache, keine Hand-Landmarks und keine Objektnamen und ist damit
unabhängig von allen anderen Beobachtern: anderes Vortraining, andere Bauart, Bewegung statt Einzelbild.

Je Zeitpunkt zwei Ausschnitte aus 16 Bildern:
  lang   ±1,25 s, größtes Quadrat um die Bewegung – die ganze Handlung
  kurz   ±0,5 s, vergrößerter Ausschnitt um die Bewegung – was genau jetzt geschieht
  fein   zurückgespult: ±0,25 s, vergrößert, dichter abgetastet
Ausgabe sind die 174 Handlungsklassen; `verb_features` fasst sie nach dem ersten Wort des Klassennamens zusammen (Picking, Putting,
Holding …) – eine feste, nicht abgestimmte Gruppierung. Was die Verben für "hält gerade etwas" bedeuten, lernt das Netz.

Gewichte einmalig über scripts/setup_assets.py; danach nur lokale Dateien, kein Netzzugriff, kein trust_remote_code."""
from __future__ import annotations

import pickle
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vidlearn.paths import MODEL_DIR

ACTION_MODEL = "facebook/vjepa2-vitl-fpc16-256-ssv2"
ACTION_DIR = Path("data/understand/handlung_blick")
MOTION_DIR = Path("data/understand/bewegung_blick")  # zweites Video-Modell (internvideo2.py), gleiche Blicke und Klassen
N_FRAMES = 16
SIDE = 256  # Eingabegröße des Modells
READ_SIDE = 960  # Bilder beim Lesen höchstens so groß
BATCH = 8
CROP_SHARE = 0.5  # Kantenlänge des vergrößerten Ausschnitts [längste Bildseite] (wie watch.CROP_HALF)
# Blick → (halbe Dauer [s], Raster [s], vergrößert?)
ACTION_LOOKS = {"lang": (1.25, 0.5, False), "kurz": (0.5, 0.25, True), "fein": (0.25, 0.2, True)}
FIRST, REWIND = ("lang", "kurz"), ("fein",)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def action_path(model: str = ACTION_MODEL) -> Path:
    return MODEL_DIR / "action" / model.replace("/", "--")


def action_available(model: str = ACTION_MODEL) -> bool:
    try:
        import transformers  # noqa: F401
    except ImportError:
        return False
    d = action_path(model)
    return (d / "config.json").exists() and any(d.glob("*.safetensors"))


def download_action(model: str = ACTION_MODEL) -> Path:
    """Gewichte einmalig herunterladen (nur von setup_assets.py aufgerufen)."""
    from huggingface_hub import snapshot_download

    snapshot_download(model, local_dir=str(action_path(model)), allow_patterns=["*.json", "*.safetensors"])
    return action_path(model)


def motion_center(grays: list[np.ndarray]) -> tuple[float, float] | None:
    """Mitte der stärksten Bewegung (Anteil der Bildhöhe, -breite) aus kleinen, geglätteten Graubildern; None ohne Bewegung."""
    d = sum(np.abs(a - b) for a, b in zip(grays, grays[1:]))
    m = (d >= np.percentile(d, 97)) & (d > 2.0 * (len(grays) - 1) ** 0.5)
    if m.sum() < 12:
        return None
    ys, xs = np.nonzero(m)
    return float(np.median(ys)) / d.shape[0], float(np.median(xs)) / d.shape[1]


def square(im: np.ndarray, center: tuple[float, float] | None, zoom: bool, side: int = SIDE) -> np.ndarray:
    """Quadratischer Ausschnitt um die Bewegung, auf side verkleinert: ganz (kürzere Bildseite) oder vergrößert."""
    import cv2

    H, W = im.shape[:2]
    s = min(H, W)
    if zoom and center is not None:
        s = min(s, int(CROP_SHARE * max(H, W)))
    cy, cx = center or (0.5, 0.5)
    y0 = int(np.clip(cy * H - s / 2, 0, H - s))
    x0 = int(np.clip(cx * W - s / 2, 0, W - s))
    return cv2.resize(im[y0 : y0 + s, x0 : x0 + s], (side, side), interpolation=cv2.INTER_AREA)


def windows(video: str | Path, times: np.ndarray, half: float) -> Iterator[tuple[list[np.ndarray], list[np.ndarray]]]:
    """Je Zeitpunkt N_FRAMES gleichmäßig verteilte Bilder in t ± half: (RGB-Bilder, kleine Graubilder). Liest das Video einmal
    der Reihe nach; vor dem Anfang bzw. nach dem Ende steht das erste bzw. letzte Bild."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    off = np.linspace(-half, half, N_FRAMES)
    want = [np.round(np.maximum(t + off, 0.0) * fps).astype(int) for t in times]
    need = set(np.concatenate(want).tolist()) if len(want) else set()
    buf: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    pos, last, end = 0, None, False
    for w in want:
        while not end and pos <= w[-1]:
            if not cap.grab():
                end = True
                break
            if pos in need or last is None:
                im = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
                s = min(1.0, READ_SIDE / max(im.shape[:2]))
                im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
                k = 160 / max(im.shape[:2])
                g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY), (0, 0), 1)
                last = buf[pos] = (im, g.astype(np.float32))
            pos += 1
        if last is None:
            raise ValueError(f"kein Bild lesbar: {video}")
        got = [buf.get(int(i), last) for i in w]
        yield [a for a, _ in got], [b for _, b in got]
        for i in [i for i in buf if i < w[0] - fps]:
            del buf[i]
    cap.release()


class ActionWatcher:
    """Klassen-Wahrscheinlichkeiten von V-JEPA 2 für gebündelte Bildfolgen (B, N_FRAMES, SIDE, SIDE, 3)."""

    def __init__(self, model: str = ACTION_MODEL):
        from vidlearn.video.vlm import _offline

        _offline()
        import torch
        from transformers import VJEPA2ForVideoClassification

        if not action_available(model):
            raise FileNotFoundError(f"Gewichte fehlen: {action_path(model)} – einmalig: python scripts/setup_assets.py")
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = VJEPA2ForVideoClassification.from_pretrained(
            action_path(model), local_files_only=True, dtype=torch.bfloat16 if self.dev == "cuda" else torch.float32).to(self.dev).eval()  # fmt: skip
        self.labels = [self.model.config.id2label[i] for i in range(len(self.model.config.id2label))]

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(batch).to(self.dev).permute(0, 1, 4, 2, 3).to(self.model.dtype) / 255
        mean, std = (torch.tensor(v, device=self.dev, dtype=x.dtype).view(1, 1, 3, 1, 1) for v in (MEAN, STD))
        with torch.no_grad():
            return torch.softmax(self.model(pixel_values_videos=(x - mean) / std).logits.float(), -1).cpu().numpy()

    def close(self) -> None:
        import torch

        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def look(video: str | Path, name: str, t0: float, t1: float, watcher, slow: float = 1.0) -> dict:
    """Ein Blick über [t0, t1): {"t", "p"} mit p (T, Klassen). slow = Zeitlupe: 2 zeigt das Video halb so schnell (Zeiten bleiben die
    des Videos) – schnelle Handgriffe sehen dann aus wie die langsamen, mit denen gelernt wurde."""
    half, grid, zoom = ACTION_LOOKS[name]
    half, grid = half / slow, grid / slow
    side = getattr(watcher, "side", SIDE)
    ts = np.arange(t0, t1, grid)

    def batches():
        batch = []
        for ims, grays in windows(video, ts, half):
            c = motion_center(grays)
            batch.append(np.stack([square(i, c, zoom, side) for i in ims]))
            if len(batch) == BATCH:
                yield np.stack(batch)
                batch = []
        if batch:
            yield np.stack(batch)

    out, source = [], batches()
    with ThreadPoolExecutor(1) as pool:  # nächstes Bündel lesen, während das Modell rechnet
        ahead = pool.submit(next, source, None)
        while (b := ahead.result()) is not None:
            ahead = pool.submit(next, source, None)
            out.append(watcher(b))
    return {"t": ts, "p": np.concatenate(out).astype(np.float32) if out else np.zeros((0, 174), np.float32)}


def load_looks(sset: str, stem: str, folder: Path = ACTION_DIR) -> dict:
    """{Blick: {"t", "p"}} eines Clips; leer, wenn noch nichts da ist (gespeichert mit watch.save_look)."""
    f = Path(folder) / f"{sset}_{stem}.pkl"
    return {k: v for k, v in pickle.load(open(f, "rb")).items() if k in ACTION_LOOKS} if f.exists() else {}


# ------------------------------------------------------------------------------------------------ Merkmale
def verbs(labels: list[str]) -> tuple[list[str], np.ndarray]:
    """(Verben, Zuordnung Klasse → Verb) nach dem ersten Wort des Klassennamens."""
    first = [re.sub(r"[^a-z]", "", s.lower().split()[0]) for s in labels]
    names = sorted(set(first))
    return names, np.array([names.index(f) for f in first])


def verb_features(p: np.ndarray, labels: list[str]) -> np.ndarray:
    """(T, Klassen) → (T, Verben): Summe je Verb, logarithmiert (Unterschiede zwischen kleinen Werten zählen mit)."""
    names, idx = verbs(labels)
    out = np.zeros((len(p), len(names)))
    np.add.at(out.T, idx, np.asarray(p, float).T)
    return np.log10(out + 1e-3)


def class_names() -> list[str]:
    """Klassennamen aus der lokalen Konfiguration (ohne das Modell zu laden)."""
    import json

    c = json.loads((action_path() / "config.json").read_text(encoding="utf-8"))["id2label"]
    return [c[str(i)] for i in range(len(c))]
