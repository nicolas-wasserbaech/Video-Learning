"""Zuschauer: ein lokales Bild-Sprach-Modell (Qwen3.5-2B) schaut sich das Video an – unabhängig von Hand- und Objekterkennung.

Idee des Nutzers (24.12.): Mehrere voneinander unabhängige Beobachter sehen das Video; wo sie sich uneinig sind, wurde die
Stelle nicht verstanden und wird "zurückgespult". Die bisherigen Beobachter (Regeln, Netz) hängen beide an MediaPipe und
YOLOE und sind auf fremdem Material an denselben Stellen blind. Der Zuschauer sieht nur Bilder.

Blicke (LOOKS), je drei Bilder um den Zeitpunkt:
  ganz      erster Durchgang: ganzes Bild, ±0,6 s, alle 0,5 s – "hält eine Hand etwas?"
  nah       erster Durchgang: Ausschnitt um die Bewegung (Bilddifferenz, ohne Handerkennung), ±0,25 s, alle 0,5 s
  fein      zurückgespult: Ausschnitt, ±0,2 s, alle 0,2 s – dieselbe Frage
  ereignis  gezielte Frage (Option, nicht benutzt): ganzes Bild, ±0,4 s, alle 0,2 s – "wird gerade gegriffen, losgelassen oder
            nichts davon?". Das kleine Modell kann sie nicht beantworten (10 eigene Clips: AUC Greifen 0,52, Loslassen 0,62; schon
            die Änderung der Halte-Antwort zeigt Greifen besser an, 0,69).

Gewertet wird nicht der Antworttext, sondern die Wahrscheinlichkeit der Antwortwörter am ersten erzeugten Zeichen – das gibt
ein stetiges Maß und braucht nur einen Durchlauf je Frage (~0,2 s auf der RTX 5060). Alles läuft lokal (video/vlm.py)."""
from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np

WATCH_VERSION = 1
WATCH_DIR = Path("data/understand/qwen_blick")
IMAGE_SIDE = 512  # längste Bildseite für das Modell
READ_SIDE = 1280  # Bilder beim Lesen höchstens so groß (Arbeitsspeicher); der Ausschnitt entsteht daraus
BATCH = 4
CROP_HALF = 0.25  # halbe Kantenlänge des Ausschnitts [längste Bildseite]

HOLD = ("These 3 images are consecutive moments of a video (about {dt} seconds apart). Look at the hands. In the MIDDLE image, is a hand "
        "holding or carrying an object (gripped, not just touching or reaching for it)? Answer with one word: Yes or No.")  # fmt: skip
EVENT = ("These 3 images are consecutive moments of a video (about {dt} seconds apart). Compare them and look at the hands. What happens "
         "around the MIDDLE image? A: a hand grasps an object and picks it up. B: a hand puts an object down and lets go of it. "
         "C: neither. Answer with one letter: A, B or C.")  # fmt: skip
# Blick → (Frage, Antworten (je Gruppe von Schreibweisen), Abstand der Bilder [s], Raster [s], Ausschnitt?)
LOOKS: dict[str, tuple[str, tuple[tuple[str, ...], ...], float, float, bool]] = {
    "ganz": (HOLD, (("Yes", " Yes", "yes"), ("No", " No", "no")), 0.6, 0.5, False),
    "nah": (HOLD, (("Yes", " Yes", "yes"), ("No", " No", "no")), 0.25, 0.5, True),
    "fein": (HOLD, (("Yes", " Yes", "yes"), ("No", " No", "no")), 0.2, 0.2, True),
    "ereignis": (EVENT, (("A", " A"), ("B", " B"), ("C", " C")), 0.4, 0.2, False),
}
FIRST, REWIND = ("ganz", "nah"), ("fein",)  # erster Durchgang, Zurückspulen


def motion_crop(ims: list[np.ndarray], half: float = CROP_HALF) -> list[np.ndarray]:
    """Gleicher Ausschnitt aus allen Bildern um die stärkste Bewegung (Bilddifferenz); ohne Bewegung das ganze Bild."""
    import cv2

    g = [cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY), (0, 0), 5).astype(float) for i in ims]
    d = sum(abs(a - b) for a, b in zip(g, g[1:]))
    H, W = d.shape
    m = d > max(np.percentile(d, 97), 4)
    if m.sum() < 50:
        return ims
    ys, xs = np.nonzero(m)
    cy, cx, r = np.median(ys), np.median(xs), half * max(H, W)
    y0, y1, x0, x1 = int(max(cy - r, 0)), int(min(cy + r, H)), int(max(cx - r, 0)), int(min(cx + r, W))
    return [i[y0:y1, x0:x1] for i in ims]


def triples(video: str | Path, times: Iterable[float], dt: float) -> Iterator[list[np.ndarray]]:
    """Je Zeitpunkt drei RGB-Bilder (t−dt, t, t+dt); liest das Video einmal der Reihe nach und hält nur, was noch
    gebraucht wird. Zeiten außerhalb des Videos bekommen das erste bzw. letzte Bild."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    want = [[int(round(max(t + d, 0.0) * fps)) for d in (-dt, 0.0, dt)] for t in times]
    need = {i for w in want for i in w}
    buf: dict[int, np.ndarray] = {}
    pos, last, end = 0, None, False
    for w in want:
        while not end and pos <= max(w):
            if not cap.grab():
                end = True
                break
            if pos in need or last is None:
                im = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
                s = min(1.0, READ_SIDE / max(im.shape[:2]))
                last = buf[pos] = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
            pos += 1
        if last is None:
            raise ValueError(f"kein Bild lesbar: {video}")
        yield [buf.get(i, last) for i in w]
        for i in [i for i in buf if i < min(w) - 2 * dt * fps - 1]:
            del buf[i]
    cap.release()


class QwenWatcher:
    """Antwort-Wahrscheinlichkeiten des lokalen Bild-Sprach-Modells für Bildertripel (gebündelt)."""

    def __init__(self, vlm=None):
        from vidlearn.video.vlm import LocalVLM

        self.vlm = vlm or LocalVLM()
        self.vlm.processor.tokenizer.padding_side = "left"
        # InternVL zerlegt sonst jedes Bild in bis zu 12 Kacheln (3-mal so viele Bilder, passt nicht in den Grafikspeicher)
        tiles = hasattr(getattr(self.vlm.processor, "image_processor", None), "crop_to_patches")
        self.extra = {"processor_kwargs": {"images_kwargs": {"crop_to_patches": False}}} if tiles else {}

    def __call__(self, batch: list[list[np.ndarray]], question: str, answers) -> np.ndarray:
        import torch
        from PIL import Image

        def small(im):
            s = min(1.0, IMAGE_SIDE / max(im.shape[:2]))
            return Image.fromarray(np.ascontiguousarray(im)).resize((max(int(im.shape[1] * s), 32), max(int(im.shape[0] * s), 32)))

        pr = self.vlm.processor
        msg = [[{"role": "user", "content": [{"type": "image", "image": small(i)} for i in ims] + [{"type": "text", "text": question}]}]
               for ims in batch]  # fmt: skip
        x = pr.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                                   padding=True, enable_thinking=False, **self.extra).to(self.vlm.device)  # fmt: skip
        with torch.no_grad():
            p = torch.softmax(self.vlm.model(**x, logits_to_keep=1).logits[:, -1].float(), -1)
        ids = [[pr.tokenizer.encode(w, add_special_tokens=False)[0] for w in group] for group in answers]
        q = torch.stack([p[:, sorted(set(i))].sum(1) for i in ids], 1)
        return (q / (q.sum(1, keepdim=True) + 1e-9)).cpu().numpy()

    def close(self) -> None:
        self.vlm.close()


def look(video: str | Path, name: str, t0: float, t1: float, watcher: Callable, times: np.ndarray | None = None, slow: float = 1.0) -> dict:
    """Ein Blick über [t0, t1) im Raster des Blicks (oder zu gegebenen Zeiten): {"t", "p"} mit p (T,) = P(ja) bzw.
    (T, 2) = P(greifen), P(loslassen). slow = Zeitlupe (2: halb so schnell, siehe action.look)."""
    question, answers, dt, grid, crop = LOOKS[name]
    ts = np.arange(t0, t1, grid / slow) if times is None else np.asarray(times, float)
    out, batch = [], []
    for ims in triples(video, ts, dt / slow):
        batch.append(motion_crop(ims) if crop else ims)
        if len(batch) == BATCH:
            out.append(watcher(batch, question.format(dt=dt), answers)); batch = []  # fmt: skip
    if batch:
        out.append(watcher(batch, question.format(dt=dt), answers))
    p = np.concatenate(out) if out else np.zeros((0, len(answers)))
    return {"t": ts, "p": p[:, 0] if len(answers) == 2 else p[:, :-1]}


# ------------------------------------------------------------------------------------------------ Zwischenspeicher
def slow_dir(folder: Path, slow: float) -> Path:
    """Ordner der Blicke in Zeitlupe, z. B. qwen_blick_z2."""
    return Path(folder) if slow == 1 else Path(folder).with_name(f"{Path(folder).name}_z{slow:g}")


def watch_file(sset: str, stem: str, folder: Path = WATCH_DIR) -> Path:
    return Path(folder) / f"{sset}_{stem}.pkl"


def load_watch(sset: str, stem: str, folder: Path = WATCH_DIR) -> dict | None:
    """{Blick: {"t", "p"}} eines Clips; die ersten beiden Blicke liegen im einfachen Format des ersten Laufs."""
    f = watch_file(sset, stem, folder)
    if not f.exists():
        return None
    d = pickle.load(open(f, "rb"))
    out = {k: {"t": d["t"], "p": d[k]} for k in FIRST if k in d}
    out.update({k: d[k] for k in LOOKS if k in d and k not in FIRST})
    return out


def save_look(sset: str, stem: str, name: str, res: dict, folder: Path = WATCH_DIR) -> None:
    f = watch_file(sset, stem, folder)
    f.parent.mkdir(parents=True, exist_ok=True)
    d = pickle.load(open(f, "rb")) if f.exists() else {}
    if name in FIRST:
        d["t"], d[name] = res["t"], res["p"]
    else:
        d[name] = res
    d["version"] = WATCH_VERSION
    tmp = f.with_suffix(".tmp")
    pickle.dump(d, open(tmp, "wb"))
    tmp.replace(f)
