"""Handerkennung im Video (MediaPipe HandLandmarker, 21 Landmarks pro Hand).

Ergebnis ist ein `HandTrack` mit einer ausgewählten Hand pro Frame:
- image_lm: normierte Bildkoordinaten (x, y ∈ [0, 1], y nach unten; z relativ)
- world_lm: metrische 3D-Koordinaten [m] relativ zur Handmitte, Achsen wie die Kamera (x rechts, y unten, z weg)

Händigkeit ("left"/"right") bezieht sich auf die Person im Video bei normaler, nicht gespiegelter Aufnahme.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vidlearn.paths import HAND_MODEL

# Landmark-Indizes (MediaPipe-Handmodell)
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
PINKY_MCP = 17
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]  # fmt: skip


@dataclass
class HandTrack:
    t: np.ndarray  # (N,) Zeit [s] im Video
    frame_idx: np.ndarray  # (N,) Framenummer im Video
    valid: np.ndarray  # (N,) Hand erkannt
    image_lm: np.ndarray  # (N, 21, 3)
    world_lm: np.ndarray  # (N, 21, 3)
    score: np.ndarray  # (N,)
    width: int
    height: int
    fps: float
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.t)

    @property
    def detection_rate(self) -> float:
        return float(self.valid.mean()) if len(self) else 0.0

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, t=self.t, frame_idx=self.frame_idx, valid=self.valid, image_lm=self.image_lm,
            world_lm=self.world_lm, score=self.score, width=self.width, height=self.height, fps=self.fps,
            meta=np.array(json.dumps(self.meta)),
        )  # fmt: skip
        return path

    @classmethod
    def load(cls, path: str | Path) -> "HandTrack":
        with np.load(path, allow_pickle=False) as f:
            return cls(
                t=f["t"], frame_idx=f["frame_idx"], valid=f["valid"], image_lm=f["image_lm"],
                world_lm=f["world_lm"], score=f["score"], width=int(f["width"]), height=int(f["height"]),
                fps=float(f["fps"]), meta=json.loads(str(f["meta"])),
            )  # fmt: skip


@contextlib.contextmanager
def _quiet_stderr():
    """MediaPipe/LiteRT schreibt beim Laden viele INFO-Zeilen direkt auf stderr – kurz umleiten."""
    try:
        fd = os.dup(2)
    except OSError:
        yield
        return
    with open(os.devnull, "w") as devnull:
        os.dup2(devnull.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(fd, 2)
            os.close(fd)


def _create_landmarker(num_hands: int):
    if not HAND_MODEL.exists():
        raise FileNotFoundError(f"Handmodell fehlt: {HAND_MODEL}\nBitte ausführen:  python scripts/setup_assets.py")
    import mediapipe as mp  # noqa: F401  (schwerer Import, nur bei Bedarf)
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    with _quiet_stderr():
        return vision.HandLandmarker.create_from_options(opts)


def video_info(path: str | Path) -> tuple[int, int, float, int]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video kann nicht geöffnet werden: {path}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return w, h, fps, n


def iter_frames(path: str | Path, start: float = 0.0, end: float | None = None, stride: int = 1):
    """Liefert (framenummer, zeit_s, rgb_bild) – sequentiell, ohne alle Frames im Speicher zu halten."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    first = int(round(start * fps))
    if first > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    idx = first
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t = idx / fps
            if end is not None and t > end:
                break
            if (idx - first) % stride == 0:
                yield idx, t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()


def _select_track(candidates: list[list[tuple]], label: str, jump: float = 0.12):
    """Wählt pro Frame eine Hand: bevorzugt nahe der Position im Vorframe (robust gegen Label-Wechsel),
    sonst die Kandidatin mit passendem Label und höchster Konfidenz."""
    chosen: list[tuple | None] = []
    prev = None
    for cands in candidates:
        pick = None
        if prev is not None and cands:
            d = [np.linalg.norm(c[1][WRIST, :2] - prev[WRIST, :2]) for c in cands]
            if min(d) < jump:
                pick = cands[int(np.argmin(d))]
        if pick is None:
            same = [c for c in cands if c[0] == label]
            if same:
                pick = max(same, key=lambda c: c[3])
        chosen.append(pick)
        prev = pick[1] if pick is not None else prev
    return chosen


def _motion(chosen: list[tuple | None]) -> float:
    pts = [c[1][[THUMB_TIP, INDEX_TIP], :2].mean(0) for c in chosen if c is not None]
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) if len(pts) > 1 else 0.0


def extract_hand_track(
    video: str | Path,
    hand: str = "auto",
    start: float = 0.0,
    end: float | None = None,
    stride: int = 1,
    progress: bool = True,
) -> HandTrack:
    """Erkennt Hände in jedem `stride`-ten Frame und wählt eine Hand aus.

    hand: "auto" (die Hand, die sich am meisten bewegt), "left" oder "right".
    """
    import mediapipe as mp

    if hand not in ("auto", "left", "right"):
        raise ValueError("hand muss 'auto', 'left' oder 'right' sein")
    width, height, fps, n_total = video_info(video)
    landmarker = _create_landmarker(num_hands=2)
    times, idxs, candidates = [], [], []
    try:
        for i, (idx, t, rgb) in enumerate(iter_frames(video, start, end, stride)):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = landmarker.detect_for_video(image, int(round(t * 1000)))
            cands = []
            for k in range(len(res.hand_landmarks)):
                il = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[k]], np.float32)
                wl = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[k]], np.float32)
                cat = res.handedness[k][0]
                cands.append((cat.category_name.lower(), il, wl, float(cat.score)))
            times.append(t)
            idxs.append(idx)
            candidates.append(cands)
            if progress and i % 50 == 0:
                print(f"\r  Handerkennung: Frame {idx}/{n_total}", end="", flush=True)
    finally:
        with _quiet_stderr():
            landmarker.close()
    if progress:
        print(f"\r  Handerkennung: {len(times)} Frames analysiert{' ' * 20}")

    if hand == "auto":
        tracks = {lab: _select_track(candidates, lab) for lab in ("left", "right")}
        hand = max(tracks, key=lambda lab: _motion(tracks[lab]))
        chosen = tracks[hand]
    else:
        chosen = _select_track(candidates, hand)

    n = len(times)
    image_lm = np.zeros((n, 21, 3), np.float32)
    world_lm = np.zeros((n, 21, 3), np.float32)
    score = np.zeros(n, np.float32)
    valid = np.zeros(n, bool)
    for i, c in enumerate(chosen):
        if c is not None:
            image_lm[i], world_lm[i], score[i], valid[i] = c[1], c[2], c[3], True
    meta = {"source": str(video), "hand": hand, "start": start, "end": end, "stride": stride}
    return HandTrack(np.array(times), np.array(idxs), valid, image_lm, world_lm, score, width, height, fps, meta)
