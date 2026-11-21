"""Objekte im Video finden und verfolgen.

Zwei Schritte:
1. Startbox des manipulierten Objekts bestimmen
   - automatisch (`find_moved_object`): Kandidaten = Bildbereiche, die sich zwischen Anfang und Ende des Clips
     verändert haben (Hand/Arm herausgerechnet); Auswahl = Kandidat, an dem das Objekt anfangs lag und dem die
     Hand nahekommt. Funktioniert bei fester Kamera ohne trainiertes Modell.
     Erweiterungspunkt: Ein Objekterkennungsmodell (z. B. Open-Vocabulary-Detektor) kann später zusätzliche
     Kandidaten liefern (`candidates`-Argument von `select_candidate`) – die Auswahl über die Hand bleibt gleich.
   - manuell (`select_object_interactive`): Rechteck im Video markieren
2. Verfolgen (`track_object`): OpenCV-CSRT-Tracker ab der Startbox

Boxen sind (x, y, w, h) in Pixeln des Originalvideos.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from vidlearn.video.hands import MIDDLE_MCP, WRIST, HandTrack, iter_frames

WORK_WIDTH = 960  # Arbeitsauflösung für den Tracker
CHANGE_WIDTH = 480  # Arbeitsauflösung für die Veränderungserkennung


@dataclass
class ObjectTrack:
    t: np.ndarray  # (N,)
    frame_idx: np.ndarray  # (N,)
    valid: np.ndarray  # (N,) Tracker meldet Erfolg
    boxes: np.ndarray  # (N, 4) x, y, w, h [px]
    width: int
    height: int
    fps: float
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.t)

    @property
    def centers(self) -> np.ndarray:
        return self.boxes[:, :2] + self.boxes[:, 2:] / 2

    @property
    def size(self) -> float:
        """Typische Objektgröße [px] (Wurzel der Boxfläche)."""
        return float(np.median(np.sqrt(self.boxes[self.valid, 2] * self.boxes[self.valid, 3])))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, t=self.t, frame_idx=self.frame_idx, valid=self.valid, boxes=self.boxes,
            width=self.width, height=self.height, fps=self.fps, meta=np.array(json.dumps(self.meta)),
        )  # fmt: skip
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ObjectTrack":
        with np.load(path, allow_pickle=False) as f:
            return cls(
                t=f["t"], frame_idx=f["frame_idx"], valid=f["valid"], boxes=f["boxes"], width=int(f["width"]),
                height=int(f["height"]), fps=float(f["fps"]), meta=json.loads(str(f["meta"])),
            )  # fmt: skip


# ---------------------------------------------------------------------------------------------- Hilfsfunktionen
def _read_frame(video, t: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, bgr = cap.read()
    cap.release()
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None


def _is_dark(rgb: np.ndarray) -> bool:
    return float(rgb.mean()) < 25.0


def hand_arm_mask(image_lm: np.ndarray, width: int, height: int) -> np.ndarray:
    """Maske (uint8) für Hand + Unterarm: konvexe Hülle der Landmarks (vergrößert) und ein Streifen vom
    Handgelenk aus Richtung Bildrand (der Arm liegt gegenüber den Fingern)."""
    mask = np.zeros((height, width), np.uint8)
    pts = image_lm[:, :2] * [width, height]
    hand = np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST]) + 1e-6
    cv2.fillConvexPoly(mask, cv2.convexHull(pts.astype(np.int32)), 255)
    d = (pts[WRIST] - pts[MIDDLE_MCP]) / hand
    perp = np.array([-d[1], d[0]])
    w = 0.75 * hand
    L = 2.0 * (width + height)
    arm = np.array([pts[WRIST] + perp * w, pts[WRIST] - perp * w, pts[WRIST] - perp * w + d * L, pts[WRIST] + perp * w + d * L])
    cv2.fillConvexPoly(mask, arm.astype(np.int32), 255)
    k = max(3, int(0.35 * hand))
    return cv2.dilate(mask, np.ones((k, k), np.uint8))


def _hand_at(track: HandTrack, t: float) -> np.ndarray | None:
    i = int(np.argmin(np.abs(track.t - t)))
    return track.image_lm[i] if track.valid[i] and abs(track.t[i] - t) < 0.1 else None


def _masked_median(video, track: HandTrack, times, scale: float) -> np.ndarray | None:
    """Pixelweiser Median über mehrere Frames, Hand/Arm-Bereiche ausgenommen (→ ruhender Hintergrund)."""
    stack = []
    for t in times:
        rgb = _read_frame(video, t)
        if rgb is None or _is_dark(rgb):
            continue
        small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        lm = _hand_at(track, t)
        if lm is not None:
            small[hand_arm_mask(lm, small.shape[1], small.shape[0]) > 0] = np.nan
        stack.append(small)
    if len(stack) < 3:
        return None
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(np.stack(stack), axis=0)


# ---------------------------------------------------------------------------------------------- automatische Suche
@dataclass
class Candidate:
    box: tuple[float, float, float, float]  # px im Originalvideo
    present_at_start: bool  # True: Objekt lag anfangs hier (verschwindet später)
    strength: float  # Stärke der Veränderung
    source: str = "change"


def change_candidates(video, track: HandTrack, window: float = 0.2, n_frames: int = 9) -> list[Candidate]:
    """Bereiche, die sich zwischen Clipanfang und -ende verändert haben (Hand/Arm ausgenommen)."""
    duration = float(track.t[-1] - track.t[0]) if len(track) > 1 else 0.0
    if duration < 1.0:
        return []
    scale = CHANGE_WIDTH / track.width
    t0 = float(track.t[0])
    early = _masked_median(video, track, np.linspace(t0, t0 + window * duration, n_frames), scale)
    late = _masked_median(video, track, np.linspace(t0 + (1 - window) * duration, t0 + duration, n_frames), scale)
    if early is None or late is None:
        return []
    valid = np.isfinite(early).all(-1) & np.isfinite(late).all(-1)
    diff = np.where(valid[..., None], early - late, 0.0)
    diff -= np.median(diff[valid], axis=0)  # globale Belichtungsänderung ausgleichen
    dist = np.linalg.norm(diff, axis=-1)
    binary = (dist > 40.0).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    H, W = binary.shape
    cands = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if not (0.0005 * H * W <= area <= 0.08 * H * W):
            continue
        if x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2:  # am Bildrand: meist Arm/Randobjekte
            continue
        if area / (w * h) < 0.25:
            continue
        comp = labels == k
        ring = cv2.dilate(comp.astype(np.uint8), np.ones((max(5, w // 2), max(5, h // 2)), np.uint8)).astype(bool) & ~comp & valid
        inner = comp & valid
        if ring.sum() < 10 or inner.sum() < 10:
            continue
        d_early = np.linalg.norm(early[inner].mean(0) - early[ring].mean(0))
        d_late = np.linalg.norm(late[inner].mean(0) - late[ring].mean(0))
        box = (x / scale, y / scale, w / scale, h / scale)
        cands.append(Candidate(box, bool(d_early > d_late), float(abs(d_early - d_late) * np.sqrt(area))))
    return cands


def select_candidate(candidates: list[Candidate], track: HandTrack, max_hand_dist: float = 1.5) -> Candidate | None:
    """Wählt das manipulierte Objekt: lag anfangs dort, und die Hand kommt ihm nahe (≤ max_hand_dist Objektgrößen)."""
    pts = track.image_lm[track.valid][:, :, :2] * [track.width, track.height]  # (M, 21, 2)
    best, best_score = None, 0.0
    for c in candidates:
        if not c.present_at_start:
            continue
        x, y, w, h = c.box
        center, size = np.array([x + w / 2, y + h / 2]), np.sqrt(w * h)
        if len(pts) == 0:
            continue
        closest = float(np.min(np.linalg.norm(pts - center, axis=-1))) / size
        if closest > max_hand_dist:
            continue
        score = c.strength / (1.0 + closest)
        if score > best_score:
            best, best_score = c, score
    return best


def _first_clear_time(video, track: HandTrack, box, t_max: float | None = None) -> float:
    """Frühester (nicht dunkler) Zeitpunkt, an dem keine Hand über der Box liegt – dort wird der Tracker gestartet."""
    x, y, w, h = box
    m = 0.15 * max(w, h)

    def hand_over_box(i: int) -> bool:
        if not track.valid[i]:
            return False
        p = track.image_lm[i, :, :2] * [track.width, track.height]
        return bool(((p[:, 0] > x - m) & (p[:, 0] < x + w + m) & (p[:, 1] > y - m) & (p[:, 1] < y + h + m)).any())

    first_bright = None
    for i in range(len(track)):
        t = float(track.t[i])
        if t_max is not None and t > t_max:
            break
        if first_bright is None:  # Videos beginnen teils mit schwarzen Frames
            rgb = _read_frame(video, t)
            if rgb is None or _is_dark(rgb):
                continue
            first_bright = t
        if not hand_over_box(i):
            return t
    return first_bright if first_bright is not None else float(track.t[0])


def find_moved_object(video, track: HandTrack) -> tuple[tuple, float, dict] | None:
    """Automatische Startbox des manipulierten Objekts. Gibt (box, startzeit, info) oder None zurück."""
    cands = change_candidates(video, track)
    best = select_candidate(cands, track)
    if best is None:
        return None
    x, y, w, h = best.box
    pad = 0.06 * max(w, h)
    W, H = track.width, track.height
    box = (max(0.0, x - pad), max(0.0, y - pad), min(W - 1.0, w + 2 * pad), min(H - 1.0, h + 2 * pad))
    t_init = _first_clear_time(video, track, box, t_max=track.t[0] + 0.5 * (track.t[-1] - track.t[0]))
    info = {"n_candidates": len(cands), "strength": best.strength}
    return tuple(float(v) for v in box), t_init, info


# ---------------------------------------------------------------------------------------------- manuelle Markierung
def select_object_interactive(video, t: float = 0.0) -> tuple | None:
    """Öffnet ein Fenster: Rechteck um das Objekt ziehen, mit ENTER/Leertaste bestätigen, C = abbrechen."""
    rgb = _read_frame(video, t)
    while rgb is not None and _is_dark(rgb):
        t += 0.2
        rgb = _read_frame(video, t)
    if rgb is None:
        return None
    scale = min(1.0, 1280 / rgb.shape[1])
    small = cv2.resize(rgb, None, fx=scale, fy=scale)
    title = "Objekt markieren: Rechteck ziehen, ENTER = OK, C = Abbruch"
    x, y, w, h = cv2.selectROI(title, cv2.cvtColor(small, cv2.COLOR_RGB2BGR), showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    if w == 0 or h == 0:
        return None
    return (x / scale, y / scale, w / scale, h / scale), t


# ---------------------------------------------------------------------------------------------- Verfolgung
def track_object(
    video, init_box, init_t: float, start: float = 0.0, end: float | None = None, stride: int = 1, progress: bool = True
) -> ObjectTrack:
    """Verfolgt das Objekt ab `init_t` (CSRT). Vor `init_t` wird angenommen, dass es ruhig an der Startbox lag."""
    from vidlearn.video.hands import video_info

    width, height, fps, n_total = video_info(video)
    scale = min(1.0, WORK_WIDTH / width)
    tracker = None
    ts, idxs, valid, boxes = [], [], [], []
    init_box = np.asarray(init_box, float)
    for idx, t, rgb in iter_frames(video, start, end, stride):
        ok, box = True, init_box
        if t + 1e-6 >= init_t:
            small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if tracker is None:
                tracker = cv2.TrackerCSRT.create()
                tracker.init(small, tuple(int(round(v * scale)) for v in init_box))
            else:
                ok, b = tracker.update(small)
                box = np.asarray(b, float) / scale if ok else (boxes[-1] if boxes else init_box)
        ts.append(t)
        idxs.append(idx)
        valid.append(bool(ok))
        boxes.append(np.asarray(box, float))
        if progress and len(ts) % 50 == 0:
            print(f"\r  Objektverfolgung: Frame {idx}/{n_total}", end="", flush=True)
    if progress:
        print(f"\r  Objektverfolgung: {len(ts)} Frames{' ' * 20}")
    meta = {"init_box": [float(v) for v in init_box], "init_t": float(init_t), "start": start, "end": end, "stride": stride}
    return ObjectTrack(np.array(ts), np.array(idxs), np.array(valid), np.array(boxes), width, height, fps, meta)
