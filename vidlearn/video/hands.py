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
    # die jeweils andere Hand (falls zwei im Bild) – für die Wahl der Hand, die mit dem Objekt hantiert
    alt_valid: np.ndarray | None = None
    alt_image_lm: np.ndarray | None = None
    alt_world_lm: np.ndarray | None = None
    alt_score: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.t)

    @property
    def detection_rate(self) -> float:
        return float(self.valid.mean()) if len(self) else 0.0

    def swapped(self, a: int, b: int) -> "HandTrack":
        """Kopie, in der für die Frames [a, b) Haupthand und andere Hand vertauscht sind."""
        if self.alt_valid is None:
            return self
        out = HandTrack(self.t, self.frame_idx, self.valid.copy(), self.image_lm.copy(), self.world_lm.copy(),
                        self.score.copy(), self.width, self.height, self.fps, dict(self.meta), self.alt_valid.copy(),
                        self.alt_image_lm.copy(), self.alt_world_lm.copy(), self.alt_score.copy())  # fmt: skip
        for x, y in (("valid", "alt_valid"), ("image_lm", "alt_image_lm"), ("world_lm", "alt_world_lm"), ("score", "alt_score")):
            u, v = getattr(out, x), getattr(out, y)
            u[a:b], v[a:b] = v[a:b].copy(), u[a:b].copy()
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        alt = {}
        if self.alt_valid is not None:
            alt = dict(alt_valid=self.alt_valid, alt_image_lm=self.alt_image_lm, alt_world_lm=self.alt_world_lm,
                       alt_score=self.alt_score)  # fmt: skip
        np.savez_compressed(
            path, t=self.t, frame_idx=self.frame_idx, valid=self.valid, image_lm=self.image_lm,
            world_lm=self.world_lm, score=self.score, width=self.width, height=self.height, fps=self.fps,
            meta=np.array(json.dumps(self.meta)), **alt,
        )  # fmt: skip
        return path

    @classmethod
    def load(cls, path: str | Path) -> "HandTrack":
        with np.load(path, allow_pickle=False) as f:
            return cls(
                t=f["t"], frame_idx=f["frame_idx"], valid=f["valid"], image_lm=f["image_lm"],
                world_lm=f["world_lm"], score=f["score"], width=int(f["width"]), height=int(f["height"]),
                fps=float(f["fps"]), meta=json.loads(str(f["meta"])),
                **({k: f[k] for k in ("alt_valid", "alt_image_lm", "alt_world_lm", "alt_score")} if "alt_valid" in f.files else {}),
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


def hand_sizes_px(image_lm: np.ndarray, world_lm: np.ndarray | None, width: int, height: int) -> np.ndarray:
    """Handgröße je Bild [px] = Abstand Handgelenk–Mittelfinger-Grundgelenk, robust gegen perspektivische Verkürzung:
    Zeigt die Hand zur Kamera, schrumpft diese Strecke im Bild (TT8: 76 px, der Würfel daneben galt als "zu groß"; TT1:
    das Buch fiel als Bezug heraus). Die Handbreite (Zeige- bis Kleinfinger-Grundgelenk) steht quer dazu und wird
    über das metrische Verhältnis beider Strecken (3D-Landmarks) umgerechnet; es gilt der größere Wert.
    image_lm (N, 21, ≥2) normiert, world_lm (N, 21, 3) metrisch oder None (dann nur die Längsstrecke)."""
    px = np.asarray(image_lm)[:, :, :2] * [width, height]
    along = np.linalg.norm(px[:, MIDDLE_MCP] - px[:, WRIST], axis=1)
    if world_lm is None:
        return along
    w = np.asarray(world_lm)
    across = np.linalg.norm(px[:, INDEX_MCP] - px[:, PINKY_MCP], axis=1)
    ratio = np.linalg.norm(w[:, MIDDLE_MCP] - w[:, WRIST], axis=1) / np.maximum(
        np.linalg.norm(w[:, INDEX_MCP] - w[:, PINKY_MCP], axis=1), 1e-6)  # fmt: skip
    ratio = np.where(np.isfinite(ratio), np.clip(ratio, 0.8, 2.0), 1.0)
    return np.maximum(along, across * ratio)


HAND_TRACK_VERSION = 7  # Cache-Version (5: beide Hände gemeinsam verfolgt – keine übernimmt die andere nach einer Lücke;
#   7: andere Hand auch ohne sichtbare Haupthand, nie gleich der Haupthand; doppelte Erkennungen zusammengefasst,
#   eine Spur startet nicht auf der Hand der anderen)


DUP_IOU, DUP_LM = 0.1, 0.4  # doppelte Erkennung derselben Hand: Landmark-Boxen überlappen (IoU) und Landmarks im
# Mittel näher als so viele Boxdiagonalen (gemessen: Duplikate 0,06–0,24, zwei sich überlappende Hände 0,64)


def _dedupe_hands(cands: list[tuple]) -> list[tuple]:
    """MediaPipe meldet dieselbe Hand gelegentlich zweimal (TT1: ruhende Hand, Handgelenke 4–6 % der Bildbreite
    auseinander) – dann startete die zweite Spur auf dem Duplikat. Behalten wird die sicherere Erkennung."""
    if len(cands) < 2:
        return cands
    keep: list[tuple] = []
    for c in sorted(cands, key=lambda x: -x[3]):
        pc = c[1][:, :2]
        bc = np.r_[pc.min(0), pc.max(0)]
        dup = False
        for k in keep:
            pk = k[1][:, :2]
            bk = np.r_[pk.min(0), pk.max(0)]
            lo, hi = np.maximum(bc[:2], bk[:2]), np.minimum(bc[2:], bk[2:])
            inter = float(np.prod(np.clip(hi - lo, 0, None)))
            union = float(np.prod(bc[2:] - bc[:2]) + np.prod(bk[2:] - bk[:2])) - inter
            diag = 0.5 * float(np.linalg.norm(bc[2:] - bc[:2]) + np.linalg.norm(bk[2:] - bk[:2]))
            lm = float(np.mean(np.linalg.norm(pc - pk, axis=1))) / max(diag, 1e-6)
            if union > 0 and inter / union >= DUP_IOU and lm < DUP_LM:
                dup = True
                break
        if not dup:
            keep.append(c)
    return [c for c in cands if any(c is k for k in keep)]  # Reihenfolge wie gemeldet


def _wrist_dist(c, prev) -> float:
    return float(np.linalg.norm(c[1][WRIST, :2] - prev[WRIST, :2]))


def _follow_both(candidates: list[list[tuple]], times: np.ndarray, a: int, b: int, labels=("left", "right"),
                 radius: float = 0.15, grow: float = 0.5) -> dict[str, list]:  # fmt: skip
    """Beide Hände innerhalb [a, b) verfolgen: je Hand Start bei der ersten Erkennung mit ihrem Label, die nicht schon
    die andere Spur hält, danach immer
    die Erkennung, die der letzten Position am nächsten liegt – aber nur innerhalb eines Umkreises, der mit der Dauer
    einer Lücke wächst (radius + grow · Lückendauer, normierte Bildkoordinaten). Liegt keine Erkennung im Umkreis,
    gilt die Hand als verloren. Wollen beide dieselbe Erkennung, waren zuletzt aber an verschiedenen Stellen (zwei
    Hände), bekommt sie die nähere; die andere nimmt die nächste übrige im Umkreis oder gilt als verloren (TT4: die
    greifende Hand verließ das Bild, ihre Spur sprang nach der Lücke auf die ruhende Hand). Folgen beide derselben Hand
    (Label wechselt bei nur einer Hand), teilen sie sich die Erkennung wie bisher."""
    out = {lab: [None] * (b - a) for lab in labels}
    state = {lab: (None, None) for lab in labels}  # letzte Landmarks, Zeit
    for i in range(a, b):
        cands = candidates[i]
        if not cands:
            continue
        picks = {}
        for lab in labels:
            prev, t_prev = state[lab]
            if prev is None:
                continue
            gate = radius + grow * (times[i] - t_prev)
            near = sorted((d, k) for k, c in enumerate(cands) if (d := _wrist_dist(c, prev)) <= gate)
            picks[lab] = (cands[near[0][1]], near[0][0], [cands[k] for _, k in near[1:]]) if near else None
        for lab in labels:  # Start: nicht auf der Hand, die die andere Spur gerade hält (TT1: Label der ruhenden
            if state[lab][0] is None:  # Hand wechselte, beide Spuren starteten dort – die greifende verfolgte keine)
                held = [p[0] for p in picks.values() if p is not None]
                same = [c for c in cands if c[0] == lab and not any(c is h for h in held)]
                picks[lab] = (max(same, key=lambda c: c[3]), 0.0) if same else None
        if len(labels) == 2:
            l0, l1 = labels
            p0, p1 = picks[l0], picks[l1]
            s0, s1 = state[l0][0], state[l1][0]
            if (p0 and p1 and p0[0] is p1[0] and s0 is not None and s1 is not None
                    and _wrist_dist((None, s0), s1) > radius):  # fmt: skip
                loser = l0 if p0[1] > p1[1] else l1
                rest = picks[loser][2]
                picks[loser] = (rest[0], None) if rest else None
        for lab in labels:
            if picks[lab] is not None:
                out[lab][i - a] = picks[lab][0]
                state[lab] = (picks[lab][0][1], times[i])
    return out


def _other_hand(cands: list[tuple], main, followed):
    """Andere Hand eines Bildes: die beste Erkennung, die nicht die Haupthand ist; ist die Haupthand nicht zu sehen
    (aus dem Bild), die Spur der anderen Hand – sonst fehlte dort auch die ruhende Hand (Beleg für freien Blick). Nie
    dieselbe Erkennung wie die Haupthand (folgen beide Spuren derselben Hand, teilen sie sich eine Erkennung)."""
    if main is None:
        return followed
    others = [o for o in cands if o is not main]
    return max(others, key=lambda x: x[3]) if others else None


def _follow(candidates: list[list[tuple]], times: np.ndarray, a: int, b: int, label: str,
            radius: float = 0.15, grow: float = 0.5) -> list:
    """Eine Hand verfolgen (gemeinsam mit der anderen, siehe _follow_both)."""
    other = "right" if label == "left" else "left"
    return _follow_both(candidates, times, a, b, (label, other), radius, grow)[label]


def _motion(chosen: list[tuple | None], a: int = 0, b: int | None = None) -> float:
    pts = [c[1][[THUMB_TIP, INDEX_TIP], :2].mean(0) for c in chosen[a:b] if c is not None]
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) if len(pts) > 1 else 0.0


def extract_hand_track(
    video: str | Path,
    hand: str = "auto",
    start: float = 0.0,
    end: float | None = None,
    stride: int = 1,
    progress: bool = True,
    cuts: list[float] = (),
) -> HandTrack:
    """Erkennt Hände in jedem `stride`-ten Frame; beide Hände werden verfolgt (Haupthand + andere Hand).

    hand: "auto" (pro Einstellung die Hand, die sich am meisten bewegt), "left" oder "right".
    cuts: Schnittzeitpunkte [s] – dort beginnt die Zuordnung der Hände neu.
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
            candidates.append(_dedupe_hands(cands))
            if progress and i % 50 == 0:
                print(f"\r  Handerkennung: Frame {idx}/{n_total}", end="", flush=True)
    finally:
        with _quiet_stderr():
            landmarker.close()
    if progress:
        print(f"\r  Handerkennung: {len(times)} Frames analysiert{' ' * 20}")

    t_arr = np.array(times)
    cut_frames = {int(np.searchsorted(t_arr, c - 1e-6)) for c in cuts if t_arr[0] < c <= t_arr[-1]}
    bounds = [0, *sorted(cut_frames), len(times)]
    n = len(times)
    arrays = {k: (np.zeros((n, 21, 3), np.float32), np.zeros((n, 21, 3), np.float32), np.zeros(n, np.float32),
                  np.zeros(n, bool)) for k in ("main", "alt")}  # fmt: skip
    per_shot = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        # je Einstellung beide Hände getrennt verfolgen; Haupthand = gewünschte bzw. die mit der meisten Bewegung
        follow = _follow_both(candidates, t_arr, a, b)
        main = hand if hand != "auto" else max(("left", "right"), key=lambda lab: _motion(follow[lab]))
        per_shot.append(main)
        other = "left" if main == "right" else "right"
        for i in range(a, b):
            c = follow[main][i - a]
            o = _other_hand(candidates[i], c, follow[other][i - a])
            for key, cc in (("main", c), ("alt", o)):
                if cc is not None:
                    il, wl, sc, va = arrays[key]
                    il[i], wl[i], sc[i], va[i] = cc[1], cc[2], cc[3], True
    image_lm, world_lm, score, valid = arrays["main"]
    meta = {"source": str(video), "hand": hand, "hands_per_shot": per_shot, "cuts": [float(c) for c in cuts],
            "start": start, "end": end, "stride": stride, "version": HAND_TRACK_VERSION}  # fmt: skip
    a_il, a_wl, a_sc, a_va = arrays["alt"]
    return HandTrack(t_arr, np.array(idxs), valid, image_lm, world_lm, score, width, height, fps, meta,
                     a_va, a_il, a_wl, a_sc)  # fmt: skip
