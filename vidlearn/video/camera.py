"""Kamerageometrie automatisch schätzen: Bildwinkel, Tischebene (Neigung, Rollen, Kamerahöhe) und Ausrichtung.

Grundlage ist MoGe-2 (Microsoft, MIT-Lizenz): Aus einem einzelnen Bild entsteht eine metrische 3D-Punktwolke im
Kameraframe (OpenCV: x rechts, y unten, z Blickrichtung) samt Kamera-Intrinsik.

Ablauf:
1. Einige Frames wählen, in denen das Objekt ruht und die Hand nicht daran ist.
2. Tischebene: je Bild zwei RANSAC-Ebenen (Ring um das ruhende Objekt; alles von der Objekthöhe abwärts – dahinter stehen Regale,
   Wände, Personen), ohne Objekt, Hand und Arm. Es gilt die Lage, auf die sich die meisten einigen (`consensus`).
   Normale = "oben", Abstand der Kamera zur Ebene = Kamerahöhe [m].
3. Drehung auf dem Tisch: Gerade Kanten auf der Tischebene (Tischkante, Brett, Unterlage, Maserung, Tastatur) zeigen, wie der Tisch
   steht (`table_edges`, `table_axis`). x = die Tischachse, die der Richtung "von der Person weg" am nächsten kommt, y = z × x. So steht
   die Person beim Roboterfuß und der Tisch gerade vor dem Roboter. Bis 28.12. kam die Drehung allein vom Unterarm; der steht oft 15–45°
   schräg, und mit ihm stand die ganze Szene schräg. Ohne Kanten gilt weiter die Richtung selbst.
4. Wo die Person sitzt (`face_person`, je Kamera über alle ihre Einstellungen): wohin beide Hände zeigen plus die Richtung Körper → Hand
   in 3D. Die Hand allein irrt, wenn sie stark abgeknickt greift.

Eingeblendete Hochkant- oder Breitbild-Aufnahmen (schwarze Seiten- bzw. Ober-/Unterbalken, auf YouTube häufig) werden
erkannt; MoGe sieht nur den Bildinhalt, die Intrinsik wird auf das Vollbild zurückgerechnet (Hauptpunkt verschoben).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

from vidlearn.paths import MODEL_DIR
from vidlearn.video.geometry import Intrinsics, lift_track
from vidlearn.video.hands import MIDDLE_MCP, WRIST, HandTrack
from vidlearn.video.objects import _read_frame, hand_arm_mask

DEFAULT_GEOMETRY_MODEL = "Ruicheng/moge-2-vits-normal"
INFER_WIDTH = 640  # Arbeitsauflösung für MoGe
BAR_LEVEL = 24  # Grauwert, unter dem eine Bildspalte/-zeile als schwarzer Balken gilt (95-%-Perzentil der Spalte)
BAR_MIN = 0.04  # Balken erst ab diesem Anteil der Bildbreite/-höhe abschneiden
# Plausibilität: Eine aufrechte Kamera sieht den Tisch von oben – Tisch-"oben" zeigt im Bild nach oben (y-Anteil der
# Normale ≤ UP_MAX_Y, Bild-y zeigt nach unten) und die Kamera ist höchstens MAX_ROLL_DEG gekippt. TT1 lieferte eine
# Ebene mit Rollwinkel 167° (Kamera kopfüber) – Szene links/rechts gespiegelt.
UP_MAX_Y = 0.05
MAX_ROLL_DEG = 60.0
N_FRAMES = 5  # Bilder je Einstellung
PLANE_TOL = 0.01  # Punkte der Tischebene: Abstand höchstens dieser Anteil der mittleren Tiefe (MoGe trifft den Maßstab nicht)
AGREE_DEG = 8.0  # Ebenen, die weniger voneinander abweichen, stimmen überein
LEAN_DEG = 6.0  # Kameras stehen aufrecht: Gewicht einer Ebene, deren "oben" im Bild so weit zur Seite kippt, sinkt auf 61 %
AREA_MIN = 0.02  # Fläche einer Ebene mindestens [Bild]
EDGE_MIN = 0.04  # Kanten ab dieser Länge [längere Bildseite]
EDGE_TOL = 0.02  # Kante liegt auf dem Tisch: Punkte daneben höchstens so weit von der Ebene [Kameraabstand]
EDGE_SIGMA = 2.5  # Glättung der Richtungen [Grad]
AXIS_MIN = 0.3  # Anteil der Kanten [Länge], die entlang der gefundenen Tischachsen liegen müssen (zufällige Richtungen: 0,13)
AXIS_MIN_LENGTH = 0.1  # … und ihre Gesamtlänge je Bild mindestens [Kameraabstand]
BODY_PROMPTS = ["person", "human arm", "sleeve"]  # wo die Person sitzt: Arm und Oberkörper im Bild (YOLOE)
BODY_FRAMES = 6  # Bilder je Kamera dafür
BODY_SCORE = 0.2
BODY_LENGTH = 0.4  # ab diesem Abstand Körper – Hand [m] zählt die Richtung voll (nur ein Stück Unterarm im Bild: weniger)


def geometry_available() -> bool:
    try:
        import moge  # noqa: F401

        return True
    except ImportError:
        return False


@dataclass
class CameraEstimate:
    fx: float
    fy: float
    cx: float
    cy: float
    normal: list  # Tisch-"oben" im Kameraframe (Einheitsvektor)
    height: float  # Abstand Kamera – Tischebene [m]
    R: list  # 3×3 Drehung Kamera → Tisch (p_tisch = R @ p_kamera)
    pitch_deg: float  # Neigung der Blickrichtung gegen die Tischebene (90 = senkrecht von oben)
    roll_deg: float
    fov_deg: float  # Bildwinkel entlang der längeren Bildseite
    frames: list  # verwendete Zeitpunkte [s]
    inlier_ratio: float
    content: list | None = None  # Bildinhalt ohne schwarze Balken (x0, y0, x1, y1) [px]; None = ganzes Bild
    plausible: bool = True  # aufrechte Kamera über dem Tisch (plausible_normal); False = nur mangels Alternative
    axis: list | None = None  # Tischkanten: [Drehung gegenüber dem Unterarm [Grad], Anteil passender Kanten]; None = nur Unterarm

    @property
    def K(self) -> Intrinsics:
        return Intrinsics(self.fx, self.fy, self.cx, self.cy)

    @property
    def rotation(self) -> np.ndarray:
        return np.asarray(self.R, float)

    def to_dict(self) -> dict:
        return asdict(self)


class GeometryEstimator:
    def __init__(self, model: str = DEFAULT_GEOMETRY_MODEL, device: str = "auto"):
        import torch
        from moge.model import import_model_class_by_version

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        cls = import_model_class_by_version("v2")
        try:  # zuerst nur lokal – sonst fragt hf_hub_download bei jedem Laden am Hub nach einer neueren Version
            net = cls.from_pretrained(model, cache_dir=str(MODEL_DIR / "moge"), local_files_only=True)
        except Exception:  # noch nicht geladen (setup_assets.py): einmal herunterladen
            net = cls.from_pretrained(model, cache_dir=str(MODEL_DIR / "moge"))
        self.model = net.to(device).eval()

    def infer(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Punktwolke (H', W', 3) [m], Gültigkeitsmaske (H', W') und Intrinsik in Pixeln des *Eingabebilds*."""
        import torch

        H, W = rgb.shape[:2]
        s = min(1.0, INFER_WIDTH / W)
        small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
        x = torch.tensor(small / 255.0, dtype=torch.float32, device=self.device).permute(2, 0, 1)
        with torch.no_grad():
            out = self.model.infer(x, num_tokens=1200)
        pts = out["points"].float().cpu().numpy()
        mask = out["mask"].cpu().numpy().astype(bool) & np.isfinite(pts).all(-1)
        k = out["intrinsics"].float().cpu().numpy()  # normiert (fx/W, fy/H, cx/W, cy/H)
        K = np.array([[k[0, 0] * W, 0, k[0, 2] * W], [0, k[1, 1] * H, k[1, 2] * H], [0, 0, 1]])
        return pts, mask, K


# ---------------------------------------------------------------------------------------------- Ebene
def fit_plane(points: np.ndarray, iters: int = 300, tol: float = 0.01, seed: int = 0, accept=None) -> tuple[np.ndarray, float, float]:
    """RANSAC-Ebene n·x + c = 0 (|n| = 1, Kamera auf der positiven Seite: c > 0). Gibt (n, c, Inlier-Anteil). accept: nur Ebenen, deren
    Normale diese Prüfung besteht (gibt es keine, ohne die Prüfung)."""
    rng = np.random.default_rng(seed)
    P = np.asarray(points, float)
    Q = P if len(P) <= 15000 else P[rng.choice(len(P), 15000, replace=False)]
    a, b, d = Q[rng.integers(0, len(Q), (3, iters))]
    N = np.cross(b - a, d - a)
    length = np.linalg.norm(N, axis=1)
    keep = length > 1e-9
    N, a = N[keep] / length[keep, None], a[keep]
    C = -(N * a).sum(1)
    N, C = N * np.where(C < 0, -1, 1)[:, None], np.abs(C)
    if accept is not None and (ok := np.array([accept(n) for n in N], bool)).any():
        N, C = N[ok], C[ok]
    k = int((np.abs(Q @ N.T + C) < tol).sum(0).argmax())
    best = np.abs(P @ N[k] + C[k]) < tol
    centroid = P[best].mean(0)
    n = np.linalg.eigh(np.cov((P[best] - centroid).T))[1][:, 0]
    c = -float(n @ centroid)
    if c < 0:  # Normale zur Kamera hin ausrichten
        n, c = -n, -c
    return n, c, float(best.mean())


def consensus(normals: list, weights: list) -> tuple[np.ndarray, np.ndarray]:
    """Lage, auf die sich die meisten Ebenen einigen (gewichtet mit ihrem Inlier-Anteil): (Normale, welche dazugehören)."""
    N, w = np.asarray(normals, float), np.asarray(weights, float)
    near = N @ N.T > np.cos(np.radians(AGREE_DEG))
    m = near[int((near * w).sum(1).argmax())]
    n = (N[m] * w[m, None]).sum(0)
    return n / np.linalg.norm(n), m


# ---------------------------------------------------------------------------------------------- Tischkanten
def table_basis(normal) -> tuple[np.ndarray, np.ndarray]:
    """Feste Richtungen auf dem Tisch: u nach rechts im Bild, v = n × u."""
    n = np.asarray(normal, float)
    u = np.cross([0.0, 0.0, 1.0], n)
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-3 else np.array([1.0, 0.0, 0.0])
    u = u if u[0] >= 0 else -u
    return u, np.cross(n, u)


def table_edges(rgb: np.ndarray, pts: np.ndarray, valid: np.ndarray, K: np.ndarray, normal, c: float) -> np.ndarray:
    """Gerade Kanten, die auf der Tischebene n·x + c = 0 liegen: (N, 2) Richtung [rad] in table_basis und Länge [Kameraabstand]. rgb so groß wie
    pts, K in Pixeln von rgb. Ob eine Kante auf dem Tisch liegt, entscheiden die Punkte daneben – auf ihr selbst ist die Tiefe verwischt."""
    n, (u, v) = np.asarray(normal, float), table_basis(normal)
    h, w = valid.shape
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))[0]
    out = []
    on = valid & (np.abs(pts @ n + c) < EDGE_TOL * c)
    for x1, y1, x2, y2 in [] if lines is None else lines.reshape(-1, 4):
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < EDGE_MIN * max(h, w):
            continue
        s = np.linspace(0, 1, 12)
        side = np.array([-(y2 - y1), x2 - x1]) / length * 3.0
        X, Y = x1 + (x2 - x1) * s, y1 + (y2 - y1) * s
        if not any(on[np.clip((Y + g * side[1]).round().astype(int), 0, h - 1), np.clip((X + g * side[0]).round().astype(int), 0, w - 1)].mean() > 0.6
                   for g in (1, -1)):  # fmt: skip
            continue
        rays = np.array([[(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], 1.0] for x, y in ((x1, y1), (x2, y2))])
        down = rays @ n
        if (down > -0.03).any():
            continue
        e = np.diff(rays * (-1.0 / down)[:, None], axis=0)[0]  # Abstand Kamera – Tisch = 1
        out.append((np.arctan2(e @ v, e @ u), min(float(np.linalg.norm(e)), 1.0)))
    return np.array(out, float).reshape(-1, 2)


def table_axis(edges: np.ndarray) -> tuple[float, float]:
    """(Richtung der Tischachsen [rad], modulo 90°; Anteil der Kantenlänge, der dazu passt): die Richtung, entlang der oder quer zu der
    die meisten Kanten laufen."""
    ang, length = edges.T
    grid = np.radians(np.arange(0, 90, 1.0))
    quarter = lambda d: (d + np.pi / 4) % (np.pi / 2) - np.pi / 4  # noqa: E731
    d = quarter(ang[:, None] - grid)
    k = int((length[:, None] * np.exp(-0.5 * (d / np.radians(EDGE_SIGMA)) ** 2)).sum(0).argmax())
    m = np.abs(d[:, k]) < np.radians(2.5 * EDGE_SIGMA)
    return float(grid[k] + np.average(d[m, k], weights=length[m])), float(length[m].sum() / length.sum())


def align_forward(normal, forward, axis: float) -> tuple[np.ndarray, float]:
    """Richtung der Tischachse, die `forward` am nächsten kommt, und die Drehung dorthin [Grad, höchstens 45]."""
    u, v = table_basis(normal)
    a = np.arctan2(forward @ v, forward @ u)
    d = (axis - a + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return np.cos(a + d) * u + np.sin(a + d) * v, float(np.degrees(d))


def table_rotation(normal: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """Drehung Kamera → Tisch aus Tisch-"oben" und einer Vorwärtsrichtung (beide im Kameraframe)."""
    z = normal / np.linalg.norm(normal)
    x = forward - (forward @ z) * z
    if np.linalg.norm(x) < 1e-6:  # Vorwärtsrichtung senkrecht zum Tisch → Bild-unten als Ersatz
        x = np.array([0.0, 1.0, 0.0]) - z[1] * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])


def content_box(frames: list[np.ndarray], level: float = BAR_LEVEL, min_frac: float = BAR_MIN) -> tuple[int, int, int, int]:
    """Bildinhalt ohne schwarze Balken (eingeblendete Hochkant-/Breitbild-Aufnahme): (x0, y0, x1, y1) [px].
    Eine Spalte/Zeile gilt als Balken, wenn sie im Median der Bilder dunkel ist (95-%-Perzentil < level) – ein
    einzelnes Bild am Schnittrand ändert nichts."""
    H, W = frames[0].shape[:2]
    cols, rows = [], []
    for rgb in frames:
        g = rgb.mean(axis=2) if rgb.ndim == 3 else rgb.astype(float)
        cols.append(np.percentile(g, 95, axis=0))
        rows.append(np.percentile(g, 95, axis=1))
    dark_c, dark_r = np.median(cols, axis=0) < level, np.median(rows, axis=0) < level

    def span(dark: np.ndarray) -> tuple[int, int]:
        """Längster zusammenhängender heller Bereich (schmale helle Streifen am Rand – Schnittartefakte – zählen nicht;
        dunkle Lücken unter 2 % der Länge innerhalb des Bildinhalts werden überbrückt)."""
        lit = np.flatnonzero(~dark)
        if len(lit) == 0:
            return 0, len(dark)
        breaks = np.flatnonzero(np.diff(lit) > max(2, int(0.02 * len(dark))))
        starts = np.r_[lit[0], lit[breaks + 1]]
        ends = np.r_[lit[breaks], lit[-1]] + 1
        k = int(np.argmax(ends - starts))
        a, b = int(starts[k]), int(ends[k])
        if a < min_frac * len(dark) and len(dark) - b < min_frac * len(dark):
            return 0, len(dark)  # nur ein dunkler Rand, kein Balken
        return a, b

    (x0, x1), (y0, y1) = span(dark_c), span(dark_r)
    return x0, y0, x1, y1


def _hand_free(shape, hands, W: int, H: int, content) -> np.ndarray:
    """Wo weder Hand noch Arm ist (Maske in der Größe der Punktwolke). hands: Landmarks je erkannter Hand."""
    x0, y0, x1, y1 = content
    free = np.ones(shape, bool)
    for lm in hands:
        arm = hand_arm_mask(lm, W, H)[y0:y1, x0:x1]
        free &= cv2.resize(arm, shape[::-1], interpolation=cv2.INTER_NEAREST) == 0
    return free


def _regions(box, shape, content) -> list[np.ndarray]:
    """Wo der Tisch gesucht wird: Ring um das ruhende Objekt und alles von der Objekthöhe abwärts (ohne das Objekt); ohne Objekt das ganze
    Bild und seine untere Hälfte."""
    (h, w), (x0, y0, x1, y1) = shape, content
    if box is None:
        low = np.zeros(shape, bool)
        low[h // 2 :] = True
        return [np.ones(shape, bool), low]
    x, y, bw, bh = box
    x, y, size = x - x0, y - y0, np.sqrt(bw * bh)
    sx, sy = w / (x1 - x0), h / (y1 - y0)

    def rect(a, b, c, d):
        m = np.zeros(shape, bool)
        m[int(np.clip(b * sy, 0, h)) : int(np.clip(d * sy, 0, h)), int(np.clip(a * sx, 0, w)) : int(np.clip(c * sx, 0, w))] = True
        return m

    obj = rect(x - 0.15 * size, y - 0.15 * size, x + bw + 0.15 * size, y + bh + 0.15 * size)
    ring = rect(x - 1.5 * size, y - 1.5 * size, x + bw + 1.5 * size, y + bh + 1.5 * size)
    return [ring & ~obj, rect(0, y + 0.3 * bh, x1 - x0, y1 - y0) & ~obj]


def planes_from_image(estimator: GeometryEstimator, rgb: np.ndarray, box, hands=(), content: tuple[int, int, int, int] | None = None):
    """Mögliche Tischebenen eines Bildes: ([(Normale, Abstand c, Inlier-Anteil, Fläche)], Ansicht {rgb, pts, valid, K, Kc} für die Kanten).
    content = Bildinhalt ohne Balken (x0, y0, x1, y1); nur er geht an MoGe. Box und Landmarks in Vollbild-Koordinaten. K gilt für das Vollbild,
    Kc für die Punktwolke."""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = content = content if content is not None else (0, 0, W, H)
    pts, valid, K = estimator.infer(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
    h, w = valid.shape
    Kc = np.diag([w / (x1 - x0), h / (y1 - y0), 1.0]) @ K
    K = K.copy()
    K[0, 2] += x0  # Hauptpunkt zurück ins Vollbild
    K[1, 2] += y0
    valid = valid & _hand_free((h, w), hands, W, H, content)
    small = cv2.resize(rgb[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_AREA)
    seen = {"rgb": small, "pts": pts, "valid": valid, "K": K, "Kc": Kc}
    tol = PLANE_TOL * float(np.median(pts[valid][:, 2])) if valid.any() else PLANE_TOL
    fits = []
    for r in _regions(box, (h, w), content):
        if (r & valid).sum() >= max(200, AREA_MIN * h * w):
            fits.append((*fit_plane(pts[r & valid], tol=tol, accept=plausible_normal), r & valid))
    return fits, seen


def plane_from_image(estimator: GeometryEstimator, rgb: np.ndarray, box, hand_lm: np.ndarray | None = None,
                     content: tuple[int, int, int, int] | None = None):  # fmt: skip
    """Tischebene aus einem Bild: (Normale, Abstand c, Inlier-Anteil, Intrinsik 3×3 im Vollbild) oder None."""
    fits, seen = planes_from_image(estimator, rgb, box, [] if hand_lm is None else [hand_lm], content)
    return None if not fits else (*max(fits, key=lambda f: f[2])[:3], seen["K"])


def pitch_roll(normal: np.ndarray) -> tuple[float, float]:
    """Neigung der Blickrichtung gegen die Tischebene (90 = senkrecht von oben) und Rollwinkel [Grad]."""
    n = np.asarray(normal, float)
    pitch = float(np.degrees(np.arcsin(np.clip(-n[2], -1, 1))))
    roll = float(np.degrees(np.arctan2(n[0], -n[1]))) if np.hypot(n[0], n[1]) > 0.05 else 0.0
    return pitch, roll


def upright(normal) -> float:
    """Wie gut passt die Ebene zu einer aufrecht stehenden Kamera (1 = kein seitliches Kippen)?"""
    return float(np.exp(-0.5 * (np.degrees(np.arcsin(np.clip(normal[0], -1, 1))) / LEAN_DEG) ** 2))


def plausible_normal(normal) -> bool:
    """Passt die Tischnormale zu einer aufrechten Kamera über dem Tisch? (Tisch-"oben" im Bild nach oben, Rollwinkel
    höchstens MAX_ROLL_DEG – bei fast senkrechtem Blick ist der Rollwinkel unbestimmt und zählt nicht.)"""
    n = np.asarray(normal, float)
    if n[1] > UP_MAX_Y or n[2] > 0:  # (n[2] > 0: Kamera schaut nach oben)
        return False
    _, roll = pitch_roll(n)
    return not (np.hypot(n[0], n[1]) > 0.2 and abs(roll) > MAX_ROLL_DEG)


# ---------------------------------------------------------------------------------------------- Hauptfunktion
def _rest_times(obj, hand: HandTrack, n_frames: int, frame_range=None) -> list[tuple[float, np.ndarray]]:
    """Zeitpunkte, an denen das Objekt ruht und frei sichtbar ist (Hand nicht daran) – je mit Objektbox."""
    out = []
    if obj is None:
        return out
    state = obj.state if obj.state is not None else np.zeros(len(obj), int)
    pts = hand.image_lm[:, :, :2] * [hand.width, hand.height]
    ok = []
    a, b = frame_range if frame_range is not None else (0, len(obj))
    measured = obj.detected if obj.meta.get("rest_box_measured_only") and obj.detected is not None else None
    for i in range(a, b):
        if state[i] < 0 or (measured is not None and not measured[i]):
            continue  # (greifzentriert: Box in dieser Einstellung nicht gemessen – andere Kamera)
        x, y, w, h = obj.boxes[i]
        if hand.valid[i]:
            m = 0.3 * max(w, h)
            inside = (pts[i, :, 0] > x - m) & (pts[i, :, 0] < x + w + m) & (pts[i, :, 1] > y - m) & (pts[i, :, 1] < y + h + m)
            if inside.any():
                continue
        ok.append(i)
    if not ok:
        return out
    for i in np.array(ok)[np.linspace(0, len(ok) - 1, min(n_frames, len(ok))).astype(int)]:
        out.append((float(obj.t[i]), obj.boxes[i].copy()))
    return out


def _hands_at(hand: HandTrack, i: int) -> list[np.ndarray]:
    out = [hand.image_lm[i]] if hand.valid[i] else []
    return out + ([hand.alt_image_lm[i]] if hand.alt_valid is not None and hand.alt_valid[i] else [])


def _other(hand: HandTrack) -> HandTrack | None:
    """Die andere Hand als eigene Spur."""
    return None if hand.alt_valid is None else replace(hand, valid=hand.alt_valid, image_lm=hand.alt_image_lm, world_lm=hand.alt_world_lm)


def hand_direction(lifted: list, ranges, basis) -> np.ndarray:
    """Mittlere Richtung Handgelenk → Mittelfinger-Grundgelenk beider Hände auf dem Tisch, in der Basis (u, v); Länge ≤ 1 = Einigkeit."""
    d = np.concatenate([t.landmarks_cam[a:b, MIDDLE_MCP] - t.landmarks_cam[a:b, WRIST] for t in lifted for a, b in ranges])
    d = d[np.isfinite(d).all(1)] @ np.stack(basis, 1)
    d = d[np.linalg.norm(d, axis=1) > 1e-6]
    return (d / np.linalg.norm(d, axis=1, keepdims=True)).mean(0) if len(d) else np.zeros(2)


def body_direction(estimator, detector, video, hand: HandTrack, lifted: list, ranges, content, basis) -> np.ndarray:
    """Richtung vom Körper (was von Arm und Oberkörper zu sehen ist) zur Hand auf dem Tisch, in der Basis (u, v); Länge ≤ 1 = Verlässlichkeit. In 3D
    aus der MoGe-Punktwolke: Im Bild ist bei flacher Kamera nicht zu unterscheiden, ob der Arm hoch oder weit hinten ist. detector: YOLOE mit
    BODY_PROMPTS."""
    seen = hand.valid | (hand.alt_valid if hand.alt_valid is not None else False)
    idx = np.concatenate([a + np.flatnonzero(seen[a:b]) for a, b in ranges])
    x0, y0, x1, y1 = content
    out = []
    for i in idx[np.linspace(0, len(idx) - 1, BODY_FRAMES + 2).astype(int)[1:-1]] if len(idx) else []:
        rgb = _read_frame(video, float(hand.t[i]))
        if rgb is None:
            continue
        H, W = rgb.shape[:2]
        parts = []
        for d in detector.detect(rgb):
            if d.polygon is not None and d.score >= BODY_SCORE:
                m = np.zeros((H, W), np.uint8)
                cv2.fillPoly(m, [d.polygon.astype(int)], 1)
                parts.append(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
        if not parts:
            continue
        pts, valid, _ = estimator.infer(np.ascontiguousarray(rgb[y0:y1, x0:x1]))

        def points(m, pts=pts, valid=valid):
            small = cv2.resize(m[y0:y1, x0:x1].astype(np.uint8), valid.shape[::-1], interpolation=cv2.INTER_NEAREST)
            return pts[valid & (small > 0)]

        hands = [(lm[:, :2] * [W, H], t.landmarks_cam[i]) for t, lm in zip(lifted, [hand.image_lm[i], *([] if len(lifted) < 2 else [hand.alt_image_lm[i]])])
                 if np.isfinite(t.landmarks_cam[i]).all()]  # fmt: skip
        hulls, sizes = [], [float(np.linalg.norm(lm[MIDDLE_MCP] - lm[WRIST])) for lm, _ in hands]
        rest = np.ones((H, W), np.uint8)  # ohne die Hände selbst
        for (lm, _), size in zip(hands, sizes):
            hull = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(hull, cv2.convexHull(lm.astype(np.float32)).astype(int), 1)
            hulls.append(hull)
            rest &= 1 - cv2.dilate(hull, np.ones((2 * int(0.25 * size) + 1,) * 2, np.uint8))
        for (lm, cam), hull, size in zip(hands, hulls, sizes):
            x, y = np.clip(lm[WRIST], 0, [W - 1, H - 1]).astype(int)
            s = int(max(4, 0.3 * size))
            wrist = (slice(max(0, y - s), y + s), slice(max(0, x - s), x + s))
            mine = [m for m in parts if m[wrist].mean() > 0.3]  # nur was mit dieser Hand zusammenhängt
            if not mine:
                continue
            labels = cv2.connectedComponents(np.maximum.reduce(mine))[1]
            at = labels[wrist][labels[wrist] > 0]
            palm, body = points(hull), points((labels == np.bincount(at).argmax()) & (rest > 0))
            if len(palm) >= 20 and len(body) >= 200:
                palm = np.median(palm, 0)
                d = (palm - np.median(body, 0)) * float(cam[:, 2].mean() / palm[2])  # Maßstab aus der Handgröße
                d = np.array([d @ basis[0], d @ basis[1]])
                out.append(d / max(float(np.linalg.norm(d)), BODY_LENGTH))
    return np.mean(out, 0) * min(1.0, len(out) / 4) if out else np.zeros(2)


def face_person(cam: CameraEstimate, video, hand: HandTrack, ranges, estimator: GeometryEstimator | None = None, detector=None) -> CameraEstimate:
    """Szene so drehen, dass x von der Person weg zeigt: wohin die Hände zeigen und (mit YOLOE-Erkenner, BODY_PROMPTS) wo ihr Körper ist, über alle
    Einstellungen dieser Kamera (ranges). Die Tischachsen aus den Kanten bleiben – nur um Vielfache von 90° wird gedreht; ohne sie frei."""
    basis = (cam.rotation[0], cam.rotation[1])
    lifted = [lift_track(t, cam.K) for t in (hand, _other(hand)) if t is not None]
    toward = hand_direction(lifted, ranges, basis)
    if detector is not None and estimator is not None:
        content = tuple(cam.content) if cam.content else (0, 0, hand.width, hand.height)
        toward = toward + body_direction(estimator, detector, video, hand, lifted, ranges, content, basis)
    if np.linalg.norm(toward) < 1e-6:
        return cam
    a = float(np.degrees(np.arctan2(toward[1], toward[0])))
    turn = 90.0 * round(a / 90) if cam.axis is not None else a
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) @ cam.rotation
    return replace(cam, R=R.tolist(), axis=None if cam.axis is None else [turn - a, cam.axis[1]])


def _table_distance(P: np.ndarray, n: np.ndarray, start: float) -> float:
    """Abstand Kamera – Tisch bei gegebener Lage: wo entlang n die meisten Punkte liegen, in der Nähe von start."""
    q = -(P @ n)
    q = q[np.abs(q - start) < 0.15 * start]
    if len(q) < 50:
        return start
    hist, edges = np.histogram(q, bins=60)
    k = int(np.convolve(hist, np.ones(3), "same").argmax())
    return float(np.median(q[(q >= edges[max(k - 1, 0)]) & (q <= edges[min(k + 2, 60)])]))


def estimate_camera(
    video, hand: HandTrack, obj=None, estimator: GeometryEstimator | None = None, n_frames: int = N_FRAMES, frame_range=None
) -> CameraEstimate | None:
    """Kamerageometrie für eine Einstellung (feste Kamera; frame_range = Indexbereich auf hand.t, sonst ganzer Clip).
    Ohne frei sichtbares, ruhendes Objekt wird die dominante Ebene im ganzen Bild verwendet. Auf welcher Seite die Person sitzt, sagen hier
    nur die Hände dieser Einstellung; genauer mit face_person."""
    estimator = estimator or GeometryEstimator()
    a, b = frame_range if frame_range is not None else (0, len(hand))
    samples = _rest_times(obj, hand, n_frames, (a, b))
    if not samples:
        idx = np.linspace(a, b - 1, min(n_frames, b - a)).astype(int) if b > a else []
        samples = [(float(hand.t[i]), None) for i in idx]
    if not samples:
        return None
    images = [(t, box, _read_frame(video, t)) for t, box in samples]
    images = [(t, box, rgb) for t, box, rgb in images if rgb is not None]
    if not images:
        return None
    # Balken aus Bildern im Inneren der Einstellung (nicht am Schnitt)
    inner = np.linspace(a + 0.15 * (b - a), b - 1 - 0.15 * (b - a), 5).astype(int) if b - a > 10 else []
    probe = [f for f in (_read_frame(video, float(hand.t[i])) for i in inner) if f is not None]
    content = content_box(probe or [rgb for _, _, rgb in images])
    fits, views = [], []  # Ebenen (Normale, Abstand, Inlier-Anteil, Fläche) und zu welchem Bild sie gehören
    for t, box, rgb in images:
        found, seen = planes_from_image(estimator, rgb, box, _hands_at(hand, int(np.argmin(np.abs(hand.t - t)))), content)
        if found:
            fits += [(*f, len(views)) for f in found]
            views.append({**seen, "t": t})
    if not fits:
        return None
    good = [f for f in fits if plausible_normal(f[0])] or fits
    n, agree = consensus([f[0] for f in good], [f[2] * upright(f[0]) for f in good])
    good = [f for f, m in zip(good, agree) if m]
    K = np.median([v["K"] for v in views], axis=0)
    intr = Intrinsics(float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))

    # Vorwärtsrichtung (von der Person weg): wohin die Hände zeigen …
    basis = table_basis(n)
    toward = hand_direction([lift_track(t, intr) for t in (hand, _other(hand)) if t is not None], [(a, b)], basis)
    forward = toward[0] * basis[0] + toward[1] * basis[1] if np.linalg.norm(toward) > 1e-6 else np.array([0.0, 1.0, 0.0])
    # … gerade gerückt auf die nächste Tischachse
    edges, heights, ratios = [], [], []
    for k, v in enumerate(views):
        mine = [f for f in good if f[4] == k]
        if mine:  # MoGe trifft den Maßstab je Bild anders: Tischabstand je Bild
            _, c, ratio, area, _ = max(mine, key=lambda f: f[2])
            ratios.append(ratio)
            heights.append(_table_distance(v["pts"][area], n, c))
            edges.append(table_edges(v["rgb"], v["pts"], v["valid"], v["Kc"], n, heights[-1]))
    axis, E = None, np.concatenate(edges)
    if len(E) and E[:, 1].sum() >= AXIS_MIN_LENGTH * len(edges):
        angle, share = table_axis(E)
        if share >= AXIS_MIN:
            forward, turned = align_forward(n, forward, angle)
            axis = [turned, share]
    R = table_rotation(n, forward)

    pitch, roll = pitch_roll(n)
    W_, H_ = content[2] - content[0], content[3] - content[1]  # Bildwinkel des Inhalts (ohne Balken)
    fov = float(np.degrees(2 * np.arctan(max(W_, H_) / 2 / (intr.fx if W_ >= H_ else intr.fy))))
    full = content == (0, 0, hand.width, hand.height)
    return CameraEstimate(intr.fx, intr.fy, intr.cx, intr.cy, n.tolist(), float(np.median(heights)), R.tolist(), pitch, roll, fov,
                          [s[0] for s in images], float(np.mean(ratios)), None if full else list(content),
                          plausible_normal(n), axis)  # fmt: skip
