"""Kamerageometrie automatisch schätzen: Bildwinkel, Tischebene (Neigung, Rollen, Kamerahöhe) und Ausrichtung.

Grundlage ist MoGe-2 (Microsoft, MIT-Lizenz): Aus einem einzelnen Bild entsteht eine metrische 3D-Punktwolke im
Kameraframe (OpenCV: x rechts, y unten, z Blickrichtung) samt Kamera-Intrinsik.

Ablauf:
1. Einige Frames wählen, in denen das Objekt ruht und die Hand nicht daran ist.
2. Tischebene: RANSAC-Ebene durch die Punkte in einem Ring um das ruhende Objekt (ohne Objekt, Hand und Arm).
   Normale = "oben", Abstand der Kamera zur Ebene = Kamerahöhe [m].
3. Drehung Kamera → Tisch: z = Normale, x = Richtung "von der Person weg" (Unterarm Handgelenk → Fingeransatz,
   auf die Tischebene projiziert), y = z × x. So steht die Person – wie bisher – beim Roboterfuß.

Eingeblendete Hochkant- oder Breitbild-Aufnahmen (schwarze Seiten- bzw. Ober-/Unterbalken, auf YouTube häufig) werden
erkannt; MoGe sieht nur den Bildinhalt, die Intrinsik wird auf das Vollbild zurückgerechnet (Hauptpunkt verschoben).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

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
def fit_plane(points: np.ndarray, iters: int = 300, tol: float = 0.01, seed: int = 0) -> tuple[np.ndarray, float, float]:
    """RANSAC-Ebene n·x + c = 0 (|n| = 1, Kamera auf der positiven Seite: c > 0). Gibt (n, c, Inlier-Anteil)."""
    rng = np.random.default_rng(seed)
    P = np.asarray(points, float)
    best, best_in = None, -1
    for _ in range(iters):
        a, b, d = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, d - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs(P @ n - a @ n) < tol
        if inl.sum() > best_in:
            best, best_in = inl, inl.sum()
    Q = P[best]
    centroid = Q.mean(0)
    n = np.linalg.svd(Q - centroid, full_matrices=False)[2][-1]
    c = -float(n @ centroid)
    if c < 0:  # Normale zur Kamera hin ausrichten
        n, c = -n, -c
    return n, c, float(best.mean())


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


def plane_from_image(estimator: GeometryEstimator, rgb: np.ndarray, box, hand_lm: np.ndarray | None = None,
                     content: tuple[int, int, int, int] | None = None):  # fmt: skip
    """Tischebene aus einem Bild: RANSAC durch die Punkte in einem Ring um die Objektbox (ohne Objekt, Hand, Arm).
    content = Bildinhalt ohne Balken (x0, y0, x1, y1); nur er geht an MoGe. Box und Landmarks in Vollbild-Koordinaten.
    Gibt (Normale, Abstand c, Inlier-Anteil, Intrinsik 3×3 im Vollbild) oder None."""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = content if content is not None else (0, 0, W, H)
    pts, valid, K = estimator.infer(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
    K = K.copy()
    K[0, 2] += x0  # Hauptpunkt zurück ins Vollbild
    K[1, 2] += y0
    h, w = pts.shape[:2]
    sx, sy = w / (x1 - x0), h / (y1 - y0)
    if box is None:  # kein ruhendes Objekt bekannt: dominante Ebene im ganzen Bild (ohne Hand/Arm)
        ring = np.full((h, w), 255, np.uint8)
    else:
        x, y, bw, bh = box
        x, y = x - x0, y - y0
        size = np.sqrt(bw * bh)
        ring = np.zeros((h, w), np.uint8)
        cv2.rectangle(ring, (int((x - 1.5 * size) * sx), int((y - 1.5 * size) * sy)),
                      (int((x + bw + 1.5 * size) * sx), int((y + bh + 1.5 * size) * sy)), 255, -1)  # fmt: skip
        cv2.rectangle(ring, (int((x - 0.15 * size) * sx), int((y - 0.15 * size) * sy)),
                      (int((x + bw + 0.15 * size) * sx), int((y + bh + 0.15 * size) * sy)), 0, -1)  # fmt: skip
    if hand_lm is not None:
        arm = hand_arm_mask(hand_lm, W, H)[y0:y1, x0:x1]
        ring[cv2.resize(arm, (w, h), interpolation=cv2.INTER_NEAREST) > 0] = 0
    sel = (ring > 0) & valid
    if sel.sum() < 200:
        return None
    n, c, r = fit_plane(pts[sel])
    return n, c, r, K


def pitch_roll(normal: np.ndarray) -> tuple[float, float]:
    """Neigung der Blickrichtung gegen die Tischebene (90 = senkrecht von oben) und Rollwinkel [Grad]."""
    n = np.asarray(normal, float)
    pitch = float(np.degrees(np.arcsin(np.clip(-n[2], -1, 1))))
    roll = float(np.degrees(np.arctan2(n[0], -n[1]))) if np.hypot(n[0], n[1]) > 0.05 else 0.0
    return pitch, roll


def plausible_normal(normal) -> bool:
    """Passt die Tischnormale zu einer aufrechten Kamera über dem Tisch? (Tisch-"oben" im Bild nach oben, Rollwinkel
    höchstens MAX_ROLL_DEG – bei fast senkrechtem Blick ist der Rollwinkel unbestimmt und zählt nicht.)"""
    n = np.asarray(normal, float)
    if n[1] > UP_MAX_Y:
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


def estimate_camera(
    video, hand: HandTrack, obj=None, estimator: GeometryEstimator | None = None, n_frames: int = 3, frame_range=None
) -> CameraEstimate | None:
    """Kamerageometrie für eine Einstellung (feste Kamera; frame_range = Indexbereich auf hand.t, sonst ganzer Clip).
    Ohne frei sichtbares, ruhendes Objekt wird die dominante Ebene im ganzen Bild verwendet."""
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
    fits = []  # (Normale, Abstand, Inlier-Anteil, K)
    for t, box, rgb in images:
        i = int(np.argmin(np.abs(hand.t - t)))
        res = plane_from_image(estimator, rgb, box, hand.image_lm[i] if hand.valid[i] else None, content)
        if res is not None:
            fits.append(res)
    good = [f for f in fits if plausible_normal(f[0])]
    if not good and any(box is not None for _, box, _ in images):
        # Ring um das Objekt lieferte keine plausible Tischebene (z. B. Objekt am Bildrand, Pullover dahinter):
        # dominante Ebene im ganzen Bild (ohne Hand/Arm) versuchen
        for t, _, rgb in images:
            i = int(np.argmin(np.abs(hand.t - t)))
            res = plane_from_image(estimator, rgb, None, hand.image_lm[i] if hand.valid[i] else None, content)
            if res is not None and plausible_normal(res[0]):
                good.append(res)
    plausible = bool(good)
    fits = good or fits  # ohne plausible Ebene: die unplausible behalten (verliert in der Gruppe, siehe Pipeline)
    if not fits:
        return None
    normals, heights, inl, Ks = (list(x) for x in zip(*fits))
    n = np.mean(normals, axis=0)
    n /= np.linalg.norm(n)
    height = float(np.median(heights))
    K = np.median(Ks, axis=0)
    intr = Intrinsics(float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))

    # Vorwärtsrichtung: Unterarm (Handgelenk → Mittelfinger-Grundgelenk) in 3D, gemittelt über die Einstellung
    lifted = lift_track(hand, intr)
    arm = lifted.landmarks_cam[a:b, MIDDLE_MCP] - lifted.landmarks_cam[a:b, WRIST]
    arm = arm[np.isfinite(arm).all(1)]
    forward = np.median(arm / np.linalg.norm(arm, axis=1, keepdims=True), axis=0) if len(arm) else np.array([0.0, 1.0, 0.0])
    R = table_rotation(n, forward)

    pitch, roll = pitch_roll(n)
    W_, H_ = content[2] - content[0], content[3] - content[1]  # Bildwinkel des Inhalts (ohne Balken)
    fov = float(np.degrees(2 * np.arctan(max(W_, H_) / 2 / (intr.fx if W_ >= H_ else intr.fy))))
    full = content == (0, 0, hand.width, hand.height)
    return CameraEstimate(intr.fx, intr.fy, intr.cx, intr.cy, n.tolist(), height, R.tolist(), pitch, roll, fov,
                          [s[0] for s in images], float(np.mean(inl)), None if full else list(content),
                          plausible and plausible_normal(n))  # fmt: skip
