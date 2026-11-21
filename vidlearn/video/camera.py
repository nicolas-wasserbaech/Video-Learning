"""Kamerageometrie automatisch schätzen: Bildwinkel, Tischebene (Neigung, Rollen, Kamerahöhe) und Ausrichtung.

Grundlage ist MoGe-2 (Microsoft, MIT-Lizenz): Aus einem einzelnen Bild entsteht eine metrische 3D-Punktwolke im
Kameraframe (OpenCV: x rechts, y unten, z Blickrichtung) samt Kamera-Intrinsik.

Ablauf:
1. Einige Frames wählen, in denen das Objekt ruht und die Hand nicht daran ist.
2. Tischebene: RANSAC-Ebene durch die Punkte in einem Ring um das ruhende Objekt (ohne Objekt, Hand und Arm).
   Normale = "oben", Abstand der Kamera zur Ebene = Kamerahöhe [m].
3. Drehung Kamera → Tisch: z = Normale, x = Richtung "von der Person weg" (Unterarm Handgelenk → Fingeransatz,
   auf die Tischebene projiziert), y = z × x. So steht die Person – wie bisher – beim Roboterfuß.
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
        self.model = (
            import_model_class_by_version("v2")
            .from_pretrained(model, cache_dir=str(MODEL_DIR / "moge"))
            .to(device)
            .eval()
        )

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


def plane_from_image(estimator: GeometryEstimator, rgb: np.ndarray, box, hand_lm: np.ndarray | None = None):
    """Tischebene aus einem Bild: RANSAC durch die Punkte in einem Ring um die Objektbox (ohne Objekt, Hand, Arm).
    Gibt (Normale, Abstand c, Inlier-Anteil, Intrinsik 3×3) oder None."""
    pts, valid, K = estimator.infer(rgb)
    H, W = rgb.shape[:2]
    h, w = pts.shape[:2]
    sx, sy = w / W, h / H
    if box is None:  # kein ruhendes Objekt bekannt: dominante Ebene im ganzen Bild (ohne Hand/Arm)
        ring = np.full((h, w), 255, np.uint8)
    else:
        x, y, bw, bh = box
        size = np.sqrt(bw * bh)
        ring = np.zeros((h, w), np.uint8)
        cv2.rectangle(ring, (int((x - 1.5 * size) * sx), int((y - 1.5 * size) * sy)),
                      (int((x + bw + 1.5 * size) * sx), int((y + bh + 1.5 * size) * sy)), 255, -1)  # fmt: skip
        cv2.rectangle(ring, (int((x - 0.15 * size) * sx), int((y - 0.15 * size) * sy)),
                      (int((x + bw + 0.15 * size) * sx), int((y + bh + 0.15 * size) * sy)), 0, -1)  # fmt: skip
    if hand_lm is not None:
        ring[cv2.resize(hand_arm_mask(hand_lm, W, H), (w, h), interpolation=cv2.INTER_NEAREST) > 0] = 0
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
    for i in range(a, b):
        if state[i] < 0:
            continue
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
    normals, heights, inl, Ks = [], [], [], []
    for t, box in samples:
        rgb = _read_frame(video, t)
        if rgb is None:
            continue
        i = int(np.argmin(np.abs(hand.t - t)))
        res = plane_from_image(estimator, rgb, box, hand.image_lm[i] if hand.valid[i] else None)
        if res is None:
            continue
        n, c, r, K = res
        normals.append(n)
        heights.append(c)
        inl.append(r)
        Ks.append(K)
    if not normals:
        return None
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
    W_, H_ = hand.width, hand.height
    fov = float(np.degrees(2 * np.arctan(max(W_, H_) / 2 / (intr.fx if W_ >= H_ else intr.fy))))
    return CameraEstimate(intr.fx, intr.fy, intr.cx, intr.cy, n.tolist(), height, R.tolist(), pitch, roll, fov,
                          [s[0] for s in samples], float(np.mean(inl)))  # fmt: skip
