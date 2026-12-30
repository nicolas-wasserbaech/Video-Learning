"""Geometrie: Hand-Landmarks (2D + metrisch 3D) → 3D-Positionen im Kamera- und Tischframe.

Kameraframe (OpenCV): x rechts, y unten, z in Blickrichtung.
Tischframe (wie Roboterframe ausgerichtet, Ursprung noch frei): z oben, x zeigt zur Kamera,
y nach links aus Sicht der Person (= im Bild nach rechts). Die Kamera steht also gegenüber der Person,
wie die Sim-Kamera "front".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vidlearn.video.hands import INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP, THUMB_TIP, WRIST, HandTrack

# Starre Strecken der Handfläche einer erwachsenen Hand [m]: Handgelenk bzw. Fingergrundgelenke
PALM = {(WRIST, MIDDLE_MCP): 0.095, (WRIST, INDEX_MCP): 0.095, (WRIST, PINKY_MCP): 0.085, (INDEX_MCP, PINKY_MCP): 0.065}


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fov(cls, width: int, height: int, fov_deg: float) -> "Intrinsics":
        """fov_deg: Bildwinkel entlang der *längeren* Bildseite (Smartphone-Hauptkamera ≈ 65–70°)."""
        f = (max(width, height) / 2) / np.tan(np.radians(fov_deg) / 2)
        return cls(f, f, width / 2, height / 2)

    def project(self, p_cam: np.ndarray) -> np.ndarray:
        p = np.asarray(p_cam, float)
        return np.stack([self.fx * p[..., 0] / p[..., 2] + self.cx, self.fy * p[..., 1] / p[..., 2] + self.cy], -1)


def solve_translation(uv: np.ndarray, world_lm: np.ndarray, K: Intrinsics) -> np.ndarray:
    """Kameraposition T der Hand, sodass Projektion(world_lm + T) ≈ uv (Pixel).

    Die MediaPipe-Weltlandmarks sind bereits wie die Kamera ausgerichtet, daher genügt eine Translation.
    Linearisiert: f·(X+Tx) − (u−cx)·(Z+Tz) = 0 (analog für y) → lineares Ausgleichsproblem mit 42 Gleichungen.
    """
    du = uv[:, 0] - K.cx
    dv = uv[:, 1] - K.cy
    X, Y, Z = world_lm[:, 0], world_lm[:, 1], world_lm[:, 2]
    n = len(uv)
    A = np.zeros((2 * n, 3))
    b = np.zeros(2 * n)
    A[:n, 0], A[:n, 2], b[:n] = K.fx, -du, du * Z - K.fx * X
    A[n:, 1], A[n:, 2], b[n:] = K.fy, -dv, dv * Z - K.fy * Y
    T, *_ = np.linalg.lstsq(A, b, rcond=None)
    return T


def cam_to_table_rotation(pitch_deg: float, mirror: bool = False) -> np.ndarray:
    """Rotation Kameraframe → Tischframe für eine Kamera gegenüber der Person, um `pitch_deg` nach unten geneigt."""
    s, c = np.sin(np.radians(pitch_deg)), np.cos(np.radians(pitch_deg))
    R = np.column_stack([[0.0, 1.0, 0.0], [s, 0.0, -c], [-c, 0.0, -s]])  # Spalten: x_cam, y_cam, z_cam im Tischframe
    if mirror:  # gespiegeltes Video (Selfie-Modus): Bild-x umkehren
        R = R @ np.diag([-1.0, 1.0, 1.0])
    return R


@dataclass
class LiftedHand:
    """Pro Frame (nur gültige Frames sinnvoll; ungültige sind NaN)."""

    t: np.ndarray  # (N,)
    valid: np.ndarray  # (N,)
    landmarks_cam: np.ndarray  # (N, 21, 3) im Kameraframe [m]
    grasp_cam: np.ndarray  # (N, 3) Greifpunkt (Mitte Daumen-/Zeigefingerspitze) im Kameraframe
    aperture: np.ndarray  # (N,) Abstand Daumen-/Zeigefingerspitze [m]
    palm_dir_cam: np.ndarray  # (N, 3) Richtung Zeigefinger-Grundgelenk → Kleinfinger-Grundgelenk


def palm_depth(track: HandTrack, K: Intrinsics) -> np.ndarray:
    """Abstand der Hand von der Kamera je Bild [m] aus den Bildstrecken der Handfläche und echten Handmaßen (PALM). MediaPipes metrische 3D-Hand
    ist bei Griffen von oben stark gestaucht (Handbreite 2–4 statt 6,5 cm): Damit stand die Hand 27–31 statt 45–60 cm vor der Kamera, und ein
    Zauberwürfel (5,7 cm) maß auf dem Tisch 3,5 statt 5,9 cm. Verkürzte Strecken machen die Hand nur scheinbar kleiner → es zählt die größte."""
    px = track.image_lm[:, :, :2].astype(float) * [track.width, track.height]
    size = np.max([np.linalg.norm(px[:, a] - px[:, b], axis=1) / m for (a, b), m in PALM.items()], axis=0)
    return np.where(track.valid, 0.5 * (K.fx + K.fy) / np.maximum(size, 1e-6), np.nan)


def grasp_points(track: HandTrack, K: Intrinsics) -> np.ndarray:
    """Greifpunkt (Mitte Daumen-/Zeigefingerspitze) je Bild im Kameraframe [m]: auf seinem Sehstrahl in der Entfernung der Handfläche; wie weit
    die Fingerspitzen vor oder hinter ihr liegen, sagt MediaPipes 3D-Hand."""
    w = track.world_lm[:, :, 2].astype(float)
    z = palm_depth(track, K) + w[:, [THUMB_TIP, INDEX_TIP]].mean(axis=1) - w[:, [WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP]].mean(axis=1)
    uv = track.image_lm[:, [THUMB_TIP, INDEX_TIP], :2].astype(float).mean(axis=1) * [track.width, track.height]
    return np.column_stack([(uv[:, 0] - K.cx) / K.fx * z, (uv[:, 1] - K.cy) / K.fy * z, z])


def lift_track(track: HandTrack, K: Intrinsics, palm: bool = False) -> LiftedHand:
    """palm: Entfernung aus der Handfläche (palm_depth) statt aus MediaPipes 3D-Hand; der Greifpunkt liegt auf seinem Sehstrahl."""
    n = len(track)
    lm_cam = np.full((n, 21, 3), np.nan)
    for i in np.flatnonzero(track.valid):
        uv = track.image_lm[i, :, :2] * np.array([track.width, track.height])
        T = solve_translation(uv, track.world_lm[i].astype(float), K)
        lm_cam[i] = track.world_lm[i] + T
    grasp = 0.5 * (lm_cam[:, THUMB_TIP] + lm_cam[:, INDEX_TIP])
    if palm:
        near, grasp = grasp, grasp_points(track, K)
        lm_cam += (grasp - near)[:, None, :]
    wl = track.world_lm.astype(float)
    aperture = np.where(track.valid, np.linalg.norm(wl[:, THUMB_TIP] - wl[:, INDEX_TIP], axis=1), np.nan)
    palm = lm_cam[:, PINKY_MCP] - lm_cam[:, INDEX_MCP]
    return LiftedHand(track.t.copy(), track.valid.copy(), lm_cam, grasp, aperture, palm)
