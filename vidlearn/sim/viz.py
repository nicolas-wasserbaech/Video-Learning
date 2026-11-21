"""Zusätzliche Marker im Viewer / im Offscreen-Rendering: Soll-Bahn, Ist-Bahn, aktuelles Ziel."""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

PLANNED_RGBA = np.array([0.1, 0.9, 0.3, 0.45], dtype=np.float32)
TRACE_RGBA = np.array([1.0, 0.55, 0.0, 0.9], dtype=np.float32)
TARGET_RGBA = np.array([0.1, 0.9, 0.3, 0.8], dtype=np.float32)
_EYE = np.eye(3).reshape(-1)


def _add_capsule(scn: mujoco.MjvScene, p0, p1, radius: float, rgba) -> bool:
    if scn.ngeom >= scn.maxgeom:
        return False
    if np.linalg.norm(np.asarray(p1) - np.asarray(p0)) < 1e-6:
        return True
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), _EYE, rgba)
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, np.asarray(p0, float), np.asarray(p1, float))
    scn.ngeom += 1
    return True


def _add_sphere(scn: mujoco.MjvScene, pos, radius: float, rgba) -> bool:
    if scn.ngeom >= scn.maxgeom:
        return False
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]), np.asarray(pos, float), _EYE, rgba)
    scn.ngeom += 1
    return True


class Overlay:
    def __init__(self, max_trace: int = 800, max_planned: int = 600):
        self.planned: np.ndarray | None = None
        self.trace: deque[np.ndarray] = deque(maxlen=max_trace)
        self.target: np.ndarray | None = None
        self.max_planned = max_planned
        self.enabled = True

    def clear(self) -> None:
        self.planned, self.target = None, None
        self.trace.clear()

    def set_planned(self, points) -> None:
        pts = np.asarray(points, float).reshape(-1, 3)
        if len(pts) > self.max_planned:
            pts = pts[np.linspace(0, len(pts) - 1, self.max_planned).astype(int)]
        self.planned = pts

    def add_trace(self, point) -> None:
        p = np.asarray(point, float).copy()
        if not self.trace or np.linalg.norm(p - self.trace[-1]) > 2e-3:
            self.trace.append(p)

    def draw(self, scn: mujoco.MjvScene) -> None:
        """Hängt die Marker an `scn` an (vorher ggf. scn.ngeom zurücksetzen)."""
        if not self.enabled:
            return
        if self.planned is not None:
            for a, b in zip(self.planned[:-1], self.planned[1:]):
                _add_capsule(scn, a, b, 0.0025, PLANNED_RGBA)
        trace = list(self.trace)
        for a, b in zip(trace[:-1], trace[1:]):
            _add_capsule(scn, a, b, 0.0035, TRACE_RGBA)
        if self.target is not None:
            _add_sphere(scn, self.target, 0.008, TARGET_RGBA)
