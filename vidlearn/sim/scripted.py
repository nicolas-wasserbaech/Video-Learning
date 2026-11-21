"""Scripted Expert: plant aus dem Anfangszustand eine offene (open-loop) ee_abs-Trajektorie.

Zweck: Funktionsnachweis der Simulation, Referenz-Trajektorien für den Player und später
gelabelte Sim-Daten (Bilder + Aktionen) für Inverse-Dynamics-/Latent-Action-Decoder.
"""

from __future__ import annotations

import numpy as np

from vidlearn.sim.ik import quat_slerp, topdown_quat
from vidlearn.sim.scene import CUBE_HALF
from vidlearn.sim.trajectory import Trajectory

HOVER_Z = 0.15  # Transporthöhe des TCP
OPEN, CLOSED = 0.0, 1.0


def _cube_yaw(quat) -> float:
    w, x, y, z = quat
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def grasp_yaw(cube_quat, ref_yaw: float = 0.0) -> float:
    """Greifer-Gierwinkel, der an den Würfelflächen ausgerichtet ist (90°-Symmetrie) und nahe ref_yaw liegt."""
    yaw = _cube_yaw(cube_quat)
    k = np.round((ref_yaw - yaw) / (np.pi / 2))
    return float(yaw + k * np.pi / 2)


def _min_jerk(s: np.ndarray) -> np.ndarray:
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def waypoints_to_trajectory(start_pos, start_quat, start_grip, waypoints, dt: float, meta: dict) -> Trajectory:
    """waypoints: Liste von (pos, quat, grip, dauer_s). Glatte Interpolation zwischen den Wegpunkten."""
    actions = []
    pos0, quat0, grip0 = np.asarray(start_pos, float), np.asarray(start_quat, float), float(start_grip)
    for pos1, quat1, grip1, duration in waypoints:
        pos1, quat1 = np.asarray(pos1, float), np.asarray(quat1, float)
        n = max(1, int(round(duration / dt)))
        for s in _min_jerk(np.arange(1, n + 1) / n):
            p = pos0 + s * (pos1 - pos0)
            q = quat_slerp(quat0, quat1, float(s))
            g = grip0 + s * (grip1 - grip0)
            actions.append(np.concatenate([p, q, [g]]))
        pos0, quat0, grip0 = pos1, quat1, float(grip1)
    return Trajectory("ee_abs", dt, np.array(actions), meta)


def plan_pick_place(start_pos, start_quat, cube_pos, cube_quat, place_pos, dt: float, meta: dict) -> Trajectory:
    """Greifen bei cube_pos, ablegen so, dass die Würfelmitte bei place_pos landet."""
    q = topdown_quat(grasp_yaw(cube_quat))
    cx, cy, cz = cube_pos
    px, py, pz = place_pos
    wps = [
        ([cx, cy, cz + 0.12], q, OPEN, 1.5),  # über den Würfel
        ([cx, cy, cz + 0.002], q, OPEN, 1.0),  # absenken
        ([cx, cy, cz + 0.002], q, CLOSED, 0.6),  # greifen
        ([cx, cy, HOVER_Z], q, CLOSED, 1.0),  # anheben
        ([px, py, HOVER_Z], q, CLOSED, 1.5),  # transportieren
        ([px, py, pz + 0.006], q, CLOSED, 1.0),  # absenken
        ([px, py, pz + 0.006], q, OPEN, 0.5),  # loslassen
        ([px, py, HOVER_Z], q, OPEN, 0.8),  # zurückziehen
    ]
    return waypoints_to_trajectory(start_pos, start_quat, OPEN, wps, dt, meta)


def plan(env, meta: dict | None = None) -> Trajectory:
    """Plant für den aktuellen Zustand von `env` (nach reset) eine Trajektorie zur Lösung der Aufgabe."""
    meta = {"task": env.task_name, "source": "scripted", **(meta or {})}
    tcp_pos, tcp_quat = env.tcp_pose()
    task = env.task
    if env.task_name == "reach":
        wps = [(task.goal, tcp_quat, OPEN, 2.0), (task.goal, tcp_quat, OPEN, 0.5)]
        return waypoints_to_trajectory(tcp_pos, tcp_quat, OPEN, wps, env.dt, meta)

    red_adr = task.cube_qadr["red"]
    cube_pos = env.data.qpos[red_adr : red_adr + 3].copy()
    cube_quat = env.data.qpos[red_adr + 3 : red_adr + 7].copy()
    if env.task_name == "pick_place":
        place = np.array([task.goal[0], task.goal[1], CUBE_HALF])
    elif env.task_name == "stack":
        blue = task.cube_pos(env.data, "blue")
        place = blue + np.array([0.0, 0.0, 2 * CUBE_HALF])
    else:
        raise ValueError(f"Kein Scripted Expert für Aufgabe '{env.task_name}'")
    return plan_pick_place(tcp_pos, tcp_quat, cube_pos, cube_quat, place, env.dt, meta)
