"""Zustandsmerkmale und Aktionsdarstellung der zielkonditionierten Policy.

Merkmale (objektzentriert, "bringe Objekt X zu Ziel G"), Positionen in m:
    tcp_pos (3) · sin/cos Greifer-Gierwinkel (2) · Greiferöffnung ×10 (1)
    Zielobjekt − TCP (3) · Gierwinkel Objekt relativ zum Greifer, 90°-periodisch (1) · Objekthöhe (1)
    Ziel − TCP (3) · Ziel − Objekt (3) · nächstes anderes Objekt − TCP (3)
Bis auf tcp_pos ist alles verschiebungsinvariant (Szene als Ganzes verschoben → gleiche Merkmale).

Aktion (5D, relativ zum aktuellen TCP): ΔPosition (3) · ΔGierwinkel (1) · Greifer (1). Ein Chunk aus H Aktionen
ist auf denselben Zeitpunkt bezogen und wird als ee_abs ausgeführt (Ziel = TCP + Δ, Draufsicht-Orientierung).
"""

from __future__ import annotations

import numpy as np

from vidlearn.sim.ik import topdown_quat

FEATURE_NAMES = (
    "tcp_x", "tcp_y", "tcp_z", "tcp_sin", "tcp_cos", "width",
    "obj_dx", "obj_dy", "obj_dz", "obj_dyaw", "obj_z",
    "goal_dx", "goal_dy", "goal_dz", "goal_obj_dx", "goal_obj_dy", "goal_obj_dz",
    "other_dx", "other_dy", "other_dz",
)  # fmt: skip
N_FEATURES = len(FEATURE_NAMES)
ACTION_DIM = 5


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def wrap_quarter(a):
    """Winkel auf (−45°, 45°] (Würfel: 90°-Symmetrie)."""
    return (np.asarray(a) + np.pi / 4) % (np.pi / 2) - np.pi / 4


def quat_yaw(q) -> np.ndarray:
    """Gierwinkel (Drehung der x-Achse um z) aus Quaternionen (…, 4) in MuJoCo-Reihenfolge (w, x, y, z).
    Gilt für Würfel (Drehung um z) und für den Greifer in Draufsicht (Richtung der Hand-x-Achse)."""
    q = np.asarray(q, float)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


def state_features(obs: dict, grounding, cubes) -> np.ndarray:
    """Merkmale für eine Beobachtung (Arrays ohne Batch-Achse) oder einen Stapel (führende Achse N)."""
    single = np.ndim(obs["tcp_pos"]) == 1
    if single:
        obs = {k: np.asarray(v)[None] for k, v in obs.items() if not k.startswith("image_")}
    tcp = np.asarray(obs["tcp_pos"], float)
    ty = quat_yaw(obs["tcp_quat"])
    width = np.asarray(obs["gripper_width"], float).reshape(len(tcp), -1)[:, :1]
    poses = np.asarray(obs["object_poses"], float)
    ti = grounding.target_index(cubes)
    o = poses[:, ti, :3]
    oy = quat_yaw(poses[:, ti, 3:7])
    goal = grounding.goal_from_obs(obs, cubes)
    others = [j for j in range(poses.shape[1]) if j != ti]
    if others:
        cand = poses[:, others, :3]
        k = np.argmin(np.linalg.norm(cand - tcp[:, None], axis=2), axis=1)
        other = cand[np.arange(len(tcp)), k] - tcp
    else:
        other = np.zeros_like(tcp)
    f = np.column_stack([
        tcp, np.sin(ty), np.cos(ty), 10.0 * width,
        o - tcp, wrap_quarter(oy - ty), o[:, 2],
        goal - tcp, goal - o, other,
    ]).astype(np.float32)  # fmt: skip
    return f[0] if single else f


def chunk_targets(tcp_pos, tcp_yaw, target, starts, ends, horizon: int) -> np.ndarray:
    """Labels (N, H, 5): geplante Ziele der nächsten H Schritte relativ zum aktuellen TCP. `target` (N, 5) =
    Soll-Position, Soll-Gierwinkel, Greifer je Schritt; Episodengrenzen über starts/ends (je Schritt)."""
    n = len(target)
    idx = np.arange(n)[:, None] + np.arange(horizon)[None]
    idx = np.minimum(idx, np.asarray(ends)[:, None] - 1)
    t = target[idx]  # (N, H, 5)
    out = np.empty((n, horizon, ACTION_DIM), np.float32)
    out[..., :3] = t[..., :3] - np.asarray(tcp_pos)[:, None]
    out[..., 3] = wrap(t[..., 3] - np.asarray(tcp_yaw)[:, None])
    out[..., 4] = t[..., 4]
    return out


def chunk_to_actions(chunk: np.ndarray, tcp_pos, tcp_yaw: float) -> np.ndarray:
    """(H, 5) relativ → (H, 8) ee_abs-Aktionen."""
    chunk = np.asarray(chunk, float)
    pos = np.asarray(tcp_pos, float)[None] + chunk[:, :3]
    yaw = tcp_yaw + chunk[:, 3]
    quats = np.array([topdown_quat(y) for y in yaw])
    return np.column_stack([pos, quats, np.clip(chunk[:, 4], 0.0, 1.0)])
