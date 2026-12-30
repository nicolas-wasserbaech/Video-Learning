"""Zustandsmerkmale und Aktionsdarstellung der zielkonditionierten Policy.

Merkmale (objektzentriert, "bringe Objekt X zu Ziel G"), Positionen in m:
    tcp_pos (3) · sin/cos Greifer-Gierwinkel (2) · Greiferöffnung ×10 (1)
    Zielobjekt − TCP (3) · Gierwinkel Objekt relativ zum Greifer, 90°-periodisch (1) · Objekthöhe (1)
    Ziel − TCP (3) · Ziel − Objekt (3) · nächstes anderes Objekt − TCP (3)
Bis auf tcp_pos ist alles verschiebungsinvariant (Szene als Ganzes verschoben → gleiche Merkmale).

Version 2 (Option `PolicyConfig.features` = 2, `--features 2`): Objekte sind keine Punkte mehr. Der Nachbar ist das
andere Objekt mit der nächsten *Oberfläche* (Quader mit Gierwinkel, halbe Kanten aus obs["object_half"]), sein Vektor
zeigt vom TCP auf den nächsten Punkt dieser Oberfläche; dazu seine Ausdehnung (größere halbe Kante waagerecht, halbe
Höhe). Grund: eine flache Unterlage von 20 × 14 cm, deren Rand 2 cm neben dem Greifer liegt, war für Version 1 (nur
Mittelpunkte) 12 cm entfernt (TT15: Unterlage in 9 von 10 Läufen angestoßen). Die Ausdehnung des bewegten Objekts selbst
fehlt bewusst: in der Simulation ist es immer ein 5-cm-Würfel (ein konstantes Merkmal würde bei anderen Werten nach der
Normierung explodieren). Ohne obs["object_half"] (ältere Datensätze) gelten 5-cm-Würfel.
Gemessen (05.12., Fähigkeitsdaten v6, 3 Seeds): Standardaufgaben gleich, Ausbeute in den Video-Szenen 69/64/52 % gegen
73/66/54 % mit Version 1 (Training/T1–T23/Set B) – Unterlagen-Clips nicht besser (TT9 72 vs 60, T21 58 vs 65) → nicht
Standard.

Version 3 (Fähigkeits-Policy, `run_multistep.py`): wie Version 1, aber "kein anderes Objekt auf dem Tisch" sieht aus wie "ein anderes liegt weit
weg", in der Ecke des Arbeitsraums, die am weitesten von Objekt und Ziel entfernt ist. In Version 1 steht dort der Vektor 0, also dasselbe wie "ein
anderes Objekt genau am Greifer": Eine Policy, die mit Ausweich-Übungen gelernt hat, wich in Szenen mit nur einem Gegenstand ständig aus (30.12.,
elf solche Clips: 39 statt 93 % Erfolg). Die Fähigkeitsdaten haben immer ein zweites Objekt, für sie sind Version 1 und 3 gleich.

Aktion (5D, relativ zum aktuellen TCP): ΔPosition (3) · ΔGierwinkel (1) · Greifer (1). Ein Chunk aus H Aktionen
ist auf denselben Zeitpunkt bezogen und wird als ee_abs ausgeführt (Ziel = TCP + Δ, Draufsicht-Orientierung).
"""

from __future__ import annotations

import numpy as np

from vidlearn.sim.ik import topdown_quat
from vidlearn.sim.scene import CUBE_HALF
from vidlearn.sim.tasks import WORKSPACE_HI, WORKSPACE_LO

FEATURE_NAMES = (
    "tcp_x", "tcp_y", "tcp_z", "tcp_sin", "tcp_cos", "width",
    "obj_dx", "obj_dy", "obj_dz", "obj_dyaw", "obj_z",
    "goal_dx", "goal_dy", "goal_dz", "goal_obj_dx", "goal_obj_dy", "goal_obj_dz",
    "other_dx", "other_dy", "other_dz",
)  # fmt: skip  (Version 1; in Version 2 zeigt other_* auf die nächste Oberfläche)
FEATURE_NAMES_V2 = FEATURE_NAMES + ("other_hxy", "other_hz")
FEATURES = 1  # Merkmalsversion neuer Policies (2 = Option, 3 = Fähigkeits-Policy; ältere Dateien ohne Angabe: 1)
CORNERS = np.array([[x, y] for x in (WORKSPACE_LO[0], WORKSPACE_HI[0]) for y in (WORKSPACE_LO[1], WORKSPACE_HI[1])])
N_FEATURES = len(FEATURE_NAMES)


def feature_names(version: int = FEATURES) -> tuple:
    return FEATURE_NAMES_V2 if version == 2 else FEATURE_NAMES
ACTION_DIM = 5
CRITICAL_DIST, CRITICAL_WIDTH = 0.08, 0.055  # "heikel": Greifer weiter offen als … und näher an einem anderen Objekt als … [m]


def critical_moments(x: np.ndarray) -> np.ndarray:
    """Beispiele (N,), in denen der offene Greifer dicht an einem anderen Objekt ist – dort stößt er es an, wenn er etwas ungenau fährt. Nur
    jedes zwanzigste Beispiel ist so eines; ohne Gewicht (PolicyConfig.critical) lernt die Policy gerade diese Augenblicke schlecht."""
    i = [FEATURE_NAMES.index(n) for n in ("other_dx", "other_dy", "other_dz")]
    return (np.linalg.norm(x[:, i], axis=1) < CRITICAL_DIST) & (x[:, FEATURE_NAMES.index("width")] > 10 * CRITICAL_WIDTH)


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


def object_half(obs: dict, n_obj: int, n: int) -> np.ndarray:
    """Halbe Kanten (N, K, 3) der Objekte; fehlt obs["object_half"], gelten 5-cm-Würfel."""
    h = obs.get("object_half")
    if h is None:
        return np.full((n, n_obj, 3), CUBE_HALF)
    h = np.asarray(h, float)
    return np.broadcast_to(h if h.ndim == 3 else h[None], (n, n_obj, 3))


def nearest_on_box(p: np.ndarray, centre: np.ndarray, yaw: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Nächster Punkt (N, K, 3) auf/in den Quadern (Mitte (N, K, 3), Gierwinkel (N, K), halbe Kanten (N, K, 3)) zum
    Punkt p (N, 3). Liegt p im Quader, ist es p selbst (Abstand 0)."""
    d = np.asarray(p, float)[:, None] - centre
    c, s = np.cos(yaw), np.sin(yaw)
    lx = np.clip(c * d[..., 0] + s * d[..., 1], -half[..., 0], half[..., 0])
    ly = np.clip(-s * d[..., 0] + c * d[..., 1], -half[..., 1], half[..., 1])
    lz = np.clip(d[..., 2], -half[..., 2], half[..., 2])
    return centre + np.stack([c * lx - s * ly, s * lx + c * ly, lz], axis=-1)


def state_features(obs: dict, grounding, cubes, version: int = 1) -> np.ndarray:
    """Merkmale für eine Beobachtung (Arrays ohne Batch-Achse) oder einen Stapel (führende Achse N).
    version 1: Nachbar = nächster Mittelpunkt (20 Merkmale); 2: nächste Oberfläche + Ausdehnung (22); 3: wie 1, ein fehlender Nachbar liegt weit weg."""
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
    # Ohne anderes Objekt (Einzelwürfel-Szene): Vektor 0 wie in Version 1, Ausdehnung eines Würfels. Die Fähigkeitsdaten
    # haben immer einen Nachbarn, die halbe Höhe streut dort kaum (≈ 2,4 ± 0,35 cm) – 0 lag 6,7 σ daneben, und jede
    # Einzelwürfel-Szene scheiterte (Ausbeute 0 statt 85–100 %).
    ext = np.full((len(tcp), 2), CUBE_HALF)
    if others and version == 2:
        half = object_half(obs, poses.shape[1], len(tcp))[:, others]
        near = nearest_on_box(tcp, poses[:, others, :3], quat_yaw(poses[:, others, 3:7]), half)
        k = np.argmin(np.linalg.norm(near - tcp[:, None], axis=2), axis=1)
        idx = np.arange(len(tcp))
        other = near[idx, k] - tcp
        ext = np.column_stack([half[idx, k, :2].max(1), half[idx, k, 2]])
    elif others:
        cand = poses[:, others, :3]
        k = np.argmin(np.linalg.norm(cand - tcp[:, None], axis=2), axis=1)
        other = cand[np.arange(len(tcp)), k] - tcp
    elif version == 3:
        far = [np.linalg.norm(CORNERS - q[:, None, :2], axis=2) for q in (o, goal)]
        other = np.column_stack([CORNERS[np.argmax(np.minimum(*far), axis=1)], np.full(len(tcp), CUBE_HALF)]) - tcp
    else:
        other = np.zeros_like(tcp)
    cols = [tcp, np.sin(ty), np.cos(ty), 10.0 * width, o - tcp, wrap_quarter(oy - ty), o[:, 2], goal - tcp, goal - o, other]
    if version == 2:
        cols.append(ext)
    f = np.column_stack(cols).astype(np.float32)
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
