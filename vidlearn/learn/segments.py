"""Objektbezogene Umrechnung einer Demo auf eine neue Szene ("Übertragen", MimicGen-artig).

Eine Demo (aus einem Video oder vom Experten) wird an den Greifwechseln zerlegt:

1. Anfahrt + Greifen – relativ zum Objekt: nur der objektnahe Teil (TCP < NEAR_RADIUS vom Greifpunkt), gedreht um
   den Gierwinkel des neuen Objekts (90°-Symmetrie des Würfels); davor eine glatte Verbindung von der Startpose.
2. Tragen + Ablegen – entlang der Tragelinie: Jeder Punkt der menschlichen Bahn wird als (Fortschritt entlang
   Greifpunkt → Ablagepunkt, seitliche Abweichung [m], Höhe) beschrieben und auf die neue Linie übertragen. So zeigt
   das Tragen immer zum neuen Ziel, Hub- und Absetzform sowie Tragehöhe bleiben erhalten. (Ein bloßes Überblenden
   von Objekt- zu Zielkoordinaten liefe anfangs in die Tragrichtung des *Videos* – mit mehreren Videos lernt die
   Policy dann widersprüchliche Richtungen.) Bei sehr kurzem Tragweg (< MIN_CARRY) wird überblendet.
3. Rückzug – relativ zum Ziel (RETREAT_S Sekunden nach dem letzten Loslassen).

Objekt- und Zielkoordinaten nutzen dieselbe Drehung (Ausrichtung am neuen Würfel), die Greiferdrehung bleibt beim
Tragen konstant.

Zeitlicher Ablauf (retime): Die *Form* der Bahn kommt aus dem Video, das menschliche Zögern nicht. Abschnitte
langsamer als V_MIN (Hand verweilt vor dem Greifen/Loslassen) werden beschleunigt, schnellere als V_MAX (z. B. wenn
der neue Tragweg viel länger ist) gestreckt; die Zeit nach jedem Greifwechsel bleibt erhalten (Greifer schließt).
Ohne das lernt eine Policy aus Videos "warten" statt "greifen": Beim Verweilen sehen die Zustände gleich aus,
die Labels sagen mal warten, mal greifen – die Policy bleibt am Würfel stehen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from vidlearn.sim.ik import topdown_quat
from vidlearn.sim.scene import CUBE_HALF
from vidlearn.sim.scripted import _min_jerk, grasp_yaw
from vidlearn.sim.trajectory import Trajectory

NEAR_RADIUS = 0.15  # objektnaher Teil der Anfahrt [m]
BLEND_MARGIN = 0.15  # Überblenden: Anteil des Tragewegs, der am Anfang/Ende rein objekt- bzw. zielbezogen bleibt
MIN_CARRY = 0.03  # kürzere Tragewege (Quelle oder Ziel) werden überblendet statt entlang der Linie abgebildet [m]
RETREAT_S = 1.5  # nach dem letzten Loslassen übernommene Dauer [s]
APPROACH_SPEED = 0.25  # mittlere Geschwindigkeit der Verbindungsbewegung [m/s]
V_MAX = 0.4  # höchste TCP-Geschwindigkeit, sonst zeitlich strecken [m/s]
V_MIN = 0.05  # langsamere Abschnitte (Verweilen der Hand) werden beschleunigt [m/s]
KEEP_AFTER_GRIP = 0.4  # nach jedem Greifwechsel unverändert übernommene Zeit (Greifer schließt/öffnet) [s]


def yaw_from_quat(q) -> float:
    """Greifer-Gierwinkel einer Draufsicht-Orientierung (Richtung der Hand-x-Achse, vgl. ik.topdown_quat)."""
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    m = m.reshape(3, 3)
    return float(np.arctan2(m[1, 0], m[0, 0]))


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _runs(mask) -> list[tuple[int, int]]:
    m = np.concatenate([[False], np.asarray(mask, bool), [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


@dataclass
class SourceDemo:
    """Demo in einer Quellszene: TCP-Bahn + wo das Objekt gegriffen und wohin es gelegt wurde."""

    name: str
    dt: float
    pos: np.ndarray  # (T, 3) TCP-Sollpositionen
    yaw: np.ndarray  # (T,) Greifer-Gierwinkel
    grip: np.ndarray  # (T,) 0 = offen, 1 = geschlossen
    obj_pos: np.ndarray  # (3,) Objektmitte vor dem Greifen
    place_pos: np.ndarray  # (3,) Objektmitte nach dem Ablegen
    i_grasp: int  # erster geschlossener Schritt
    i_release: int  # erster offener Schritt nach der letzten Greifphase (= T, falls nie losgelassen)
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.pos)


def make_source(traj: Trajectory, obj_pos, place_pos, name: str = "demo") -> SourceDemo:
    if traj.control_mode != "ee_abs":
        raise ValueError("Quelle muss eine ee_abs-Trajektorie sein")
    a = traj.actions.astype(float)
    runs = _runs(a[:, 7] > 0.5)
    if not runs:
        raise ValueError(f"Quelle '{name}' enthält kein Greifen")
    yaw = np.unwrap([yaw_from_quat(q) for q in a[:, 3:7]])
    return SourceDemo(name, traj.dt, a[:, :3].copy(), yaw, a[:, 7].copy(), np.asarray(obj_pos, float),
                      np.asarray(place_pos, float), int(runs[0][0]), int(runs[-1][1]), dict(traj.meta))  # fmt: skip


def source_from_trajectory(traj: Trajectory, name: str | None = None) -> SourceDemo:
    """Quelle aus einer Videobahn (data/from_video/<name>.npz): Objekt am Greifpunkt, Ziel am Ablegepunkt aus
    meta["scene"] (so wurde die Szene in Phase 2 nachgestellt und geprüft)."""
    scene = traj.meta.get("scene")
    if not scene:
        raise ValueError("Videobahn ohne meta['scene'] (kein vollständiges Greifen + Ablegen erkannt)")
    rx, ry = scene["cubes"]["red"][:2]
    obj = [rx, ry, CUBE_HALF]
    desc = traj.meta.get("task_desc")
    if desc is not None:  # Mehrschritt-Szene (tasks.SpecTask): nur Videos mit genau einem Schritt sind Quellen
        if len(desc["steps"]) != 1 or desc["steps"][0]["obj"] != 0:
            raise ValueError(f"Mehrschritt-Videobahn ({len(desc['steps'])} Schritte) – keine Einzelschritt-Quelle")
        sizes = desc.get("sizes") or []
        hz = lambda i: float(sizes[i][2]) if i < len(sizes) and sizes[i] else CUBE_HALF  # noqa: E731  halbe Höhe
        obj = [rx, ry, hz(0)]
        st = desc["steps"][0]
        if st["goal"] == "zone":
            zx, zy = scene["zones"][st["ref"]][:2]
            place = [zx, zy, hz(0)]
        elif st["goal"] == "near":  # neben einem ruhenden Bezugswürfel: Ablagepunkt = Bezug + Versatz
            cx, cy = list(scene["cubes"].values())[st["ref"]][:2]
            place = [cx + st["offset"][0], cy + st["offset"][1], hz(0)]
        else:  # auf einem Würfel bzw. einer Unterlage (Mitte + halbe Höhen)
            ref = list(scene["cubes"].values())[st["ref"]]
            cz = float(ref[3]) if len(ref) > 3 else hz(st["ref"])
            place = [ref[0], ref[1], cz + hz(st["ref"]) + hz(0)]
    elif "goal" in scene:
        place = [scene["goal"][0], scene["goal"][1], CUBE_HALF]
    else:  # stack: Ablage auf dem blauen Würfel
        bx, by = scene["cubes"]["blue"][:2]
        place = [bx, by, 3 * CUBE_HALF]
    if abs(traj.dt - 0.05) > 1e-9:  # Steuertakt der Simulation
        traj = traj.resample(0.05)
    return make_source(traj, obj, place, name or str(traj.meta.get("source", "video")))


@dataclass
class Transferred:
    traj: Trajectory  # ee_abs-Bahn in der neuen Szene (ab Startpose)
    yaw: np.ndarray  # (T,) Greifer-Gierwinkel je Schritt (für Labels)
    info: dict


def _blend_weight(pos: np.ndarray, margin: float) -> np.ndarray:
    """0 → 1 entlang des waagrechten Wegs (glatt, an den Enden je `margin` konstant)."""
    n = len(pos)
    if n < 2:
        return np.ones(n)
    seg = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    u = s / s[-1] if s[-1] > 0.02 else np.linspace(0.0, 1.0, n)  # kaum waagrechter Weg → nach Zeit
    u = np.clip((u - margin) / max(1.0 - 2 * margin, 1e-6), 0.0, 1.0)
    return _min_jerk(u)


def map_carry(pos: np.ndarray, a_src, b_src, a_new, b_new, dz0: float, dz1: float) -> np.ndarray:
    """Tragebahn von der Linie a_src → b_src auf a_new → b_new übertragen: Fortschritt s entlang der Linie wird
    mitskaliert, Ausschläge über die Linienenden hinaus und seitliche Abweichungen bleiben in Metern (sonst würde ein
    Umweg im Video bei längerem Tragweg vervielfacht), die Höhe bleibt; der Höhenversatz geht von dz0 (Objekt) zu
    dz1 (Ziel)."""
    u_s = (np.asarray(b_src) - a_src)[:2]
    u_n = (np.asarray(b_new) - a_new)[:2]
    l_s, l_n = np.linalg.norm(u_s), np.linalg.norm(u_n)
    e_s, e_n = u_s / l_s, u_n / l_n
    rel = pos[:, :2] - np.asarray(a_src)[:2]
    s = rel @ e_s / l_s
    lat = rel @ np.array([-e_s[1], e_s[0]])
    s_in = np.clip(s, 0.0, 1.0)
    along = s_in * l_n + (s - s_in) * l_s  # Meter entlang der neuen Linie
    out = np.empty_like(pos)
    out[:, :2] = np.asarray(a_new)[:2] + along[:, None] * e_n + lat[:, None] * np.array([-e_n[1], e_n[0]])
    w = _min_jerk(np.clip(s, 0.0, 1.0))
    out[:, 2] = pos[:, 2] + (1 - w) * dz0 + w * dz1
    return out


def retime(pos, yaw, grip, dt: float, v_min: float = V_MIN, v_max: float = V_MAX, keep_after: float = KEEP_AFTER_GRIP):
    """Neue Zeitachse: TCP-Geschwindigkeit je Schritt auf [v_min, v_max] bringen (Verweilen kürzen, zu schnelle
    Abschnitte strecken); Schritte bis `keep_after` s nach einem Greifwechsel behalten ihre Dauer (höchstens
    gestreckt). Gibt (pos, yaw, grip, Dauerverhältnis neu/alt) gleichmäßig mit dt abgetastet zurück."""
    n = len(pos)
    if n < 3:
        return pos, yaw, grip, 1.0
    d = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    v = d / dt
    dur = np.where(v < v_min, d / v_min, dt)
    dur = np.maximum(dur, d / v_max)
    k = int(round(keep_after / dt))
    for i in np.flatnonzero(np.abs(np.diff(grip)) > 1e-6):
        sl = slice(max(i - 1, 0), min(i + k + 1, n - 1))
        dur[sl] = np.maximum(dt, d[sl] / v_max)
    t_old = np.concatenate([[0.0], np.cumsum(dur)])
    t_new = np.arange(int(np.floor(t_old[-1] / dt + 1e-9)) + 1) * dt
    p = np.column_stack([np.interp(t_new, t_old, pos[:, j]) for j in range(3)])
    # Greifer: Stufen nicht verschleifen (nächstliegender Schritt)
    idx = np.clip(np.searchsorted(t_old, t_new, side="right") - 1, 0, n - 1)
    return p, np.interp(t_new, t_old, yaw), grip[idx], float(t_old[-1] / ((n - 1) * dt))


def vary_retreat(pos: np.ndarray, k_release: int, dt: float, turn: float = 0.0, lift: float = 0.0) -> np.ndarray:
    """Rückzug nach dem Loslassen abwandeln: waagrecht um `turn` [rad] um den Ablagepunkt gedreht, zusätzlich bis zu
    `lift` [m] angehoben (weich, erst nachdem der Greifer geöffnet hat). Keine Regel – die Datenmaschine probiert
    solche Varianten aus und behält nur, was in der Simulation gelingt, ohne andere Objekte zu verschieben; was zum
    Greifer passt, entscheiden so die Folgen und nicht eine Vorgabe."""
    out = np.array(pos, float)
    if k_release >= len(out):
        return out
    rel = out[max(k_release - 1, 0)]
    if turn:
        c, s = np.cos(turn), np.sin(turn)
        out[k_release:, :2] = rel[:2] + (out[k_release:, :2] - rel[:2]) @ np.array([[c, s], [-s, c]])
    if lift:
        k0 = k_release + int(round(KEEP_AFTER_GRIP / dt))
        ramp = np.clip((np.arange(len(out)) - k0) / max(1, int(round(0.4 / dt))), 0.0, 1.0)
        out[:, 2] += lift * ramp * ramp * (3 - 2 * ramp)
    return out


def vary_carry(pos: np.ndarray, side: float = 0.0, rise: float = 0.0, edge: float = 0.25) -> np.ndarray:
    """Tragweg abwandeln: im Mittelteil um `side` [m] quer zur Strecke und um `rise` [m] nach oben versetzt; Anfang und Ende bleiben
    (weicher Übergang über den Anteil `edge` der Strecke). Wie vary_retreat keine Regel, sondern ein Versuch der Datenmaschine."""
    if len(pos) < 3 or not (side or rise):
        return pos
    way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))])
    u = way / max(way[-1], 1e-9)
    w = np.clip(np.minimum(u, 1 - u) / edge, 0, 1)
    w = w * w * (3 - 2 * w)
    d = (pos[-1] - pos[0])[:2]
    n = np.array([-d[1], d[0]]) / max(float(np.linalg.norm(d)), 1e-9)
    return pos + w[:, None] * np.array([side * n[0], side * n[1], rise])


def connect(a: np.ndarray, b: np.ndarray, dt: float, leave=None, arrive=None) -> np.ndarray:
    """Verbindungsbewegung von a nach b (ohne a selbst), Tempo nach Min-Jerk: gerade, oder als Bogen, der a zunächst in Richtung `leave`
    verlässt und b aus Richtung `arrive` erreicht (Versätze [m] der beiden Stützpunkte einer Bézierkurve)."""
    bow = leave is not None or arrive is not None
    c1 = a + (b - a) / 3 if leave is None else a + np.asarray(leave, float)
    c2 = b + (a - b) / 3 if arrive is None else b + np.asarray(arrive, float)
    at = lambda s: ((1 - s) ** 3 * a + 3 * (1 - s) ** 2 * s * c1 + 3 * (1 - s) * s**2 * c2 + s**3 * b) if bow else a + s * (b - a)  # noqa: E731
    way = at(np.linspace(0, 1, 50)[:, None])
    dist = float(np.linalg.norm(np.diff(way, axis=0), axis=1).sum())
    n = max(1, int(round(float(np.clip(dist / APPROACH_SPEED, 1.0, 3.0)) / dt)))
    return at(_min_jerk(np.arange(1, n + 1) / n)[:, None])


def transfer(src: SourceDemo, obj_pos, obj_quat, place_pos, start_pos, start_quat, dt: float | None = None,
             near: float = NEAR_RADIUS, margin: float = BLEND_MARGIN, retreat_s: float = RETREAT_S,
             compress: bool = True, variant: dict | None = None) -> Transferred:  # fmt: skip
    """Quelle auf eine neue Szene umrechnen (Objekt bei obj_pos/obj_quat, Ablage der Objektmitte bei place_pos).
    compress=False: menschliches Verweilen nicht kürzen (nur zu schnelle Abschnitte strecken).
    variant: abgewandelte Bewegung, sonst wie im Video: "turn" [rad] und "lift" [m] für den Rückzug (vary_retreat), "side" und "rise" [m] für
    den Tragweg (vary_carry), "leave" und "arrive" (Versätze [m]) für den Weg zum Gegenstand (connect)."""
    dt = dt or src.dt
    obj_pos, place_pos = np.asarray(obj_pos, float), np.asarray(place_pos, float)
    ig, ir = src.i_grasp, src.i_release
    # 1) objektnaher Teil der Anfahrt (letzter zusammenhängender Block vor dem Greifen)
    d = np.linalg.norm(src.pos[:ig] - src.pos[ig], axis=1)
    i0 = ig
    while i0 > 0 and d[i0 - 1] < near:
        i0 -= 1
    i0 = min(i0, max(ig - 1, 0))
    i_end = min(len(src), ir + int(round(retreat_s / src.dt)))
    # Drehung: Greifer an den Flächen des neuen Würfels ausrichten, nahe am Gierwinkel der Quelle
    yaw_g = float(src.yaw[ig])
    new_yaw_g = grasp_yaw(obj_quat, yaw_g)
    dpsi = new_yaw_g - yaw_g
    R = _rot(dpsi)
    d_obj = obj_pos - R @ src.obj_pos
    d_goal = place_pos - R @ src.place_pos

    ic = min(ir, i_end)  # Ende der Tragephase
    w = np.zeros(i_end - i0)
    w[ic - i0 :] = 1.0
    pos = src.pos[i0:i_end] @ R.T + (1 - w)[:, None] * d_obj + w[:, None] * d_goal
    a_src, b_src = src.pos[ig], src.pos[ic - 1]
    a_new, b_new = R @ a_src + d_obj, R @ b_src + d_goal
    carry_mode = "line"
    if min(np.linalg.norm((b_src - a_src)[:2]), np.linalg.norm((b_new - a_new)[:2])) >= MIN_CARRY:
        pos[ig - i0 : ic - i0] = map_carry(src.pos[ig:ic], a_src, b_src, a_new, b_new, d_obj[2], d_goal[2])
    else:  # kaum Tragweg: gleitend von Objekt- zu Zielkoordinaten überblenden
        carry_mode = "blend"
        wc = _blend_weight(src.pos[ig:ic], margin)
        pos[ig - i0 : ic - i0] = src.pos[ig:ic] @ R.T + (1 - wc)[:, None] * d_obj + wc[:, None] * d_goal
    variant = variant or {}
    pos[ig - i0 : ic - i0] = vary_carry(pos[ig - i0 : ic - i0], float(variant.get("side", 0.0)), float(variant.get("rise", 0.0)))
    if variant:
        pos = vary_retreat(pos, ic - i0, src.dt, float(variant.get("turn", 0.0)), float(variant.get("lift", 0.0)))
    yaw = src.yaw[i0:i_end] + dpsi
    grip = src.grip[i0:i_end].copy()
    # 2) Zeitlicher Ablauf: Verweilen kürzen, zu schnelle Abschnitte (längerer Tragweg als im Video) strecken
    pos, yaw, grip, f = retime(pos, yaw, grip, src.dt, v_min=V_MIN if compress else 0.0)
    # 3) Verbindung von der Startpose (Min-Jerk)
    start_pos = np.asarray(start_pos, float)
    start_yaw = yaw_from_quat(start_quat)
    way = connect(start_pos, pos[0], src.dt, variant.get("leave"), variant.get("arrive"))
    n_c = len(way)
    s = _min_jerk(np.arange(1, n_c + 1) / n_c)
    yaw0 = start_yaw + wrap(yaw[0] - start_yaw)
    pos = np.vstack([way, pos])
    yaw = np.concatenate([yaw0 + s * (yaw[0] - yaw0), yaw])
    grip = np.concatenate([np.full(n_c, 0.0), grip])
    actions = np.column_stack([pos, np.array([topdown_quat(y) for y in yaw]), grip])
    traj = Trajectory("ee_abs", src.dt, actions, {"source": src.name, "kind": "transfer"})
    if abs(dt - src.dt) > 1e-9:
        traj = traj.resample(dt)
        yaw = np.interp(np.arange(len(traj)) * dt, np.arange(len(yaw)) * src.dt, yaw)
    info = {"rotation_deg": float(np.degrees(dpsi)), "time_ratio": f, "connect_steps": n_c, "cropped_from": int(i0),
            "carry_mode": carry_mode, "variant": dict(variant),
            "carry_extra_m": float(np.linalg.norm((d_goal - d_obj)[:2]))}  # fmt: skip
    return Transferred(traj, yaw, info)
