"""Aufgaben: Objekt-/Zielplatzierung beim Reset, Belohnung und Erfolgskriterium.

Jede Aufgabe kann beim Reset zufällig (per Seed) oder explizit über `options` platziert werden, z. B.
    env.reset(options={"cubes": {"red": [0.5, -0.1, 0.3]}, "goal": [0.45, 0.2, 0.0]})
mit Würfelangaben [x, y, yaw]. Das ist später nützlich, um eine Szene aus einem Video nachzustellen.
"""

from __future__ import annotations

import mujoco
import numpy as np

from vidlearn.sim.ik import quat_from_axis_angle
from vidlearn.sim.scene import CUBE_HALF, FINGER_BODIES, TCP_SITE, SceneConfig

# Bereich auf dem Tisch, in dem Objekte/Ziele zufällig platziert werden.
WORKSPACE_LO = np.array([0.35, -0.22])
WORKSPACE_HI = np.array([0.62, 0.22])


class Task:
    name = "base"
    horizon = 300  # Schritte à 0,05 s
    scene = SceneConfig()

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.tcp_id = model.site(TCP_SITE).id
        self.finger_ids = {model.body(b).id for b in FINGER_BODIES}
        self.cube_body = {c: model.body(f"cube_{c}").id for c in self.scene.cubes}
        self.cube_qadr = {c: model.joint(f"cube_{c}_joint").qposadr[0] for c in self.scene.cubes}
        self.goal = np.zeros(3)

    # ---------------------------------------------------------------- Platzierung
    def _sample_xy(self, rng, taken: list[np.ndarray], min_dist: float) -> np.ndarray:
        for _ in range(1000):
            xy = rng.uniform(WORKSPACE_LO, WORKSPACE_HI)
            if all(np.linalg.norm(xy - t) >= min_dist for t in taken):
                return xy
        raise RuntimeError("Konnte keine freie Position finden")

    def set_cube(self, data: mujoco.MjData, color: str, x: float, y: float, yaw: float = 0.0, z: float = CUBE_HALF):
        adr = self.cube_qadr[color]
        data.qpos[adr : adr + 3] = [x, y, z]
        data.qpos[adr + 3 : adr + 7] = quat_from_axis_angle([0.0, 0.0, yaw])

    def reset(self, data: mujoco.MjData, rng: np.random.Generator, options: dict | None = None) -> None:
        raise NotImplementedError

    # ---------------------------------------------------------------- Abfragen
    def cube_pos(self, data, color: str) -> np.ndarray:
        return data.xpos[self.cube_body[color]].copy()

    def tcp_pos(self, data) -> np.ndarray:
        return data.site_xpos[self.tcp_id].copy()

    def fingers_touch(self, data, color: str) -> bool:
        body = self.cube_body[color]
        for c in data.contact[: data.ncon]:
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            if (b1 == body and b2 in self.finger_ids) or (b2 == body and b1 in self.finger_ids):
                return True
        return False

    def metrics(self, data) -> dict:
        return {}

    def success(self, data) -> bool:
        raise NotImplementedError

    def reward(self, data) -> float:
        raise NotImplementedError


class ReachTask(Task):
    """TCP zu einer schwebenden Zielkugel bewegen (Erfolg: Abstand < 2 cm)."""

    name = "reach"
    horizon = 100
    scene = SceneConfig(cubes=(), reach_marker=True)
    tol = 0.02

    def __init__(self, model):
        super().__init__(model)
        self.mocap_id = model.body("reach_target").mocapid[0]

    def reset(self, data, rng, options=None):
        options = options or {}
        if "goal" in options:
            self.goal = np.asarray(options["goal"], float)
        else:
            self.goal = np.concatenate([rng.uniform(WORKSPACE_LO, WORKSPACE_HI), [rng.uniform(0.08, 0.4)]])
        data.mocap_pos[self.mocap_id] = self.goal

    def metrics(self, data):
        return {"dist_tcp_goal": float(np.linalg.norm(self.tcp_pos(data) - self.goal))}

    def success(self, data):
        return self.metrics(data)["dist_tcp_goal"] < self.tol

    def reward(self, data):
        return -self.metrics(data)["dist_tcp_goal"]


class PickPlaceTask(Task):
    """Roten Würfel greifen und in der grünen Zielzone ablegen (blauer Würfel = Störobjekt).

    Erfolg: Würfelmitte < 4 cm von der Zonenmitte, Würfel liegt auf dem Tisch, Greifer hat losgelassen.
    """

    name = "pick_place"
    horizon = 300
    scene = SceneConfig(cubes=("red", "blue"), target_zone=True)
    xy_tol = 0.04

    def __init__(self, model):
        super().__init__(model)
        self.mocap_id = model.body("target_zone").mocapid[0]

    def reset(self, data, rng, options=None):
        options = options or {}
        cubes = options.get("cubes", {})
        taken: list[np.ndarray] = []
        if "goal" in options:
            self.goal = np.asarray(options["goal"], float)
        else:
            self.goal = np.concatenate([self._sample_xy(rng, taken, 0.0), [0.0]])
        taken.append(self.goal[:2])
        for color in self.scene.cubes:
            if color in cubes:
                x, y, yaw = cubes[color]
            else:
                x, y = self._sample_xy(rng, taken, 0.14)
                yaw = rng.uniform(-np.pi / 4, np.pi / 4)
            taken.append(np.array([x, y]))
            self.set_cube(data, color, x, y, yaw)
        data.mocap_pos[self.mocap_id] = self.goal

    def metrics(self, data):
        cube = self.cube_pos(data, "red")
        return {
            "dist_cube_goal_xy": float(np.linalg.norm(cube[:2] - self.goal[:2])),
            "dist_tcp_cube": float(np.linalg.norm(self.tcp_pos(data) - cube)),
            "cube_height": float(cube[2]),
        }

    def success(self, data):
        m = self.metrics(data)
        on_table = m["cube_height"] < CUBE_HALF + 0.01
        return m["dist_cube_goal_xy"] < self.xy_tol and on_table and not self.fingers_touch(data, "red")

    def reward(self, data):
        m = self.metrics(data)
        return -m["dist_tcp_cube"] - 2.0 * m["dist_cube_goal_xy"] + 5.0 * float(self.success(data))


class StackTask(Task):
    """Roten Würfel auf den blauen stapeln.

    Erfolg: horizontaler Versatz < 2 cm, Höhendifferenz ≈ Würfelkante, Greifer hat losgelassen.
    """

    name = "stack"
    horizon = 300
    scene = SceneConfig(cubes=("red", "blue"))
    xy_tol = 0.02

    def reset(self, data, rng, options=None):
        options = options or {}
        cubes = options.get("cubes", {})
        taken: list[np.ndarray] = []
        for color in self.scene.cubes:
            if color in cubes:
                x, y, yaw = cubes[color]
            else:
                x, y = self._sample_xy(rng, taken, 0.14)
                yaw = rng.uniform(-np.pi / 4, np.pi / 4)
            taken.append(np.array([x, y]))
            self.set_cube(data, color, x, y, yaw)
        self.goal = np.array([*taken[1], 2 * CUBE_HALF])

    def metrics(self, data):
        red, blue = self.cube_pos(data, "red"), self.cube_pos(data, "blue")
        self.goal = blue + np.array([0.0, 0.0, 2 * CUBE_HALF])
        return {
            "dist_red_blue_xy": float(np.linalg.norm(red[:2] - blue[:2])),
            "height_diff": float(red[2] - blue[2]),
            "dist_tcp_cube": float(np.linalg.norm(self.tcp_pos(data) - red)),
        }

    def success(self, data):
        m = self.metrics(data)
        stacked = abs(m["height_diff"] - 2 * CUBE_HALF) < 0.01
        return m["dist_red_blue_xy"] < self.xy_tol and stacked and not self.fingers_touch(data, "red")

    def reward(self, data):
        m = self.metrics(data)
        return -m["dist_tcp_cube"] - 2.0 * m["dist_red_blue_xy"] + 5.0 * float(self.success(data))


class SpecTask(Task):
    """Mehrschritt-Aufgabe ohne eigenen Aufgabencode – beschrieben durch eine Schrittfolge (z. B. aus einer TaskSpec):
    je Schritt ein Würfel und ein Ziel: eine Zielscheibe auf dem Tisch ("zone"), die Oberseite eines anderen Würfels
    ("on") oder eine Stelle *neben* einem anderen Würfel ("near", fester Versatz zu ihm, z. B. "neben der Maus" aus dem
    Video). Konkrete Aufgaben entstehen mit make_task_class({"name": "spec", "cubes": n, "steps": …}).

    Schritt-Prädikat "zone"/"near": Würfelmitte < 4 cm vom Ziel, Würfel auf dem Tisch; "on": < 2 cm waagrecht über dem
    Bezugswürfel, Höhenunterschied ≈ Würfelkante. Der Fortschritt läuft der Reihe nach (Schritt k zählt erst, wenn
    k − 1 erreicht war). Erfolg: alle Schritte erreicht, am Ende gilt für jeden Würfel das Prädikat seines letzten
    Schritts (außer der Bezugswürfel wird danach selbst noch bewegt – dann galt die Relation zu ihrem Zeitpunkt), und
    kein Würfel berührt die Finger. `goal` = Ziel (Würfelmitte) des aktuellen Schritts. "near"-Ziele werden mit einer
    Scheibe markiert, die dem Bezugswürfel folgt.
    """

    name = "spec"
    horizon = 300
    scene = SceneConfig(cubes=("red", "blue"), zones=1)
    steps: tuple = ((0, "zone", 0),)  # (Würfelindex, "zone" | "on" | "near", Zielscheiben- bzw. Bezugswürfelindex)
    near: dict = {}  # Schritt k ("near") → ((dx, dy) Versatz zum Bezugswürfel, Index der Markierungsscheibe)
    zone_tol = 0.04
    on_tol = 0.02

    def __init__(self, model):
        super().__init__(model)
        self.zone_ids = [model.body(f"zone_{i}").mocapid[0] for i in range(self.scene.zones)]
        self.zones = np.zeros((self.scene.zones, 3))
        self.progress = 0  # Anzahl der der Reihe nach erreichten Schritte
        last = {}
        for k, (obj, _, _) in enumerate(self.steps):
            last[obj] = k
        moved_later = lambda j, k: any(o == j for o, _, _ in self.steps[k + 1 :])  # noqa: E731
        # je Würfel sein letzter Schritt muss am Ende gelten – außer sein Bezugswürfel wird danach noch bewegt
        self.final_steps = sorted(k for k in last.values() if not (self.steps[k][1] in ("on", "near")
                                                                   and moved_later(self.steps[k][2], k)))  # fmt: skip

    def reset(self, data, rng, options=None):
        """options: {"cubes": {farbe: [x, y, yaw] oder [x, y, yaw, z]}, "zones": [[x, y], …]} – fehlende Angaben
        zufällig; z (Würfelmitte) z. B. für vorgestapelte Würfel. Zufällige Szenen werden so gezogen, dass jedes
        "near"-Ziel auf dem Tisch und frei liegt."""
        options = options or {}
        cubes, zones = options.get("cubes", {}), options.get("zones") or []
        n_zone = self.scene.zones - len(self.near)
        pose = None
        for _ in range(200):
            taken: list[np.ndarray] = [np.asarray(c[:2], float) for c in cubes.values()]
            zxy = []
            try:
                for i in range(n_zone):
                    xy = np.asarray(zones[i][:2], float) if i < len(zones) else self._sample_xy(rng, taken, 0.12)
                    taken.append(xy)
                    zxy.append(xy)
                pose = {}
                for i, color in enumerate(self.scene.cubes):
                    hz = self.half(i)[2]
                    if color in cubes:
                        x, y, yaw, *rest = cubes[color]
                        pose[color] = (x, y, yaw, float(rest[0]) if rest else hz)
                    else:  # größere Objekte (Unterlagen) brauchen mehr Abstand
                        x, y = self._sample_xy(rng, taken, max(0.12, 0.07 + float(np.hypot(*self.half(i)[:2]))))
                        taken.append(np.array([x, y]))
                        pose[color] = (x, y, rng.uniform(-np.pi / 4, np.pi / 4), hz)
            except RuntimeError:
                # festgelaufen (viele Objekte – die ersten liegen ungünstig): ganze Szene neu ziehen; Szenen, die beim
                # ersten Mal passen, bleiben unverändert
                pose = None
                continue
            if self._near_ok(pose, zxy) or not self.near or len(cubes) == len(self.scene.cubes):
                break
        if pose is None:
            raise RuntimeError("Konnte keine freie Position finden")
        for i, xy in enumerate(zxy):
            self.zones[i] = [*xy, 0.0]
            data.mocap_pos[self.zone_ids[i]] = self.zones[i]
        for color, (x, y, yaw, z) in pose.items():
            self.set_cube(data, color, x, y, yaw, z)
        self._update_near_discs(data)
        self.progress = 0
        self.goal = self.step_target(data, 0)

    def _near_ok(self, pose: dict, zones: list) -> bool:
        """Liegen alle "near"-Ziele im Arbeitsbereich und mindestens 7 cm von anderen Würfeln und Scheiben entfernt?"""
        xy = {i: np.array(pose[c][:2]) for i, c in enumerate(self.scene.cubes)}
        for k, (off, _) in self.near.items():
            obj, _, ref = self.steps[k]
            t = xy[ref] + np.asarray(off)
            if (t < WORKSPACE_LO - 0.03).any() or (t > WORKSPACE_HI + 0.03).any():
                return False
            if any(np.linalg.norm(t - v) < 0.07 for j, v in xy.items() if j not in (obj, ref)):
                return False
            if np.linalg.norm(t - xy[obj]) < 0.07 or any(np.linalg.norm(t - z) < 0.09 for z in zones):
                return False
        return True

    def _update_near_discs(self, data) -> None:
        for k, (off, disc) in self.near.items():
            r = self.cube_xyz(data, self.steps[k][2])
            self.zones[disc] = [r[0] + off[0], r[1] + off[1], 0.0]
            data.mocap_pos[self.zone_ids[disc]] = self.zones[disc]

    def cube_xyz(self, data, i: int) -> np.ndarray:
        adr = self.cube_qadr[self.scene.cubes[i]]
        return data.qpos[adr : adr + 3].copy()

    def half(self, i: int) -> np.ndarray:
        """Halbe Kantenlängen (hx, hy, hz) von Objekt i (5-cm-Würfel, sofern nicht anders angegeben)."""
        return np.asarray(self.scene.half(i), float)

    def on_tolerance(self, obj: int, ref: int) -> np.ndarray:
        """Erlaubte waagrechte Abweichung (dx, dy im Frame des Bezugsobjekts) für "obj auf ref": bei einem Würfel
        on_tol, bei einer größeren Unterlage so viel, dass das Objekt mit mindestens halber Breite auf der Oberseite
        steht."""
        ho, hr = self.half(obj), self.half(ref)
        return np.maximum(self.on_tol, hr[:2] - 0.5 * ho[:2])

    def on_offset(self, data, obj: int, ref: int) -> np.ndarray:
        """Lage von obj relativ zu ref im Frame von ref (waagrecht gedreht um dessen Gierwinkel)."""
        adr = self.cube_qadr[self.scene.cubes[ref]]
        w, x, y, z = data.qpos[adr + 3 : adr + 7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        d = self.cube_xyz(data, obj)[:2] - self.cube_xyz(data, ref)[:2]
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])

    def step_target(self, data, k: int) -> np.ndarray:
        """Zielposition der Objektmitte in Schritt k."""
        obj, kind, ref = self.steps[k]
        hz = self.half(obj)[2]
        if kind == "zone":
            return np.array([*self.zones[ref][:2], hz])
        if kind == "near":
            r = self.cube_xyz(data, ref)
            off = self.near[k][0]
            return np.array([r[0] + off[0], r[1] + off[1], hz])
        return self.cube_xyz(data, ref) + np.array([0.0, 0.0, self.half(ref)[2] + hz])

    def step_done(self, data, k: int) -> bool:
        obj, kind, ref = self.steps[k]
        p = self.cube_xyz(data, obj)
        hz = self.half(obj)[2]
        if kind in ("zone", "near"):
            t = self.step_target(data, k)
            return bool(np.linalg.norm(p[:2] - t[:2]) < self.zone_tol and p[2] < hz + 0.01)
        r = self.cube_xyz(data, ref)
        if abs(p[2] - r[2] - self.half(ref)[2] - hz) >= 0.01:
            return False
        if np.allclose(self.half(ref), CUBE_HALF):  # Würfel auf Würfel: wie bisher kreisförmig
            return bool(np.linalg.norm(p[:2] - r[:2]) < self.on_tol)
        return bool((np.abs(self.on_offset(data, obj, ref)) < self.on_tolerance(obj, ref)).all())

    def update_progress(self, data) -> int:
        while self.progress < len(self.steps) and self.step_done(data, self.progress):
            self.progress += 1
        return self.progress

    def current_step(self, data) -> int:
        """Aktueller Schritt (der erste der Reihe nach noch nicht erreichte; nach dem letzten: der letzte)."""
        return min(self.update_progress(data), len(self.steps) - 1)

    def metrics(self, data):
        self._update_near_discs(data)
        k = self.current_step(data)
        self.goal = self.step_target(data, k)
        obj = self.scene.cubes[self.steps[k][0]]
        return {"steps_done": int(self.progress), "current_step": int(k),
                "dist_cube_goal": float(np.linalg.norm(self.cube_pos(data, obj) - self.goal))}  # fmt: skip

    def success(self, data):
        if self.update_progress(data) < len(self.steps) or not all(self.step_done(data, k) for k in self.final_steps):
            return False
        return not any(self.fingers_touch(data, c) for c in self.scene.cubes)

    def reward(self, data):
        return float(self.update_progress(data)) + 5.0 * float(self.success(data))


TASKS: dict[str, type[Task]] = {t.name: t for t in (ReachTask, PickPlaceTask, StackTask)}
SPEC_COLORS = ("red", "blue", "yellow", "orange", "purple", "green", "cyan", "pink", "brown", "white")
NEAR_MIN, NEAR_MAX = 0.065, 0.15  # Abstand der Würfelmitten bei "near" [m] (5-cm-Würfel berühren sich nicht)


def spec_task_desc(n_cubes: int, steps: list, sizes: list | None = None) -> dict:
    """Beschreibung einer Mehrschritt-Aufgabe (JSON-tauglich, z. B. für Arbeitsprozesse). steps: je Schritt
    {"obj": i, "goal": "zone" | "on" | "near", "ref": j}; bei "zone" ist ref optional (Scheiben der Reihe nach), bei
    "near" gehört "offset": [dx, dy] dazu (Ziel relativ zum Bezugswürfel; Betrag auf NEAR_MIN…NEAR_MAX begrenzt,
    damit sich die Würfel nicht überlappen). sizes: je Objekt halbe Kantenlängen [hx, hy, hz] oder None (= 5-cm-Würfel),
    z. B. eine flache Unterlage, auf die gestellt wird."""
    sizes_out = None
    if sizes is not None and any(s for s in sizes):
        if len(sizes) != n_cubes:
            raise ValueError(f"sizes: {len(sizes)} Einträge für {n_cubes} Objekte")
        sizes_out = []
        for s in sizes:
            if s and (len(s) != 3 or min(float(v) for v in s) <= 0):
                raise ValueError(f"sizes: halbe Kantenlängen [hx, hy, hz] > 0 erwartet, nicht {s!r}")
            sizes_out.append([round(float(v), 4) for v in s] if s else None)
    out, z = [], 0
    for s in steps:
        if s["goal"] == "zone":
            ref = s.get("ref")
            out.append({"obj": int(s["obj"]), "goal": "zone", "ref": int(ref) if ref is not None else z})
            z += 1
        elif s["goal"] == "on":
            out.append({"obj": int(s["obj"]), "goal": "on", "ref": int(s["ref"])})
        elif s["goal"] == "near":
            off = np.asarray(s.get("offset") or [NEAR_MIN, 0.0], float)
            d = float(np.linalg.norm(off))
            off = off / d * float(np.clip(d, NEAR_MIN, NEAR_MAX)) if d > 1e-6 else np.array([NEAR_MIN, 0.0])
            out.append({"obj": int(s["obj"]), "goal": "near", "ref": int(s["ref"]),
                        "offset": [round(float(v), 4) for v in off]})  # fmt: skip
        else:
            raise ValueError(f"Unbekanntes Schrittziel {s['goal']!r} (zone | on | near)")
    if not 1 <= n_cubes <= len(SPEC_COLORS):
        raise ValueError(f"1 bis {len(SPEC_COLORS)} Würfel möglich, nicht {n_cubes}")
    desc = {"name": "spec", "cubes": int(n_cubes), "steps": out}
    if sizes_out is not None:
        desc["sizes"] = sizes_out
    return desc


def make_task_class(task) -> type[Task]:
    """Aufgabenklasse aus einem Namen (TASKS) oder einer Beschreibung {"name": "spec", "cubes": n, "steps": […]}."""
    if isinstance(task, str):
        if task not in TASKS:
            raise ValueError(f"Unbekannte Aufgabe '{task}', verfügbar: {list(TASKS)} oder eine Mehrschritt-Beschreibung")
        return TASKS[task]
    if isinstance(task, dict) and task.get("name") == "spec":
        desc = spec_task_desc(task["cubes"], task["steps"], task.get("sizes"))
        steps = tuple((s["obj"], s["goal"], s["ref"]) for s in desc["steps"])
        zones = max([s[2] + 1 for s in steps if s[1] == "zone"], default=0)
        near = {}
        for k, s in enumerate(desc["steps"]):
            if s["goal"] == "near":
                near[k] = (tuple(s["offset"]), zones + len(near))
        sizes = tuple(tuple(s) if s else () for s in desc.get("sizes") or ())
        scene = SceneConfig(cubes=SPEC_COLORS[: desc["cubes"]], zones=zones + len(near), sizes=sizes)
        return type("SpecTaskInstance", (SpecTask,), {"scene": scene, "steps": steps, "near": near,
                                                      "horizon": 200 * len(steps)})  # fmt: skip
    raise ValueError(f"Aufgabe nicht erkannt: {task!r}")
