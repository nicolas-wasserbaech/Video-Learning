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


TASKS: dict[str, type[Task]] = {t.name: t for t in (ReachTask, PickPlaceTask, StackTask)}
