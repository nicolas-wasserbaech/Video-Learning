"""Szenenaufbau per MjSpec: Franka Panda am Tisch mit Würfeln, Zielzone und Kameras.

Konventionen:
- Weltursprung = Roboterbasis, Tischoberfläche bei z = 0.
- Quaternionen im MuJoCo-Format (w, x, y, z).
- Roboterelemente tragen das Präfix "panda/" (z. B. Site "panda/tcp" mittig zwischen den Fingerspitzen).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from vidlearn.paths import require_panda

CUBE_HALF = 0.025  # 5-cm-Würfel
TCP_OFFSET = 0.1034  # Abstand Hand-Body → Mitte der Fingerspitzen
CUBE_COLORS = {
    "red": (0.85, 0.15, 0.15, 1.0),
    "blue": (0.15, 0.35, 0.85, 1.0),
    "yellow": (0.95, 0.8, 0.1, 1.0),
    "orange": (0.95, 0.5, 0.1, 1.0),
    "purple": (0.55, 0.25, 0.75, 1.0),
    "green": (0.2, 0.65, 0.3, 1.0),
    "cyan": (0.2, 0.75, 0.85, 1.0),
    "pink": (0.95, 0.55, 0.75, 1.0),
    "brown": (0.5, 0.32, 0.18, 1.0),
    "white": (0.92, 0.92, 0.92, 1.0),
}
PREFIX = "panda/"  # Namenspräfix aller Roboterelemente im kompilierten Modell
ARM_JOINTS = tuple(f"{PREFIX}joint{i}" for i in range(1, 8))
FINGER_JOINTS = (f"{PREFIX}finger_joint1", f"{PREFIX}finger_joint2")
FINGER_BODIES = (f"{PREFIX}left_finger", f"{PREFIX}right_finger")
ARM_ACTUATORS = tuple(f"{PREFIX}actuator{i}" for i in range(1, 8))
GRIPPER_ACTUATOR = f"{PREFIX}actuator8"
TCP_SITE = f"{PREFIX}tcp"
WRIST_CAMERA = f"{PREFIX}wrist"
# Klassische "ready"-Pose: Greifer zeigt senkrecht nach unten, ca. 0,5 m über dem Tisch.
HOME_QPOS = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
# Der Menagerie-Greiferregler klemmt nur mit ca. 2,5 N (realer Franka-Greifer: ~70 N).
# Verstärkung der Regelparameter, damit gegriffene Objekte beim Anheben nicht herausrutschen.
GRIPPER_GAIN_SCALE = 5.0

_BASE_XML = """
<mujoco model="vidlearn_tabletop">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="1280" offheight="720" azimuth="150" elevation="-25"/>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
  </visual>
  <statistic center="0.4 0 0.15" extent="0.9"/>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="floor_tex" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4"
             rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="floor_mat" texture="floor_tex" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
    <material name="table_mat" rgba="0.62 0.48 0.34 1"/>
    <material name="leg_mat" rgba="0.25 0.25 0.25 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true" diffuse="0.5 0.5 0.5"/>
    <light pos="1.5 1.0 2.5" dir="-0.5 -0.3 -1" diffuse="0.3 0.3 0.3"/>
    <geom name="floor" type="plane" size="0 0 0.05" pos="0 0 -0.75" material="floor_mat"/>
    <geom name="table" type="box" pos="0.35 0 -0.025" size="0.55 0.6 0.025" material="table_mat"/>
    <geom name="leg1" type="box" pos="-0.15 0.55 -0.39" size="0.025 0.025 0.34" material="leg_mat"/>
    <geom name="leg2" type="box" pos="-0.15 -0.55 -0.39" size="0.025 0.025 0.34" material="leg_mat"/>
    <geom name="leg3" type="box" pos="0.85 0.55 -0.39" size="0.025 0.025 0.34" material="leg_mat"/>
    <geom name="leg4" type="box" pos="0.85 -0.55 -0.39" size="0.025 0.025 0.34" material="leg_mat"/>
  </worldbody>
</mujoco>
"""


@dataclass(frozen=True)
class SceneConfig:
    cubes: tuple[str, ...] = ("red",)
    target_zone: bool = False  # grüne Zielscheibe auf dem Tisch (Mocap, verschiebbar)
    reach_marker: bool = False  # schwebende Zielkugel für Reach-Aufgaben (Mocap)
    zones: int = 0  # weitere Zielscheiben "zone_0", "zone_1", … (Mehrschritt-Aufgaben)
    # halbe Kantenlängen (hx, hy, hz) je Objekt in der Reihenfolge von `cubes`; fehlend/leer = 5-cm-Würfel. So stehen
    # gemessene Stellvertreter in der Szene, z. B. eine flache Verpackung als Unterlage.
    sizes: tuple = ()

    def half(self, i: int) -> tuple[float, float, float]:
        s = self.sizes[i] if i < len(self.sizes) else None
        return tuple(float(v) for v in s) if s else (CUBE_HALF, CUBE_HALF, CUBE_HALF)


def lookat_quat(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Quaternion einer Kamera an `pos`, die auf `target` blickt (MuJoCo-Kameras blicken entlang -z)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    mat = np.column_stack([x, y, -f]).reshape(-1)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat)
    return quat


def _load_panda() -> mujoco.MjSpec:
    panda = mujoco.MjSpec.from_file(str(require_panda()))
    for key in list(panda.keys):  # Keyframes passen nach dem Hinzufügen der Würfel nicht mehr
        panda.delete(key)
    for body in panda.bodies:
        if body.name and body.name != "world":
            body.gravcomp = 1.0  # Gravitationskompensation wie beim echten Panda-Controller
    grip = panda.actuator("actuator8")
    grip.gainprm[0] *= GRIPPER_GAIN_SCALE
    grip.biasprm[1] *= GRIPPER_GAIN_SCALE
    grip.biasprm[2] *= GRIPPER_GAIN_SCALE
    hand = panda.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.006, 0, 0], rgba=[1, 0.5, 0, 0.6], group=4)
    hand.add_camera(
        name="wrist",
        pos=[0.085, 0.0, 0.05],
        quat=lookat_quat([0.085, 0.0, 0.05], [0.0, 0.0, 0.22], up=(1.0, 0.0, 0.0)),
        fovy=75,
    )
    return panda


def build_spec(cfg: SceneConfig = SceneConfig()) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_string(_BASE_XML)
    world = spec.worldbody

    frame = world.add_frame()
    spec.attach(_load_panda(), frame=frame, prefix=PREFIX)

    for i, color in enumerate(cfg.cubes):
        half = cfg.half(i)
        body = world.add_body(name=f"cube_{color}", pos=[0.5, 0.0, half[2]])
        body.add_freejoint(name=f"cube_{color}_joint")
        body.add_geom(
            name=f"cube_{color}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(half),
            rgba=CUBE_COLORS[color],
            mass=max(0.05, 0.1 * (half[0] * half[1] * half[2]) / CUBE_HALF**3),  # Dichte wie der 5-cm-Würfel
            condim=4,
            friction=[1.0, 0.005, 0.0001],
        )

    if cfg.target_zone:
        zone = world.add_body(name="target_zone", mocap=True, pos=[0.5, 0.2, 0.0])
        zone.add_geom(
            name="target_zone_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.05, 0.0008, 0],
            pos=[0, 0, 0.0008],
            rgba=[0.1, 0.8, 0.2, 0.6],
            contype=0,
            conaffinity=0,
        )

    for i in range(cfg.zones):
        zone = world.add_body(name=f"zone_{i}", mocap=True, pos=[0.5, 0.2 - 0.12 * i, 0.0])
        zone.add_geom(
            name=f"zone_{i}_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.05, 0.0008, 0],
            pos=[0, 0, 0.0008],
            rgba=[0.1, 0.8, 0.2, 0.6],
            contype=0,
            conaffinity=0,
        )

    if cfg.reach_marker:
        marker = world.add_body(name="reach_target", mocap=True, pos=[0.5, 0.0, 0.3])
        marker.add_geom(
            name="reach_target_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.02, 0, 0],
            rgba=[0.1, 0.8, 0.2, 0.5],
            contype=0,
            conaffinity=0,
        )

    # Dritte-Person-Perspektive (ähnlich einer Videoaufnahme) und Draufsicht.
    front_pos = [1.55, 0.0, 0.75]
    world.add_camera(name="front", pos=front_pos, quat=lookat_quat(front_pos, [0.3, 0.0, 0.22]), fovy=50)
    side_pos = [0.45, -1.45, 0.7]
    world.add_camera(name="side", pos=side_pos, quat=lookat_quat(side_pos, [0.35, 0.0, 0.25]), fovy=50)
    # Steil von oben (≈ 57°) von der gegenüberliegenden Tischseite, Roboter am oberen Bildrand – passt zu
    # Draufsicht-Videos (Person oben im Bild), ohne dass der Arm den Arbeitsbereich verdeckt.
    over_pos = [1.0, 0.0, 0.85]
    world.add_camera(name="overhead", pos=over_pos, quat=lookat_quat(over_pos, [0.45, 0.0, 0.0]), fovy=50)
    top_pos = [0.45, 0.0, 1.3]
    world.add_camera(name="top", pos=top_pos, quat=lookat_quat(top_pos, [0.45, 0.0, 0.0], up=(1.0, 0.0, 0.0)), fovy=45)
    return spec


def build_model(cfg: SceneConfig = SceneConfig()) -> mujoco.MjModel:
    return build_spec(cfg).compile()
