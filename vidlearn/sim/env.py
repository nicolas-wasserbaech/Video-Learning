"""Gymnasium-Umgebung: Franka Panda am Tisch.

Steuermodi (`control_mode`), Greifer jeweils als letzter Wert in [0, 1] (0 = offen, 1 = geschlossen):
- "joint_pos": 7 Gelenkziele [rad] + Greifer                      → Aktion (8,)
- "ee_abs":    TCP-Position [m] (3) + Quaternion wxyz (4) + Greifer → Aktion (8,)
               Hauptschnittstelle für aus Videos abgeleitete Hand-/Greiferbahnen.
- "ee_delta":  Δ-Position [m] (3) + Δ-Rotation Achse-Winkel [rad] (3) + Greifer → Aktion (7,)
               relativ zur aktuellen TCP-Pose (Weltframe), z. B. für RL-Policies.
"""

from __future__ import annotations

import queue
import time

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from vidlearn.sim.ik import DiffIK, mat_to_quat, quat_from_axis_angle, quat_mul, quat_normalize
from vidlearn.sim.scene import (
    ARM_ACTUATORS,
    ARM_JOINTS,
    FINGER_JOINTS,
    GRIPPER_ACTUATOR,
    HOME_QPOS,
    TCP_SITE,
    WRIST_CAMERA,
    build_model,
)
from vidlearn.sim.tasks import make_task_class
from vidlearn.sim.viz import Overlay

CONTROL_MODES = ("joint_pos", "ee_abs", "ee_delta")
CAMERA_ALIASES = {"wrist": WRIST_CAMERA}


class TabletopEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(
        self,
        task: str | dict = "pick_place",
        control_mode: str = "ee_abs",
        render_mode: str | None = None,
        control_hz: float = 20.0,
        max_steps: int | None = -1,
        image_obs: bool = False,
        image_size: tuple[int, int] = (224, 224),
        image_cameras: tuple[str, ...] = ("front", "wrist"),
        render_camera: str = "front",
        render_size: tuple[int, int] = (480, 640),
        max_joint_speed: float = 2.0,
        terminate_on_success: bool = False,
    ):
        if control_mode not in CONTROL_MODES:
            raise ValueError(f"Unbekannter Steuermodus '{control_mode}', verfügbar: {CONTROL_MODES}")
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"Unbekannter render_mode '{render_mode}'")

        task_cls = make_task_class(task)  # Name (TASKS) oder Mehrschritt-Beschreibung (tasks.spec_task_desc)
        self.task_name = task if isinstance(task, str) else task_cls.name
        self.task_desc = task
        self.control_mode = control_mode
        self.render_mode = render_mode
        self.model = build_model(task_cls.scene)
        self.data = mujoco.MjData(self.model)
        self.task = task_cls(self.model)
        self.ik = DiffIK(self.model)

        self.n_substeps = max(1, round(1.0 / (control_hz * self.model.opt.timestep)))
        self.dt = self.n_substeps * self.model.opt.timestep
        self.metadata = {**self.metadata, "render_fps": int(round(1.0 / self.dt))}
        self.max_steps = task_cls.horizon if max_steps == -1 else max_steps
        self.max_joint_step = max_joint_speed * self.dt
        self.terminate_on_success = terminate_on_success

        m = self.model
        self._arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self._arm_dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM_JOINTS])
        self._finger_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in FINGER_JOINTS])
        self._arm_act = np.array([m.actuator(a).id for a in ARM_ACTUATORS])
        self._grip_act = m.actuator(GRIPPER_ACTUATOR).id
        self._grip_max = m.actuator_ctrlrange[self._grip_act, 1]
        # Zeitkonstante der Positionsregler (kv/kp); dient als Geschwindigkeits-Feedforward gegen Nachlauf.
        self._servo_tau = m.actuator_biasprm[self._arm_act, 2] / m.actuator_biasprm[self._arm_act, 1]
        self._ctrl_lo = m.actuator_ctrlrange[self._arm_act, 0]
        self._ctrl_hi = m.actuator_ctrlrange[self._arm_act, 1]
        self._tcp_id = m.site(TCP_SITE).id
        self._q_lo, self._q_hi = self.ik.lo, self.ik.hi

        # --- Aktionsraum
        if control_mode == "joint_pos":
            lo, hi = np.append(self._q_lo, 0.0), np.append(self._q_hi, 1.0)
        elif control_mode == "ee_abs":
            lo = np.array([-0.3, -0.9, -0.05, -1, -1, -1, -1, 0.0])
            hi = np.array([1.0, 0.9, 1.2, 1, 1, 1, 1, 1.0])
        else:
            lo = np.array([-0.05] * 3 + [-0.3] * 3 + [0.0])
            hi = np.array([0.05] * 3 + [0.3] * 3 + [1.0])
        self.action_space = spaces.Box(lo.astype(np.float32), hi.astype(np.float32), dtype=np.float32)

        # --- Beobachtungsraum
        self.image_obs = image_obs
        self.image_size = image_size
        self.image_cameras = tuple(image_cameras)
        inf = np.inf
        obs = {
            "qpos": spaces.Box(self._q_lo.astype(np.float32), self._q_hi.astype(np.float32), dtype=np.float32),
            "qvel": spaces.Box(-inf, inf, (7,), np.float32),
            "gripper_width": spaces.Box(0.0, 0.1, (1,), np.float32),
            "tcp_pos": spaces.Box(-inf, inf, (3,), np.float32),
            "tcp_quat": spaces.Box(-1.0, 1.0, (4,), np.float32),
            "goal": spaces.Box(-inf, inf, (3,), np.float32),
        }
        if self.task.scene.cubes:
            obs["object_poses"] = spaces.Box(-inf, inf, (len(self.task.scene.cubes), 7), np.float32)
            # halbe Kanten je Objekt (5-cm-Würfel oder Quader aus SceneConfig.sizes) – fest je Aufgabe
            self._object_half = np.array([self.task.scene.half(i) for i in range(len(self.task.scene.cubes))], np.float32)
            obs["object_half"] = spaces.Box(0.0, 1.0, self._object_half.shape, np.float32)  # halbe Kanten in m
        if image_obs:
            h, w = image_size
            for cam in self.image_cameras:
                obs[f"image_{cam}"] = spaces.Box(0, 255, (h, w, 3), np.uint8)
        self.observation_space = spaces.Dict(obs)

        # --- Rendering
        self.render_camera = render_camera
        self.render_size = render_size
        self.overlay = Overlay()
        self.speed = 1.0  # Abspielgeschwindigkeit im human-Modus
        self.viewer = None
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._wall_t0 = None
        self._sim_t0 = 0.0
        self.status_text = ""  # zusätzliche Zeilen "Name=Wert" für die Textanzeige im Viewer
        self.paused = False  # Leertaste im Viewer
        self.key_queue: queue.SimpleQueue[int] = queue.SimpleQueue()  # weitere Tastendrücke für Skripte

        self.q_cmd = HOME_QPOS.copy()
        self.grip_cmd = 0.0
        self.step_count = 0

    # ------------------------------------------------------------------ Gymnasium-API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self._arm_qadr] = HOME_QPOS
        d.qpos[self._finger_qadr] = 0.04
        self.q_cmd = HOME_QPOS.copy()
        self.grip_cmd = 0.0
        self._apply_ctrl()
        self.task.reset(d, self.np_random, options)
        mujoco.mj_forward(m, d)
        for _ in range(50):  # Kontakte setzen lassen
            mujoco.mj_step(m, d)
        self.step_count = 0
        self.overlay.clear()
        self._wall_t0 = None
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._get_info()

    def step(self, action):
        action = np.asarray(action, dtype=float)
        q_target, grip = self._action_to_joint_targets(action)
        dq = np.clip(q_target - self.q_cmd, -self.max_joint_step, self.max_joint_step)
        q_prev = self.q_cmd
        self.q_cmd = np.clip(self.q_cmd + dq, self._q_lo, self._q_hi)
        self.grip_cmd = float(np.clip(grip, 0.0, 1.0))
        # Sollwert innerhalb des Steuerschritts linear interpolieren + Geschwindigkeits-Feedforward.
        feedforward = self._servo_tau * (self.q_cmd - q_prev) / self.dt
        for i in range(self.n_substeps):
            alpha = (i + 1) / self.n_substeps
            self._apply_ctrl(q_prev + alpha * (self.q_cmd - q_prev) + feedforward)
            mujoco.mj_step(self.model, self.data)
        self._apply_ctrl()
        self.step_count += 1

        self.overlay.add_trace(self.data.site_xpos[self._tcp_id])
        obs, info = self._get_obs(), self._get_info()
        reward = float(self.task.reward(self.data))
        terminated = bool(self.terminate_on_success and info["is_success"])
        truncated = bool(self.max_steps is not None and self.step_count >= self.max_steps)
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            self._render_human()
            return None
        if self.render_mode == "rgb_array":
            return self.render_rgb(self.render_camera, self.render_size)
        return None

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()

    # ------------------------------------------------------------------ Hilfsfunktionen
    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.site_xpos[self._tcp_id].copy(), mat_to_quat(self.data.site_xmat[self._tcp_id])

    def gripper_width(self) -> float:
        return float(self.data.qpos[self._finger_qadr].sum())

    def is_success(self) -> bool:
        return bool(self.task.success(self.data))

    @property
    def viewer_running(self) -> bool:
        return self.viewer is not None and self.viewer.is_running()

    def _action_to_joint_targets(self, a: np.ndarray) -> tuple[np.ndarray, float]:
        if self.control_mode == "joint_pos":
            return np.clip(a[:7], self._q_lo, self._q_hi), a[7]
        if self.control_mode == "ee_abs":
            pos, quat, grip = a[:3], quat_normalize(a[3:7]), a[7]
            self.overlay.target = pos.copy()
            q, _, _ = self.ik.solve(pos, quat, self.q_cmd, max_iters=15)
            return q, grip
        # ee_delta: relativ zur aktuellen (gemessenen) TCP-Pose
        dpos = np.clip(a[:3], self.action_space.low[:3], self.action_space.high[:3])
        drot = np.clip(a[3:6], self.action_space.low[3:6], self.action_space.high[3:6])
        pos, quat = self.tcp_pose()
        target_pos = pos + dpos
        target_quat = quat_mul(quat_from_axis_angle(drot), quat)
        self.overlay.target = target_pos.copy()
        q, _, _ = self.ik.solve(target_pos, target_quat, self.data.qpos[self._arm_qadr], max_iters=15)
        return q, a[6]

    def _apply_ctrl(self, q: np.ndarray | None = None) -> None:
        q = self.q_cmd if q is None else q
        self.data.ctrl[self._arm_act] = np.clip(q, self._ctrl_lo, self._ctrl_hi)
        self.data.ctrl[self._grip_act] = self._grip_max * (1.0 - self.grip_cmd)

    def _get_obs(self) -> dict:
        d = self.data
        pos, quat = self.tcp_pose()
        obs = {
            "qpos": d.qpos[self._arm_qadr].astype(np.float32),
            "qvel": d.qvel[self._arm_dadr].astype(np.float32),
            "gripper_width": np.array([self.gripper_width()], np.float32),
            "tcp_pos": pos.astype(np.float32),
            "tcp_quat": quat.astype(np.float32),
            "goal": self.task.goal.astype(np.float32),
        }
        if self.task.scene.cubes:
            obs["object_poses"] = np.stack(
                [d.qpos[self.task.cube_qadr[c] : self.task.cube_qadr[c] + 7] for c in self.task.scene.cubes]
            ).astype(np.float32)
            obs["object_half"] = self._object_half.copy()
        if self.image_obs:
            for cam in self.image_cameras:
                obs[f"image_{cam}"] = self.render_rgb(cam, self.image_size, overlay=False)
        return obs

    def _get_info(self) -> dict:
        return {"is_success": self.is_success(), "step": self.step_count, **self.task.metrics(self.data)}

    # ------------------------------------------------------------------ Rendering
    def render_rgb(self, camera: str = "front", size: tuple[int, int] | None = None, overlay: bool = True) -> np.ndarray:
        h, w = size or self.render_size
        r = self._renderers.get((h, w))
        if r is None:
            r = mujoco.Renderer(self.model, height=h, width=w)
            self._renderers[(h, w)] = r
        r.update_scene(self.data, camera=CAMERA_ALIASES.get(camera, camera))
        if overlay:
            self.overlay.draw(r.scene)
        return r.render().copy()

    def _render_human(self) -> None:
        if self.viewer is None:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(
                self.model, self.data, key_callback=self._on_key, show_left_ui=False, show_right_ui=False
            )
            with self.viewer.lock():
                self.viewer.cam.lookat[:] = [0.4, 0.0, 0.15]
                self.viewer.cam.distance = 1.6
                self.viewer.cam.azimuth = 150
                self.viewer.cam.elevation = -25
        if not self.viewer.is_running():
            return
        # Echtzeit-Takt (über self.speed skalierbar)
        now = time.perf_counter()
        if self._wall_t0 is None:
            self._wall_t0, self._sim_t0 = now, self.data.time
        lag = (self.data.time - self._sim_t0) / max(self.speed, 1e-3) - (now - self._wall_t0)
        if lag > 0:
            time.sleep(lag)
        elif lag < -0.25:  # zu weit hinterher → Takt neu setzen statt aufzuholen
            self._wall_t0, self._sim_t0 = time.perf_counter(), self.data.time
        self._sync_viewer()
        if self.paused:
            while self.paused and self.viewer.is_running():
                time.sleep(0.03)
                self._sync_viewer()
            self._wall_t0, self._sim_t0 = time.perf_counter(), self.data.time

    def _sync_viewer(self) -> None:
        rows = [
            ("Aufgabe", self.task_name),
            ("Schritt", str(self.step_count)),
            ("Zeit", f"{self.step_count * self.dt:.2f} s"),
            ("Erfolg", "JA" if self.is_success() else "nein"),
        ]
        rows += [tuple(line.split("=", 1)) for line in self.status_text.splitlines() if "=" in line]
        if self.paused:
            rows.append(("", "PAUSE (Leertaste)"))
        with self.viewer.lock():
            scn = self.viewer.user_scn
            scn.ngeom = 0
            self.overlay.draw(scn)
            left, right = "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)
            self.viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
        self.viewer.sync()

    def _on_key(self, keycode: int) -> None:  # läuft im Viewer-Thread
        if keycode == 32:  # Leertaste
            self.paused = not self.paused
        else:
            self.key_queue.put(keycode)
