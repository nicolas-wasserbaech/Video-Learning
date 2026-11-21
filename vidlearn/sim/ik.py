"""Damped-Least-Squares-IK für den Panda-Arm (nur NumPy + MuJoCo).

Die IK rechnet auf einer eigenen MjData-Kopie, damit die laufende Simulation nicht verändert wird.
Quaternionen im MuJoCo-Format (w, x, y, z).
"""

from __future__ import annotations

import mujoco
import numpy as np

from vidlearn.sim.scene import ARM_JOINTS, HOME_QPOS, TCP_SITE


# ---------------------------------------------------------------- Quaternion-Helfer
def quat_normalize(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if n < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


def quat_mul(a, b) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def quat_conj(q) -> np.ndarray:
    q = np.asarray(q, float)
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_from_axis_angle(rotvec) -> np.ndarray:
    rotvec = np.asarray(rotvec, float)
    angle = np.linalg.norm(rotvec)
    if angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = rotvec / angle
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])


def quat_error(target, current) -> np.ndarray:
    """Rotationsfehler als Achse-Winkel-Vektor im Weltframe (target * current^-1)."""
    dq = quat_mul(target, quat_conj(current))
    if dq[0] < 0:  # kürzeren Weg nehmen
        dq = -dq
    err = np.zeros(3)
    mujoco.mju_quat2Vel(err, dq, 1.0)
    return err


def quat_slerp(a, b, t: float) -> np.ndarray:
    a, b = quat_normalize(a), quat_normalize(b)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        return quat_normalize(a + t * (b - a))
    theta = np.arccos(dot)
    return (np.sin((1 - t) * theta) * a + np.sin(t * theta) * b) / np.sin(theta)


def mat_to_quat(mat) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat, float).reshape(-1))
    return q


def topdown_quat(yaw: float) -> np.ndarray:
    """Greifer zeigt senkrecht nach unten; Hand-x-Achse in Richtung `yaw` (Finger schließen senkrecht dazu).

    yaw = 0 entspricht der Orientierung der Home-Pose.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    x = [c, s, 0.0]
    y = [s, -c, 0.0]
    z = [0.0, 0.0, -1.0]
    return mat_to_quat(np.column_stack([x, y, z]))


# ---------------------------------------------------------------- IK
class DiffIK:
    def __init__(
        self,
        model: mujoco.MjModel,
        site: str = TCP_SITE,
        joints: tuple[str, ...] = ARM_JOINTS,
        damping: float = 0.05,
        rot_weight: float = 0.5,
        nullspace_gain: float = 0.05,
        max_step: float = 0.2,
        q_rest: np.ndarray = HOME_QPOS,
    ):
        self.model = model
        self.data = mujoco.MjData(model)  # Scratch-Daten nur für Kinematik
        self.site_id = model.site(site).id
        jids = [model.joint(j).id for j in joints]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.lo = model.jnt_range[jids, 0].copy()
        self.hi = model.jnt_range[jids, 1].copy()
        self.damping = damping
        self.rot_weight = rot_weight
        self.nullspace_gain = nullspace_gain
        self.max_step = max_step
        self.q_rest = np.asarray(q_rest, float)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def forward(self, q) -> tuple[np.ndarray, np.ndarray]:
        """TCP-Pose (Position, Quaternion) für Gelenkwinkel q."""
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        pos = self.data.site_xpos[self.site_id].copy()
        quat = mat_to_quat(self.data.site_xmat[self.site_id])
        return pos, quat

    def solve(
        self,
        target_pos,
        target_quat,
        q_init,
        max_iters: int = 100,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
    ) -> tuple[np.ndarray, float, float]:
        """Iterative IK. Gibt (q, Positionsfehler [m], Rotationsfehler [rad]) zurück."""
        q = np.clip(np.asarray(q_init, float).copy(), self.lo, self.hi)
        target_pos = np.asarray(target_pos, float)
        target_quat = quat_normalize(target_quat)
        pos_err = rot_err = np.inf
        for _ in range(max_iters):
            pos, quat = self.forward(q)
            e_p = target_pos - pos
            e_r = quat_error(target_quat, quat)
            pos_err, rot_err = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
            if pos_err < pos_tol and rot_err < rot_tol:
                break
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            J = np.vstack([self._jacp[:, self.dadr], self.rot_weight * self._jacr[:, self.dadr]])
            e = np.concatenate([e_p, self.rot_weight * e_r])
            JJt = J @ J.T + (self.damping**2) * np.eye(6)
            J_pinv = J.T @ np.linalg.solve(JJt, np.eye(6))
            dq = J_pinv @ e
            # Nullraum: Ellbogen in Richtung Ruhepose ziehen, ohne die TCP-Pose zu stören.
            dq += (np.eye(len(q)) - J_pinv @ J) @ (self.nullspace_gain * (self.q_rest - q))
            n = np.linalg.norm(dq)
            if n > self.max_step:
                dq *= self.max_step / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q, pos_err, rot_err
