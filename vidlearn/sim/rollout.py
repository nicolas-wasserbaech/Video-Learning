"""Trajektorie in der Umgebung ausführen und bewerten (gemeinsam genutzt von Demo- und Player-Skript)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vidlearn.sim.trajectory import Trajectory


@dataclass
class RolloutResult:
    success: bool
    steps: int
    duration_s: float
    tracking_err_mean: float | None = None  # mittlerer Abstand Soll-TCP ↔ Ist-TCP [m] (nur ee_abs)
    tracking_err_max: float | None = None
    final_info: dict = field(default_factory=dict)
    aborted: bool = False  # Viewer wurde vorzeitig geschlossen

    def summary(self) -> str:
        parts = [f"Erfolg: {'JA' if self.success else 'nein'}", f"Schritte: {self.steps}", f"Dauer: {self.duration_s:.2f} s"]
        if self.tracking_err_mean is not None:
            parts.append(f"TCP-Fehler Ø {self.tracking_err_mean * 1000:.1f} mm / max {self.tracking_err_max * 1000:.1f} mm")
        if self.aborted:
            parts.append("(abgebrochen)")
        return " | ".join(parts)


def run_trajectory(
    env,
    traj: Trajectory,
    hold_s: float = 1.0,
    record: list | None = None,
    record_camera: str = "front",
    collect_obs: list | None = None,
    show_plan: bool = True,
) -> RolloutResult:
    """Spielt `traj` ab (env muss bereits zurückgesetzt sein) und hält danach die letzte Aktion `hold_s` Sekunden.

    record:      Liste, an die gerenderte Frames (RGB) angehängt werden
    collect_obs: Liste, an die die Beobachtung *vor* jeder Aktion angehängt wird (für Datensätze)
    """
    if traj.control_mode != env.control_mode:
        raise ValueError(f"Trajektorie ist '{traj.control_mode}', Umgebung erwartet '{env.control_mode}'")
    if abs(traj.dt - env.dt) > 1e-9:
        traj = traj.resample(env.dt)

    plan_pos = traj.tcp_positions()
    if show_plan and plan_pos is not None:
        env.overlay.set_planned(plan_pos)

    human = env.render_mode == "human"
    hold_steps = int(round(hold_s / env.dt))
    hold_action = traj.actions[-1]
    if traj.control_mode == "ee_delta":  # Halten = keine Bewegung, Greiferzustand beibehalten
        hold_action = np.zeros_like(hold_action)
        hold_action[-1] = traj.actions[-1, -1]

    errors = []
    info: dict = {}
    obs = env.unwrapped._get_obs() if collect_obs is not None else None
    aborted = False
    for t in range(len(traj) + hold_steps):
        action = traj.actions[t] if t < len(traj) else hold_action
        if collect_obs is not None and t < len(traj):
            collect_obs.append(obs)
        obs, _, terminated, truncated, info = env.step(action)
        if plan_pos is not None and t < len(traj):
            errors.append(float(np.linalg.norm(obs["tcp_pos"] - plan_pos[t])))
        if record is not None:
            record.append(env.render_rgb(record_camera))
        if human and not env.viewer_running:
            aborted = True
            break
        if terminated or truncated:
            break

    return RolloutResult(
        success=bool(info.get("is_success", False)),
        steps=env.step_count,
        duration_s=env.step_count * env.dt,
        tracking_err_mean=float(np.mean(errors)) if errors else None,
        tracking_err_max=float(np.max(errors)) if errors else None,
        final_info=info,
        aborted=aborted,
    )


def save_video(frames: list, path: str | Path, fps: float) -> Path:
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    ph, pw = h % 2, w % 2  # H.264 (yuv420p) braucht gerade Bildmaße
    if ph or pw:
        frames = [np.pad(f, ((0, ph), (0, pw), (0, 0)), mode="edge") for f in frames]
    imageio.mimwrite(path, frames, fps=fps, macro_block_size=1)
    return path
