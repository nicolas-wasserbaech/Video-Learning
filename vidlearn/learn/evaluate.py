"""Auswertung im geschlossenen Regelkreis auf ungesehenen Seeds, optional mit Störungen.

Agenten (alle erzeugen ee_abs-Aktionen):
    bc         gelernte Policy (policy.BCAgent)
    transfer   objektbezogen umgerechnete Videobahn, beim Reset aus der Beobachtung geplant, dann offen abgespielt
    replay     Videobahn unverändert abgespielt (scheitert in fremden Szenen – "Gegenprobe")
    scripted   programmierter Experte (offen abgespielt, kennt den wahren Zustand)

Störungen:
    obs_noise    Objektposen in der Beobachtung verrauscht (σ = OBS_NOISE_M)
    push         Objekt vor dem Greifen um 3–5 cm versetzt – trennt Abspielen von Regeln
    start_noise  Gelenkstartpose verrauscht

Erfolg = Aufgabe SUCCESS_HOLD Schritte am Stück erfüllt (oder am Ende erfüllt).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from vidlearn.learn.segments import transfer
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.ik import topdown_quat
from vidlearn.sim.tasks import WORKSPACE_HI, WORKSPACE_LO
from vidlearn.task.grounding import Grounding

PERTURBATIONS = ("none", "obs_noise", "push", "start_noise")
OBS_NOISE_M = 0.005
PUSH_RANGE_M = (0.03, 0.05)
PUSH_STEPS = (15, 35)  # Zeitpunkt des Versetzens [Schritte à 0,05 s] – vor dem Greifen
START_NOISE_RAD = 0.08
SUCCESS_HOLD = 20
MAX_STEPS = 500
TEST_SEED0 = 10000  # Test-Seeds getrennt von denen der Datenerzeugung


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95-%-Konfidenzintervall einer Erfolgsquote (Wilson)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))


# ---------------------------------------------------------------------------------------------- Agenten
class OpenLoopAgent:
    """Spielt eine beim Reset bestimmte Aktionsfolge ab (danach letzte Aktion halten)."""

    name = "open_loop"

    def __init__(self):
        self.actions = np.zeros((1, 8))
        self.t = 0

    def plan(self, env, obs) -> np.ndarray:
        raise NotImplementedError

    def reset(self, env, obs) -> None:
        self.actions = self.plan(env, obs)
        self.t = 0

    def act(self, obs) -> np.ndarray:
        a = self.actions[min(self.t, len(self.actions) - 1)]
        self.t += 1
        return a


class ReplayAgent(OpenLoopAgent):
    name = "replay"

    def __init__(self, src):
        super().__init__()
        self.src = src

    def plan(self, env, obs):
        s = self.src
        return np.column_stack([s.pos, np.array([topdown_quat(y) for y in s.yaw]), s.grip])


class TransferAgent(OpenLoopAgent):
    name = "transfer"

    def __init__(self, src, grounding: Grounding, cubes):
        super().__init__()
        self.src, self.g, self.cubes = src, grounding, cubes

    def plan(self, env, obs):
        poses = np.asarray(obs["object_poses"], float)
        i = self.g.target_index(self.cubes)
        tr = transfer(self.src, poses[i, :3], poses[i, 3:7], self.g.goal_from_obs(obs, self.cubes),
                      obs["tcp_pos"], obs["tcp_quat"], env.dt)  # fmt: skip
        return tr.traj.actions


class ScriptedAgent(OpenLoopAgent):
    name = "scripted"

    def plan(self, env, obs):
        from vidlearn.sim.scripted import plan

        return plan(env).actions


def make_agent(spec: dict, grounding: Grounding | None = None, cubes=None):
    """spec: {"kind": "bc", "path": …, ["flow_temp": …]} | {"kind": "transfer"/"replay", "source": [name, path]}
    | {"kind": "scripted"}"""
    kind = spec["kind"]
    if kind == "bc":
        from vidlearn.learn.policy import BCAgent, Policy

        pol = Policy.load(spec["path"])
        if spec.get("flow_temp") is not None:
            pol.cfg.flow_temp = float(spec["flow_temp"])
        return BCAgent(pol)
    if kind in ("transfer", "replay"):
        from vidlearn.learn.datagen import load_sources

        src = load_sources([tuple(spec["source"])])[0]
        return TransferAgent(src, grounding, cubes) if kind == "transfer" else ReplayAgent(src)
    if kind == "scripted":
        return ScriptedAgent()
    raise ValueError(f"Unbekannter Agent '{kind}'")


# ---------------------------------------------------------------------------------------------- Störungen
def perturb_start(env, rng, sigma: float = START_NOISE_RAD) -> None:
    q = env.data.qpos[env._arm_qadr] + rng.normal(0.0, sigma, 7)
    q = np.clip(q, env._q_lo, env._q_hi)
    env.data.qpos[env._arm_qadr] = q
    env.data.qvel[env._arm_dadr] = 0.0
    env.q_cmd = q.copy()
    env._apply_ctrl()
    mujoco.mj_forward(env.model, env.data)
    for _ in range(25):
        mujoco.mj_step(env.model, env.data)


def push_object(env, color: str, rng) -> np.ndarray:
    """Würfel waagrecht um 3–5 cm versetzen (im Arbeitsraum, nicht auf andere Würfel)."""
    adr = env.task.cube_qadr[color]
    dof = env.model.joint(f"cube_{color}_joint").dofadr[0]
    p = env.data.qpos[adr : adr + 3].copy()
    others = [env.data.qpos[env.task.cube_qadr[c] : env.task.cube_qadr[c] + 2] for c in env.task.scene.cubes if c != color]
    for _ in range(50):
        ang = rng.uniform(0, 2 * np.pi)
        d = rng.uniform(*PUSH_RANGE_M) * np.array([np.cos(ang), np.sin(ang)])
        xy = p[:2] + d
        if np.all(xy >= WORKSPACE_LO - 0.03) and np.all(xy <= WORKSPACE_HI + 0.03) and all(
            np.linalg.norm(xy - o) > 0.08 for o in others
        ):
            break
    env.data.qpos[adr : adr + 2] = xy
    env.data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)
    return d


def run_episode(env, agent, grounding: Grounding, seed: int, perturb: str = "none", max_steps: int = MAX_STEPS,
                frames: list | None = None, camera: str = "front") -> dict:  # fmt: skip
    if perturb not in PERTURBATIONS:
        raise ValueError(f"Unbekannte Störung '{perturb}' (verfügbar: {PERTURBATIONS})")
    rng = np.random.default_rng(seed + 777)
    obs, info = env.reset(seed=seed)
    if perturb == "start_noise":
        perturb_start(env, rng)
        obs = env._get_obs()
    cubes = env.task.scene.cubes
    ti = grounding.target_index(cubes)

    def observe(o):
        if perturb != "obs_noise":
            return o
        o = dict(o)
        p = np.array(o["object_poses"], float)
        p[:, :3] += rng.normal(0.0, OBS_NOISE_M, (len(p), 3))
        o["object_poses"] = p
        return o

    agent.reset(env, observe(obs))
    push_at = int(rng.integers(*PUSH_STEPS)) if perturb == "push" else -1
    streak, success, steps, pushed = 0, False, 0, None
    for t in range(max_steps):
        if t == push_at:
            pushed = push_object(env, cubes[ti], rng).tolist()
            obs = env._get_obs()
        obs, _, _, _, info = env.step(agent.act(observe(obs)))
        steps = t + 1
        if frames is not None:
            frames.append(env.render_rgb(camera))
        streak = streak + 1 if info["is_success"] else 0
        if streak >= SUCCESS_HOLD:
            success = True
            break
    success = success or bool(info.get("is_success", False))
    return {"seed": int(seed), "success": success, "steps": steps, "pushed": pushed}


# ---------------------------------------------------------------------------------------------- parallel
_E: dict = {}


def _einit(task: str, agent_spec: dict, grounding: dict, max_steps: int) -> None:
    import torch

    torch.set_num_threads(1)
    _E["env"] = TabletopEnv(task=task, control_mode="ee_abs", max_steps=None)
    _E["g"] = Grounding.from_dict(grounding)
    _E["agent"] = make_agent(agent_spec, _E["g"], _E["env"].task.scene.cubes)
    _E["max_steps"] = max_steps


def _erun(job: tuple[int, str]) -> dict:
    seed, perturb = job
    return run_episode(_E["env"], _E["agent"], _E["g"], seed, perturb, _E["max_steps"])


@dataclass
class EvalResult:
    name: str
    task: str
    perturb: str
    n: int
    successes: int
    rate: float
    ci: tuple
    mean_steps: float | None  # mittlere Schrittzahl erfolgreicher Episoden
    episodes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def line(self) -> str:
        ms = f", mittl. {self.mean_steps * 0.05:.1f} s" if self.mean_steps else ""
        return (f"{self.name:28s} {self.perturb:11s} {self.successes:3d}/{self.n} = {self.rate * 100:5.1f} % "
                f"[{self.ci[0] * 100:.0f}-{self.ci[1] * 100:.0f} %]{ms}")  # fmt: skip


def evaluate(name: str, agent_spec: dict, task: str, grounding: Grounding, n: int = 100, perturb: str = "none",
             seed0: int = TEST_SEED0, workers: int | None = None, max_steps: int = MAX_STEPS) -> EvalResult:  # fmt: skip
    """Agent auf n ungesehenen Seeds auswerten (parallel)."""
    jobs = [(seed0 + i, perturb) for i in range(n)]
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 2))
    args = (task, agent_spec, grounding.to_dict(), max_steps)
    if workers == 1:
        _einit(*args)
        eps = [_erun(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_einit, initargs=args) as ex:
            eps = list(ex.map(_erun, jobs, chunksize=2))
    k = sum(e["success"] for e in eps)
    steps = [e["steps"] for e in eps if e["success"]]
    return EvalResult(name, task, perturb, n, k, k / n, wilson(k, n), float(np.mean(steps)) if steps else None, eps)


def save_results(results: list[EvalResult], path: str | Path) -> Path:
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([r.to_dict() for r in results], indent=1), encoding="utf-8")
    return path
