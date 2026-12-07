"""Residual-RL (Roadmap B4): Die Policy lernt aus den Folgen in der Simulation, nicht an Nachbarobjekte zu stoßen.

Die Fähigkeits-Policy aus Videos (Flow, fest) plant wie bisher; eine kleine Gauß-Policy gibt je Steuerschritt eine
Korrektur der TCP-Position (±RES_SCALE) dazu. Trainiert wird die Korrektur mit PPO in parallelen Simulationsprozessen,
in Szenen der Fähigkeitsdaten-Verteilung (neben, dicht neben, Turm, kurze Versätze, Zielscheibe). Belohnung aus der
Aufgabe (TaskSpec-Prädikate): Schrittfortschritt und Erfolg; Strafe für jedes Verschieben eines anderen Objekts und
etwas für die Zeit. Keine Verhaltensregel ("erst anheben") – nur Folgen.

Nach der Selbstverbesserung (scripts/self_improve.py: gefiltertes Nachahmen der eigenen Episoden verschlechterte die
Policy, weil fast alles behalten wurde und sie ihr eigenes Rauschen imitierte) ist das der Weg mit echtem Lernsignal
aus Fehlschlägen.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from vidlearn.learn.features import feature_names, state_features

RES_SCALE = 0.015  # größte Korrektur der TCP-Position je Steuerschritt [m]
OBS_DIM = 23  # 20 Zustandsmerkmale der Fähigkeit (Version 1) + geplanter Versatz der Basis-Policy (3)


def obs_dim(policy) -> int:
    """Länge von residual_obs für eine Fähigkeits-Policy (hängt von ihrer Merkmalsversion ab)."""
    return len(feature_names(policy.cfg.features)) + 3
MAX_STEPS = 300
W_PROGRESS, W_SUCCESS, W_DISTURB, W_TIME = 1.0, 3.0, 30.0, 0.002  # Belohnung: je Schritt, Erfolg, je m Verschieben, Zeit
# v2 (nach 20261129_202107: unter Erkundungsrauschen σ ≈ 0,3 lernte die Korrektur eine Verschiebung, die ohne Rauschen
# schadete): kleines Rauschen, Strafe auf die Korrekturgröße (nah an der Video-Policy bleiben) und potentialbasierte
# Formung über den Abstand Objekt → Ziel des aktuellen Schritts (mehr Lernsignal, gleiches Optimum).
LOG_STD0 = -2.3  # σ ≈ 0,1 (× RES_SCALE)
W_ACT = 0.01  # × mittleres Quadrat der Korrektur je Schritt
W_SHAPE = 1.0  # Potential Φ = −W_SHAPE · Abstand [m]
DISTURB_ABORT = 0.03  # Episode abbrechen, wenn ein anderes Objekt so weit verschoben wurde [m]
RL_SEED0 = 70000  # Szenen-Seeds des RL-Trainings (getrennt von Daten 0…, Test 10000…, Selbstverbesserung 50000…)
# Mehrschritt-Training: Aufgaben wie die Standardaufgaben von run_multistep.py (Turm, zwei ablegen, stapeln-dann-daneben,
# neben/dicht neben). Erste Erkenntnis (20261129_191605): nur in Einzelschritt-Szenen trainiert, half die Korrektur
# "dicht neben X" (30 → 44 %), schadete aber Mehrschritt-Aufgaben – sie kannte Zustände nach dem Ablegen nicht.
MULTI_TASKS = [
    [{"obj": 0, "goal": "zone"}, {"obj": 1, "goal": "on", "ref": 0}],
    [{"obj": 0, "goal": "zone"}, {"obj": 1, "goal": "on", "ref": 0}, {"obj": 2, "goal": "on", "ref": 1}],
    [{"obj": 0, "goal": "zone"}, {"obj": 1, "goal": "zone"}],
    [{"obj": 0, "goal": "zone"}, {"obj": 1, "goal": "zone"}, {"obj": 2, "goal": "zone"}],
    [{"obj": 0, "goal": "near", "ref": 1, "offset": [0.0, 0.08]}],
    [{"obj": 0, "goal": "near", "ref": 1, "offset": [0.0, 0.065]}],
    [{"obj": 0, "goal": "zone"}, {"obj": 1, "goal": "on", "ref": 0}, {"obj": 2, "goal": "near", "ref": 0, "offset": [0.0, 0.09]}],
    [{"obj": 0, "goal": "zone"}, {"obj": 1, "goal": "near", "ref": 0, "offset": [0.07, 0.0]}],
]


def residual_obs(obs: dict, base, action: np.ndarray) -> np.ndarray:
    """Merkmale für die Korrektur: Zustandsmerkmale des aktuellen Schritts + geplanter Versatz der Basis-Policy."""
    from vidlearn.learn.sequencer import StepGoal

    goal = StepGoal(base.steps[base.k], base.zones)
    f = state_features(obs, goal, base.cubes, base.policy.cfg.features)
    return np.concatenate([f, np.asarray(action[:3], np.float32) - np.asarray(obs["tcp_pos"], np.float32)]).astype(np.float32)


class ResidualNet(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = 3, hidden: int = 128):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                   nn.Linear(hidden, act_dim))  # fmt: skip
        self.critic = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                    nn.Linear(hidden, 1))  # fmt: skip
        nn.init.zeros_(self.actor[-1].weight)  # Start: keine Korrektur (= Basis-Policy)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), LOG_STD0))
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def norm(self, x):
        return (x - self.obs_mean) / self.obs_std

    def dist(self, x):
        return torch.distributions.Normal(self.actor(self.norm(x)), self.log_std.exp())

    def value(self, x):
        return self.critic(self.norm(x)).squeeze(-1)


class ResidualAgent:
    """Sequenzer mit Fähigkeits-Policy + gelernter Korrektur (deterministisch: Mittelwert)."""

    def __init__(self, base, net: ResidualNet):
        self.base, self.net = base, net.eval()
        self.name = "seq_bc_res"

    def reset(self, env, obs) -> None:
        self.base.reset(env, obs)

    def act(self, obs) -> np.ndarray:
        a = np.array(self.base.act(obs), float)
        x = torch.as_tensor(residual_obs(obs, self.base, a))[None]
        with torch.no_grad():
            r = self.net.actor(self.net.norm(x))[0].numpy()
        a[:3] += RES_SCALE * np.clip(r, -1.0, 1.0)
        return a


def load_residual_agent(policy_path, residual_path) -> ResidualAgent:
    from vidlearn.learn.sequencer import make_seq_agent

    base = make_seq_agent({"kind": "seq_bc", "path": str(policy_path)})
    net = ResidualNet(obs_dim(base.policy))
    net.load_state_dict(torch.load(residual_path, map_location="cpu"))
    return ResidualAgent(base, net)


# ---------------------------------------------------------------------------------------------- Umgebung (Prozess)
class _SkillWorld:
    """Eine Simulationsumgebung je Prozess: zufällige Szenen, Basis-Policy (Sequenzer + Fähigkeit), Belohnung aus der
    Aufgabe. mode: "single" = Fähigkeits-Szenen (ein Schritt), "multi" = Mehrschritt-Aufgaben (MULTI_TASKS),
    "mix" = abwechselnd."""

    def __init__(self, policy_path: str, seed: int, mode: str = "single"):
        torch.set_num_threads(1)
        from vidlearn.learn.sequencer import make_seq_agent
        from vidlearn.learn.skills import make_skill_jobs

        self.base = make_seq_agent({"kind": "seq_bc", "path": policy_path})
        self.jobs = make_skill_jobs(100000, 1, RL_SEED0 + seed * 100000)
        self.mode, self.j, self.rng = mode, 0, np.random.default_rng(RL_SEED0 + seed)
        self.envs: dict = {}

    def _multi_env(self, steps: list):
        import json

        from vidlearn.sim.env import TabletopEnv
        from vidlearn.sim.tasks import spec_task_desc

        key = json.dumps(steps, sort_keys=True)
        if key not in self.envs:
            n = 1 + max(max(st["obj"], st["ref"] if st["goal"] in ("on", "near") else 0) for st in steps)
            self.envs[key] = TabletopEnv(task=spec_task_desc(n, steps), control_mode="ee_abs", max_steps=None)
        return self.envs[key]

    def reset(self) -> np.ndarray:
        from vidlearn.learn.skills import _env_for, job_desc, setup_scene

        multi = self.mode == "multi" or (self.mode == "mix" and self.rng.random() < 0.5)
        while True:
            if multi:
                self.env = self._multi_env(MULTI_TASKS[int(self.rng.integers(len(MULTI_TASKS)))])
                self.obs, _ = self.env.reset(seed=int(self.rng.integers(1 << 30)))
                break
            job = self.jobs[self.j % len(self.jobs)]
            self.j += 1
            self.env = _env_for(job_desc(job))
            try:
                self.obs = setup_scene(self.env, job, np.random.default_rng(job["seed"] + 991))
                break
            except RuntimeError:  # kein freier Platz – nächste Szene
                continue
        self.base.reset(self.env, self.obs)
        self.max_steps = MAX_STEPS if len(self.env.task.steps) == 1 else 250 * len(self.env.task.steps)
        self.t, self.streak, self.progress = 0, 0, 0
        self.action = np.array(self.base.act(self.obs), float)
        self._step_start()
        self.phi = self._potential()
        return residual_obs(self.obs, self.base, self.action)

    def _positions(self) -> np.ndarray:
        task = self.env.task
        return np.array([task.cube_xyz(self.env.data, i) for i in range(len(task.scene.cubes))])

    def _potential(self) -> float:
        """Φ = −W_SHAPE · Abstand des Objekts des aktuellen Schritts zu dessen Ziel."""
        task = self.env.task
        k = min(task.progress, len(task.steps) - 1)
        obj = task.steps[k][0]
        return -W_SHAPE * float(np.linalg.norm(task.cube_xyz(self.env.data, obj) - task.step_target(self.env.data, k)))

    def _step_start(self) -> None:
        """Bezugslagen zu Beginn eines Schritts: verschieben darf sich nur das Objekt dieses Schritts."""
        self.k_ref = self.base.k
        self.pos0 = self._positions()
        self.target = int(self.base.steps[self.base.k]["obj"])
        self.disturb = 0.0

    def step(self, r: np.ndarray):
        a = self.action.copy()
        a[:3] += RES_SCALE * np.clip(r, -1.0, 1.0)
        self.obs, _, _, _, info = self.env.step(a)
        self.t += 1
        task = self.env.task
        prog = task.update_progress(self.env.data)
        reward = W_PROGRESS * (prog - self.progress) - W_TIME - W_ACT * float(np.mean(np.clip(r, -1.0, 1.0) ** 2))
        phi = self._potential()
        reward += (0.99 * phi - self.phi) if prog == self.progress else 0.0  # Formung (bei Schrittwechsel neu ansetzen)
        self.phi = phi
        self.progress = prog
        others = [i for i in range(len(task.scene.cubes)) if i != self.target]
        if others:
            d = float(np.abs(self._positions()[others] - self.pos0[others]).max())
            reward -= W_DISTURB * max(0.0, d - self.disturb)
            self.disturb = max(self.disturb, d)
        self.streak = self.streak + 1 if info.get("is_success") else 0
        success = self.streak >= 20
        done = success or self.t >= self.max_steps or self.disturb > DISTURB_ABORT
        if success:
            reward += W_SUCCESS
        stats = {"success": success, "disturbed": self.disturb > 0.01} if done else None
        if done:
            obs = self.reset()
        else:
            self.action = np.array(self.base.act(self.obs), float)
            if self.base.k != self.k_ref:  # Sequenzer ist zum nächsten Schritt gewechselt
                self._step_start()
            obs = residual_obs(self.obs, self.base, self.action)
        return obs, float(reward), done, stats


def _worker(conn, policy_path: str, seed: int, mode: str = "single") -> None:
    world = _SkillWorld(policy_path, seed, mode)
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            conn.send(world.reset())
        elif cmd == "step":
            conn.send(world.step(arg))
        else:
            conn.close()
            return


class VecWorld:
    def __init__(self, policy_path, n: int, mode: str = "single"):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, str(policy_path), i, mode), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)

    def reset(self) -> np.ndarray:
        for c in self.conns:
            c.send(("reset", None))
        return np.stack([c.recv() for c in self.conns])

    def step(self, actions: np.ndarray):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        out = [c.recv() for c in self.conns]
        return (np.stack([o[0] for o in out]), np.array([o[1] for o in out], np.float32),
                np.array([o[2] for o in out]), [o[3] for o in out])  # fmt: skip

    def close(self) -> None:
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)


# ---------------------------------------------------------------------------------------------- PPO
def train_residual(policy_path, out: Path, iters: int = 60, n_envs: int = 6, horizon: int = 512, epochs: int = 8,
                   minibatch: int = 1024, lr: float = 3e-4, gamma: float = 0.99, lam: float = 0.95, clip: float = 0.2,
                   progress: bool = True, mode: str = "single", init: Path | None = None) -> Path:  # fmt: skip
    """PPO auf der Korrektur; speichert out/residual_<iter>.pt und out/residual.pt (letzter Stand), Verlauf in
    out/residual_log.json. Rückgabe: Pfad der letzten Gewichte."""
    import json

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    from vidlearn.learn.policy import Policy

    net = ResidualNet(obs_dim(Policy.load(policy_path)))
    if init is not None:  # Fortsetzung (z. B. Einzelschritt-Korrektur weiter in Mehrschritt-Aufgaben)
        net.load_state_dict(torch.load(init, map_location="cpu"))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    vec = VecWorld(policy_path, n_envs, mode)
    obs = vec.reset()
    # Normierung der Merkmale aus einer ersten Sammlung (fest, damit Training und Einsatz gleich rechnen)
    if init is None:
        net.obs_mean.copy_(torch.as_tensor(obs.mean(0)))
    log, ep_stats, t0 = [], [], time.time()
    try:
        for it in range(1, iters + 1):
            buf = {k: [] for k in ("obs", "act", "logp", "rew", "done", "val")}
            for _ in range(horizon):
                x = torch.as_tensor(obs)
                with torch.no_grad():
                    d = net.dist(x)
                    a = d.sample()
                    logp = d.log_prob(a).sum(-1)
                    v = net.value(x)
                nxt, rew, done, stats = vec.step(a.numpy())
                for k, val in (("obs", obs), ("act", a.numpy()), ("logp", logp.numpy()), ("rew", rew), ("done", done),
                               ("val", v.numpy())):  # fmt: skip
                    buf[k].append(val)
                ep_stats += [s for s in stats if s is not None]
                obs = nxt
                if it == 1 and len(buf["obs"]) == 64 and init is None:  # Streuung nach den ersten Schritten festlegen
                    o = np.concatenate(buf["obs"])
                    net.obs_std.copy_(torch.as_tensor(o.std(0) + 1e-3))
            with torch.no_grad():
                last_v = net.value(torch.as_tensor(obs)).numpy()
            rew, done, val = np.array(buf["rew"]), np.array(buf["done"], float), np.array(buf["val"])
            adv = np.zeros_like(rew)
            gae = np.zeros(n_envs)
            for t in reversed(range(horizon)):
                nv = last_v if t == horizon - 1 else val[t + 1]
                delta = rew[t] + gamma * nv * (1 - done[t]) - val[t]
                gae = delta + gamma * lam * (1 - done[t]) * gae
                adv[t] = gae
            ret = adv + val
            O = torch.as_tensor(np.concatenate(buf["obs"]))
            A = torch.as_tensor(np.concatenate(buf["act"]))
            LP = torch.as_tensor(np.concatenate(buf["logp"]))
            ADV = torch.as_tensor(adv.reshape(-1), dtype=torch.float32)
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
            RET = torch.as_tensor(ret.reshape(-1), dtype=torch.float32)
            n = len(O)
            for _ in range(epochs):
                perm = torch.randperm(n)
                for s in range(0, n, minibatch):
                    idx = perm[s : s + minibatch]
                    d = net.dist(O[idx])
                    lp = d.log_prob(A[idx]).sum(-1)
                    ratio = (lp - LP[idx]).exp()
                    pg = -torch.min(ratio * ADV[idx], ratio.clamp(1 - clip, 1 + clip) * ADV[idx]).mean()
                    vl = ((net.value(O[idx]) - RET[idx]) ** 2).mean()
                    ent = d.entropy().sum(-1).mean()
                    loss = pg + 0.5 * vl - 0.001 * ent
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
            recent = ep_stats[-200:]
            row = {"iter": it, "steps": it * horizon * n_envs, "episodes": len(ep_stats),
                   "success": float(np.mean([s["success"] for s in recent])) if recent else None,
                   "disturbed": float(np.mean([s["disturbed"] for s in recent])) if recent else None,
                   "reward_per_step": float(rew.mean()), "std": float(net.log_std.detach().exp().mean()),
                   "time_s": time.time() - t0}  # fmt: skip
            log.append(row)
            if progress:
                print(f"  Iteration {it}: {row['steps']} Schritte, Erfolg {row['success'] or 0:.2f}, verschoben "
                      f"{row['disturbed'] or 0:.2f}, Belohnung/Schritt {row['reward_per_step']:.4f} ({row['time_s']:.0f} s)",
                      flush=True)  # fmt: skip
            if it % 10 == 0 or it == iters:
                torch.save(net.state_dict(), out / f"residual_{it:03d}.pt")
            torch.save(net.state_dict(), out / "residual.pt")
            (out / "residual_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    finally:
        vec.close()
    return out / "residual.pt"
