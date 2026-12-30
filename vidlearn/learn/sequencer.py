"""Mehrschritt-Aufgaben aus einer TaskSpec ausführen (Meilenstein 3.2): Sequenzer + wiederverwendbare Fähigkeit.

Die Policy ist eine Fähigkeit "bringe Objekt X zu Ziel G" (gelernt aus Einzelschritt-Daten: Pick-and-Place und
Stapeln). Die TaskSpec aus dem Video legt fest, *was* in welcher Reihenfolge zu tun ist; der Sequenzer gibt der
Fähigkeit Objekt und Ziel des aktuellen Schritts und schaltet weiter, sobald das Schritt-Prädikat in der
Beobachtung erfüllt ist (Objekt in der Zielscheibe bzw. auf dem Bezugsobjekt). Neue Aufgaben brauchen damit eine
neue TaskSpec, aber keinen neuen Code und kein neues Training (Hypothese H4).

    ground_steps(spec)   TaskSpec → Beschreibung der Sim-Aufgabe (tasks.SpecTask): Würfel je Objekt, Ziel je Schritt
    SequenceAgent        Sequenzer über einer Fähigkeit: "bc" (gelernte Policy) oder "scripted" (Experte je Schritt)
    evaluate_spec        Erfolgsrate auf ungesehenen, zufälligen Szenen der Mehrschritt-Aufgabe
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from vidlearn.learn.features import chunk_to_actions, quat_yaw, state_features
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.ik import topdown_quat
from vidlearn.sim.scene import CUBE_HALF
from vidlearn.sim.tasks import SpecTask, spec_task_desc

ZONE_TOL, ON_TOL, Z_TOL = SpecTask.zone_tol, SpecTask.on_tol, 0.01
OPEN_WIDTH = 0.07  # Greifer gilt als geöffnet (Objekt losgelassen) ab dieser Öffnung [m]
LIFT_CLEAR = 0.08  # nur Policies ohne Ausweich-Übungen: beim Schrittwechsel so weit über die Ablageposition senkrecht abheben [m]
# Auswertung (nur Messen, kein Roboterverhalten):
FALLEN_Z = -0.5  # Objekt unter dem Tisch (Boden bei −0,75 m, unerreichbar) → Schritt kann nie mehr gelingen [m]
EVAL_WORKERS = 12  # höchstens so viele Arbeitsprozesse (und höchstens Kerne − 2); 8/12/14 auf 16 Threads: 0,63/0,47/0,45 ms je Schritt
CACHE_KINDS = ("seq_scripted", "replay")  # Agenten ohne gelernte Policy: Ergebnis hängt nur von Code und Aufgabe ab


# ---------------------------------------------------------------------------------------------- Grounding
def ground_steps(spec) -> tuple[dict, list[str]]:
    """TaskSpec → Beschreibung einer Mehrschritt-Aufgabe (tasks.spec_task_desc). Jedes bewegte Objekt wird ein Würfel
    (in der Reihenfolge seines ersten Greifens); Bezugsobjekte, auf oder neben die etwas gestellt wird, werden
    zusätzliche (ruhende) Würfel; Ablage 'frei' → eigene Zielscheibe, 'auf' → Oberseite des Bezugswürfels, 'neben' →
    Stelle neben dem Bezugswürfel mit dem Versatz aus dem Video (goal["offset_xy"], sonst ein Standardabstand)."""
    if not spec.steps:
        raise ValueError("TaskSpec ohne Schritte – im Video wurde kein Greifen + Ablegen erkannt.")
    notes: list[str] = []
    cube_of: dict[int, int] = {}
    steps = []
    for st in spec.steps:
        if st.t_release is None:
            notes.append(f"Schritt mit '{spec.objects[st.obj].name}' ohne Ablegen – ausgelassen.")
            continue
        cube_of.setdefault(st.obj, len(cube_of))
    for st in spec.steps:
        if st.t_release is None:
            continue
        ref = st.goal.get("ref")
        if st.goal_type in ("on", "next_to") and ref is not None:
            if ref not in cube_of:  # Bezugsobjekt wird nie bewegt: eigener (ruhender) Würfel bzw. Quader mit Maßen
                cube_of[ref] = len(cube_of)
                hs = getattr(spec.objects[ref], "half_size", None)
                notes.append(f"Bezugsobjekt '{spec.objects[ref].name}' als ruhender "
                             + (f"Quader {2 * hs[0] * 100:.0f} x {2 * hs[1] * 100:.0f} x {2 * hs[2] * 100:.1f} cm." if hs else "Würfel."))  # fmt: skip
            if st.goal_type == "on":
                steps.append({"obj": cube_of[st.obj], "goal": "on", "ref": cube_of[ref]})
            else:
                off = st.goal.get("offset_xy")
                if off is None:
                    notes.append(f"'neben {spec.objects[ref].name}' ohne gemessenen Versatz – Standardabstand.")
                steps.append({"obj": cube_of[st.obj], "goal": "near", "ref": cube_of[ref], "offset": off})
        else:
            steps.append({"obj": cube_of[st.obj], "goal": "zone"})
    if not steps:
        raise ValueError("Kein Schritt mit Ablegen.")
    sizes = [None] * len(cube_of)
    for oi, ci in cube_of.items():
        hs = getattr(spec.objects[oi], "half_size", None)
        if hs and spec.objects[oi].role == "reference":
            sizes[ci] = list(hs)
    return spec_task_desc(len(cube_of), steps, sizes), notes


class StepGoal:
    """Objekt und Ziel eines Schritts in der Schnittstelle von Grounding (für features.state_features)."""

    def __init__(self, step: dict, zones: np.ndarray):
        self.step, self.zones = step, np.asarray(zones, float)  # step: {obj, goal, ref[, offset]}

    def target_index(self, cubes) -> int:
        return int(self.step["obj"])

    def goal_from_obs(self, obs: dict, cubes) -> np.ndarray:
        poses = np.asarray(obs["object_poses"], float)
        h_obj, h_ref = self.step.get("h_obj", CUBE_HALF), self.step.get("h_ref", CUBE_HALF)  # halbe Höhen
        if self.step["goal"] == "zone":
            z = self.zones[self.step["ref"]]
            return np.broadcast_to(np.array([z[0], z[1], h_obj]), poses[..., 0, :3].shape).copy()
        g = poses[..., self.step["ref"], :3].copy()
        if self.step["goal"] == "near":
            g[..., :2] += np.asarray(self.step["offset"], float)
            g[..., 2] = h_obj
        else:
            g[..., 2] += h_ref + h_obj
        return g


def step_done_obs(obs: dict, step: dict, zones: np.ndarray) -> bool:
    """Schritt-Prädikat aus der Beobachtung (wie SpecTask.step_done; bei einer größeren Unterlage zählt "tol" –
    waagrechte Toleranz als Kreis mit dem kleineren Wert aus SpecTask.on_tolerance)."""
    poses = np.asarray(obs["object_poses"], float)
    p = poses[step["obj"], :3]
    h_obj, h_ref = step.get("h_obj", CUBE_HALF), step.get("h_ref", CUBE_HALF)
    if step["goal"] in ("zone", "near"):
        z = StepGoal(step, zones).goal_from_obs(obs, None)
        return bool(np.linalg.norm(p[:2] - z[:2]) < ZONE_TOL and p[2] < h_obj + Z_TOL)
    r = poses[step["ref"], :3]
    tol = step.get("tol", ON_TOL)
    return bool(np.linalg.norm(p[:2] - r[:2]) < tol and abs(p[2] - r[2] - h_ref - h_obj) < Z_TOL)


# ---------------------------------------------------------------------------------------------- Agenten
class SequenceAgent:
    """Sequenzer: aktueller Schritt k (der Reihe nach), weiter wenn das Prädikat in der Beobachtung gilt.
    skill = "bc" (Policy, alle exec_steps neu geplant; beim Schrittwechsel sofort) oder "scripted" (Experte plant je
    Schritt offen und führt den Plan inkl. Loslassen und Rückzug zu Ende; danach nächster Schritt bzw. neuer Versuch)."""

    def __init__(self, skill: str, policy=None, lift: float | None = None):
        self.skill, self.policy = skill, policy
        own = [v for v in (lift, policy.cfg.lift if policy is not None else None) if v is not None]
        self.lift = own[0] if own else LIFT_CLEAR  # ausdrücklich vorgegeben, sonst wie die Policy gelernt hat
        self.name = f"seq_{skill}"
        self.queue: list[np.ndarray] = []
        self.k, self.t = 0, 0
        self.monitor = None  # ensemble.EnsembleMonitor: Warnsignal messen (nur bei "bc"; Verhalten unverändert)
        if policy is not None:
            import torch

            self.generator = torch.Generator()

    def reset(self, env, obs) -> None:
        task = env.task
        self.steps = []
        for k, (o, g, r) in enumerate(task.steps):
            st = {"obj": o, "goal": g, "ref": r, "offset": task.near.get(k, (None,))[0], "h_obj": float(task.half(o)[2])}
            if g == "on":
                st["h_ref"] = float(task.half(r)[2])
                st["tol"] = float(min(task.on_tolerance(o, r)))
            self.steps.append(st)
        self.zones = env.task.zones.copy()
        self.cubes = env.task.scene.cubes
        self.env = env
        self.k, self.t, self.queue = 0, 0, []
        if self.policy is not None:
            from vidlearn.learn.policy import _scene_seed

            self.generator.manual_seed(_scene_seed(obs))
        if self.monitor is not None:
            self.monitor.reset()

    def _advance(self, obs) -> None:
        # Policy: erst weiter, wenn losgelassen. Direkt danach steht der TCP tief neben dem abgelegten Objekt – kein
        # Startzustand der Einzelschritt-Daten (dort startet der Arm frei über dem Tisch). Übergang deshalb: senkrecht
        # um LIFT_CLEAR über die Ablageposition abheben (aufgabenunabhängig), dann übernimmt die Fähigkeit. Mit lift = 0
        # entfällt diese feste Bewegung: Policies, die mit Ausweich-Daten gelernt haben (skills.make_avoid_jobs), kennen die Lage.
        while self.k < len(self.steps) - 1 and step_done_obs(obs, self.steps[self.k], self.zones):
            lift_z = None
            if self.skill == "bc":
                if float(np.ravel(obs["gripper_width"])[0]) <= OPEN_WIDTH:
                    break
                lift_z = StepGoal(self.steps[self.k], self.zones).goal_from_obs(obs, self.cubes)[2] + self.lift
            self.k += 1
            if self.skill == "bc" and self.lift <= 0:
                self.queue = []  # die Fähigkeit plant selbst von hier weiter
            elif self.skill == "bc":
                self.queue = self._lift(obs, lift_z)  # neuer Schritt: erst abheben, dann neu planen

    def _lift(self, obs, z: float) -> list:
        from vidlearn.sim.scripted import waypoints_to_trajectory

        p, q = np.asarray(obs["tcp_pos"], float), np.asarray(obs["tcp_quat"], float)
        if p[2] >= z:
            return []
        acts = waypoints_to_trajectory(p, q, 0.0, [(np.array([p[0], p[1], z]), q, 0.0, 0.6)], self.env.dt, {}).actions
        return list(acts)

    def act(self, obs) -> np.ndarray:
        self.t += 1
        self._advance(obs)
        finished = self.k == len(self.steps) - 1 and step_done_obs(obs, self.steps[self.k], self.zones)
        if not self.queue and self.skill == "scripted" and finished and hasattr(self, "last"):
            return self.last  # alles erledigt: stehen bleiben
        if not self.queue:
            step = self.steps[self.k]
            goal = StepGoal(step, self.zones)
            if self.skill == "bc":
                if self.monitor is None:
                    f = state_features(obs, goal, self.cubes, self.policy.cfg.features)
                    chunk = self.policy.predict(f[None], self.generator)[0][: self.policy.cfg.exec_steps]
                else:  # gleicher Plan, nebenbei die Uneinigkeit der übrigen Policies messen
                    chunk = self.monitor.plan(self.policy, lambda v: state_features(obs, goal, self.cubes, v),
                                              self.generator, self.t - 1)[: self.policy.cfg.exec_steps]  # fmt: skip
                acts = chunk_to_actions(chunk, obs["tcp_pos"], float(quat_yaw(obs["tcp_quat"])))
                acts[:, 7] = (acts[:, 7] > 0.5).astype(float)
            else:
                from vidlearn.sim.scripted import plan_pick_place

                poses = np.asarray(obs["object_poses"], float)
                i = step["obj"]
                place = goal.goal_from_obs(obs, self.cubes)
                acts = plan_pick_place(obs["tcp_pos"], obs["tcp_quat"], poses[i, :3], poses[i, 3:7], place,
                                       self.env.dt, {}).actions  # fmt: skip
                acts = np.vstack([acts, np.repeat(acts[-1:], 5, axis=0)])  # kurz warten, bis alles ruht
            self.queue = list(acts)
        self.last = self.queue.pop(0)
        return self.last


class TrajectoryAgent:
    """Videobahn unverändert abspielen (Gegenprobe: passt nur zur Szene des Videos)."""

    name = "replay"

    def __init__(self, actions: np.ndarray):
        self.actions = np.asarray(actions)

    def reset(self, env, obs) -> None:
        self.i = 0

    def act(self, obs) -> np.ndarray:
        a = self.actions[min(self.i, len(self.actions) - 1)]
        self.i += 1
        return a


def make_seq_agent(spec: dict):
    """{"kind": "seq_bc", "path": …, ["flow_temp": …], ["ensemble": [Pfade aller Policies des Laufs]],
    ["ood_range": JSON mit dem Merkmalsbereich], ["lift": Abheben beim Schrittwechsel [m], 0 = keins; sonst wie in der Policy-Datei]} | {"kind": "seq_scripted"} | {"kind": "replay", "path": npz}. Mit
    "ensemble" wird nebenbei das Warnsignal gemessen (ensemble.EnsembleMonitor; Episoden bekommen "warn")."""
    kind = spec["kind"]
    if kind == "seq_bc":
        from vidlearn.learn.policy import Policy

        pol = Policy.load(spec["path"])
        if spec.get("flow_temp") is not None:
            pol.cfg.flow_temp = float(spec["flow_temp"])
        agent = SequenceAgent("bc", pol, spec.get("lift"))
        if spec.get("ensemble"):
            from vidlearn.learn.ensemble import load_monitor

            agent.monitor = load_monitor(spec["path"], spec["ensemble"], spec.get("ood_range"))
            if agent.monitor is not None and spec.get("flow_temp") is not None:
                for q in agent.monitor.others:
                    q.cfg.flow_temp = float(spec["flow_temp"])
        return agent
    if kind == "seq_bc_res":  # Fähigkeit + gelernte Korrektur (learn/rl.py)
        from vidlearn.learn.rl import load_residual_agent

        return load_residual_agent(spec["path"], spec["residual"])
    if kind == "seq_scripted":
        return SequenceAgent("scripted")
    if kind == "replay":
        from vidlearn.sim.trajectory import Trajectory

        return TrajectoryAgent(Trajectory.load(spec["path"]).actions)
    raise ValueError(f"Unbekannter Agent '{kind}'")


# ---------------------------------------------------------------------------------------------- Auswertung
def jitter_scene(scene: dict, seed: int, xy: float = 0.01, yaw: float = 0.1) -> dict:
    """Nachgestellte Video-Szene leicht verrauscht (Objektlagen ±xy [m], Drehung ±yaw [rad], je Seed anders) – die
    Rekonstruktion aus dem Video ist ohnehin nur auf etwa einen Zentimeter genau."""
    rng = np.random.default_rng(seed)
    cubes = {}
    for c, v in scene["cubes"].items():
        v = list(v) + [0.0] * (3 - len(v))
        cubes[c] = [v[0] + rng.normal(0, xy), v[1] + rng.normal(0, xy), v[2] + rng.normal(0, yaw), *v[3:]]
    return {**scene, "cubes": cubes}


def _hopeless(env) -> str | None:
    """Exakter Frühabbruch: nur, wenn sich das Ergebnis der Episode (Erfolg, erreichte Schritte) nicht mehr ändern kann –
    das Objekt des aktuellen Schritts (bei "auf" auch sein Bezug) liegt unter dem Tisch. Der Boden ist 0,75 m tiefer und
    für den Arm unerreichbar; Schritte zählen nur der Reihe nach, also bleibt der Fortschritt stehen. Eine Regel über das
    Messen, nicht über das Verhalten des Roboters. (Ein "alles steht still"-Abbruch für zu Ende gespielte Videobahnen
    greift nicht: der Arm schwingt danach dauerhaft leicht, Gelenk 6/7 ≈ 0,1 rad/s – die Videobahn spart stattdessen der
    Zwischenspeicher ein. Ein Stillstand-Abbruch für die Policy wäre nicht exakt und fehlt deshalb bewusst.)"""
    task, data = env.task, env.data
    k = task.progress
    if k < len(task.steps):
        obj, kind, ref = task.steps[k]
        if task.cube_xyz(data, obj)[2] < FALLEN_Z or (kind == "on" and task.cube_xyz(data, ref)[2] < FALLEN_Z):
            return "gefallen"
    return None


def run_spec_episode(env, agent, seed: int, max_steps: int, hold: int = 20, scene: dict | None = None,
                     early_stop: bool = True) -> dict:  # fmt: skip
    obs, info = env.reset(seed=seed, options=jitter_scene(scene, seed) if scene else None)
    agent.reset(env, obs)
    streak, steps, stop = 0, 0, None
    for t in range(max_steps):
        obs, _, _, _, info = env.step(agent.act(obs))
        steps = t + 1
        streak = streak + 1 if info["is_success"] else 0
        if streak >= hold:
            break
        if early_stop and streak == 0:
            stop = _hopeless(env)
            if stop:
                break
    out = {"seed": int(seed), "success": streak >= hold or bool(info["is_success"]), "steps": steps,
           "steps_done": int(env.task.progress)}  # fmt: skip
    if stop:
        out["abbruch"] = stop
    if getattr(agent, "monitor", None) is not None:
        out["warn"] = agent.monitor.summary()
    return out


# Arbeitsprozesse bleiben über alle Aufrufe bestehen (Windows startet jeden neu: torch-Import ≈ 2–3 s, bei 8 Prozessen
# und ~75 Aufrufen je Ausbeute-Lauf mehrere Minuten). Umgebung und Agent werden trotzdem je Aufruf frisch gebaut (Schlüssel
# je Aufruf) – genau wie vorher mit dem Initialisierer, nur ohne neuen Prozess.
_S: dict = {}
_POOL: dict = {}
_CALLS = itertools.count()


def _sinit(desc: dict, agent_spec: dict, max_steps: int, scene: dict | None = None, early_stop: bool = True) -> None:
    import torch

    torch.set_num_threads(1)
    _S["env"] = TabletopEnv(task=desc, control_mode="ee_abs", max_steps=None)
    _S["agent"] = make_seq_agent(agent_spec)
    _S["max_steps"] = max_steps
    _S["scene"] = scene
    _S["early_stop"] = early_stop


def _srun(seed: int) -> dict:
    return run_spec_episode(_S["env"], _S["agent"], seed, _S["max_steps"], scene=_S.get("scene"),
                            early_stop=_S.get("early_stop", True))  # fmt: skip


def _worker_start() -> None:
    import torch

    torch.set_num_threads(1)


def _sjob(job: tuple) -> dict:
    key, args, seed = job
    if _S.get("key") != key:
        _sinit(*args)
        _S["key"] = key
    return _srun(seed)


def _pool(workers: int) -> ProcessPoolExecutor:
    ex = _POOL.get("ex")
    if ex is None or _POOL.get("workers") != workers:
        if ex is not None:
            ex.shutdown(cancel_futures=True)
        ex = ProcessPoolExecutor(max_workers=workers, initializer=_worker_start)
        _POOL.update(ex=ex, workers=workers)
    return ex


def close_pool() -> None:
    ex = _POOL.pop("ex", None)
    if ex is not None:
        ex.shutdown(cancel_futures=True)


def default_workers() -> int:
    return max(1, min(EVAL_WORKERS, (os.cpu_count() or 2) - 2))


@functools.lru_cache(maxsize=1)
def sim_code_hash() -> str:
    """Prüfsumme über alles, was das Ergebnis Policy-unabhängiger Läufe bestimmt: Sim-Code, Sequenzer, Panda-Modell,
    MuJoCo-/numpy-Version. Jede Änderung (auch an Kommentaren) macht den Zwischenspeicher ungültig."""
    import mujoco

    from vidlearn.paths import PANDA_XML

    h = hashlib.sha256()
    for f in sorted((Path(__file__).resolve().parents[1] / "sim").glob("*.py")) + [Path(__file__).resolve()]:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    if PANDA_XML.exists():
        h.update(PANDA_XML.read_bytes())
    h.update(f"{mujoco.__version__} {np.__version__}".encode())
    return h.hexdigest()


def _cache_key(agent_spec: dict, desc: dict, n: int, seed0: int, max_steps: int, scene, early_stop: bool) -> str:
    spec = dict(agent_spec)
    if spec.get("path"):  # Videobahn: Inhalt zählt, nicht der Dateiname
        spec["path"] = hashlib.sha256(Path(spec["path"]).read_bytes()).hexdigest()
    blob = json.dumps({"code": sim_code_hash(), "agent": spec, "desc": desc, "n": n, "seed0": seed0,
                       "max_steps": max_steps, "scene": scene, "early_stop": early_stop},
                      sort_keys=True, default=lambda o: np.asarray(o).tolist())  # fmt: skip
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


def evaluate_spec(name: str, agent_spec: dict, desc: dict, n: int = 100, seed0: int = 10000, workers: int | None = None,
                  max_steps: int | None = None, scene: dict | None = None, cache_dir: str | Path | None = None,
                  early_stop: bool = True):  # fmt: skip
    """Agent auf n ungesehenen, zufälligen Szenen der Mehrschritt-Aufgabe `desc` (parallel). Mit `scene` (nachgestellte
    Video-Szene, reset-Optionen) stattdessen n leicht verrauschte Fassungen dieser Szene (jitter_scene).
    cache_dir: Ergebnisse Policy-unabhängiger Agenten (Experte, Videobahn – CACHE_KINDS) dort ablegen bzw. wiederverwenden;
    Schlüssel = Agent (Bahn nach Inhalt), Aufgabe, Szene, Seeds, Schrittgrenze, sim_code_hash(). Der Lauf ist
    deterministisch je Seed, das gespeicherte Ergebnis also dasselbe wie ein neuer Lauf.
    early_stop: Episoden exakt früher beenden, wenn ein nötiges Objekt vom Tisch gefallen ist (_hopeless); Erfolg und
    erreichte Schritte bleiben gleich."""
    from vidlearn.learn.evaluate import EvalResult, wilson

    max_steps = max_steps or 250 * len(desc["steps"])
    workers = workers or default_workers()
    cache = None
    if cache_dir is not None and agent_spec.get("kind") in CACHE_KINDS:
        cache = Path(cache_dir) / f"{_cache_key(agent_spec, desc, n, seed0, max_steps, scene, early_stop)}.json"
        if cache.exists():
            d = json.loads(cache.read_text(encoding="utf-8"))
            d["ci"] = tuple(d["ci"])
            return EvalResult(name=name, **{k: v for k, v in d.items() if k != "name"})
    seeds = [seed0 + i for i in range(n)]
    args = (desc, agent_spec, max_steps, scene, early_stop)
    if workers == 1:
        _sinit(*args)
        _S["key"] = None
        eps = [_srun(s) for s in seeds]
    else:
        key = (os.getpid(), next(_CALLS))
        try:
            eps = list(_pool(workers).map(_sjob, [(key, args, s) for s in seeds], chunksize=1))
        except BaseException:
            close_pool()  # abgebrochener oder kaputter Pool: beim nächsten Aufruf neu starten
            raise
    k = sum(e["success"] for e in eps)
    steps = [e["steps"] for e in eps if e["success"]]
    res = EvalResult(name, "spec", "none", n, k, k / n, wilson(k, n), float(np.mean(steps)) if steps else None, eps)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(res.to_dict(), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, cache)
    return res


def video_scene_task(traj) -> tuple[dict, dict] | None:
    """Aufgabe und Szene, wie sie aus einem Video nachgestellt wurden (meta["task_desc"]/["scene"] der Videobahn) –
    eine Pick-and-Place-Szene wird zur Mehrschritt-Beschreibung mit einer Zielscheibe. None ohne Szene."""
    scene = traj.meta.get("scene")
    if not scene:
        return None
    if traj.meta.get("task_desc"):
        return traj.meta["task_desc"], scene
    if scene.get("goal") is not None and "red" in scene.get("cubes", {}):
        return spec_task_desc(1, [{"obj": 0, "goal": "zone"}]), {"cubes": {"red": scene["cubes"]["red"]},
                                                                 "zones": [list(scene["goal"][:2])]}  # fmt: skip
    return None


def mean_steps_done(res) -> float:
    return float(np.mean([e["steps_done"] for e in res.episodes]))


def train_skill(datasets, cfg, device: str = "auto", progress: bool = True):
    """Fähigkeits-Policy auf mehreren Einzelschritt-Datensätzen (z. B. Pick-and-Place + Stapeln aus Videos):
    Merkmale je Datensatz mit seinem eigenen Grounding, dann gemeinsam trainiert."""
    from vidlearn.learn.policy import fit_arrays

    xs, ys, eps, off = [], [], [], 0
    for d in datasets:
        x, y = d.training_arrays(cfg.horizon, cfg.features)
        xs.append(x)
        ys.append(y)
        eps.append(d.episode + off)
        off += len(d.episodes)
    meta = {"datasets": [d.meta.get("name") for d in datasets], "episodes": off, "skill": True}
    pol, hist = fit_arrays(np.concatenate(xs), np.concatenate(ys), np.concatenate(eps), cfg, device, progress=progress,
                           grounding=None, cubes=(), meta=meta)  # fmt: skip
    return pol, hist


__all__ = ["ground_steps", "StepGoal", "step_done_obs", "SequenceAgent", "make_seq_agent", "evaluate_spec",
           "run_spec_episode", "train_skill", "mean_steps_done", "topdown_quat"]  # fmt: skip
