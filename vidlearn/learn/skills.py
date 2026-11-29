"""Daten für die Fähigkeit "bringe Objekt X zu Ziel G" in vielfältigen Szenen (Meilenstein 3.2).

Jede Episode ist *ein* Schritt (keine Mehrschritt-Demo): Zielwürfel in eine Zielscheibe, *neben* einen anderen Würfel
(Zielscheibe 6,5–12 cm daneben – "neben X" aus dem Video) oder auf einen anderen Würfel – der auch schon auf einem
dritten stehen kann (Ablegen auf Ebene 2). Damit die Fähigkeit später in einer
Schrittfolge funktioniert, variieren die Szenen so, wie es Schrittfolgen mit sich bringen: 2–3 Würfel, vorgestapelte
Türme, Start des Arms aus einer zufälligen Pose (dort, wo ein vorheriger Schritt geendet hätte). Die Bewegung
stammt aus den Videobahnen (objektbezogen umgerechnet, segments.transfer); behalten werden nur Episoden, die in der
Simulation gelingen *und* dabei keinen anderen Würfel verschieben (in einer Schrittfolge würde das einen früheren
Schritt zerstören). Merkmale: Ziel = obs["goal"] (Grounding goal_kind "goal").
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from vidlearn.learn.datagen import load_sources, record_episode
from vidlearn.learn.dataset import save_dataset
from vidlearn.learn.segments import transfer
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.ik import topdown_quat
from vidlearn.sim.scene import CUBE_HALF
from vidlearn.sim.scripted import waypoints_to_trajectory
from vidlearn.sim.tasks import SPEC_COLORS, spec_task_desc
from vidlearn.task.grounding import Grounding

SKILL_GROUNDING = Grounding("spec", "red", "goal")
P_ON, P_NEAR, P_TOWER, P_THREE, P_START = 0.4, 0.3, 0.4, 0.6, 0.6  # Anteile: auf Würfel, neben Würfel, davon
#                                                                     auf Turm; 3 Würfel; zufällige Startpose
SKILL_DATA_VERSION = 4  # 2: "neben"-Episoden; 3: Rückzug-Varianten; 4: kurze Versätze (Ordner phase3_skill4_<n>)
# In den Videos wird oft nur 4–8 cm versetzt (nach der Arbeitsraum-Anpassung); zufällige Szenen legen Ziele ≥ 12 cm
# entfernt an – solche kurzen Bewegungen sah die Policy nie (Video_13/30Grad/16 in ihrer eigenen Szene: 3–8 %).
P_SHORT = 0.5  # Anteil der Zielscheiben-Episoden mit Ziel 4–12 cm neben dem bewegten Würfel
SHORT_RANGE = (0.04, 0.12)
# Scheitert eine Szene oder verschiebt sie einen anderen Würfel, werden bis zu VARIANTS − 1 abgewandelte Rückzüge
# (Richtung ±TURN_MAX, Anhebung bis LIFT_MAX) probiert – behalten wird der erste, der gelingt, ohne zu verschieben.
# Gemessen (data/experiments/20261126_215356 vs. Vergleichslauf ohne Varianten): nur 24 von 282 "neben"-Szenen
# gerettet, Erfolgsraten der Policy innerhalb der Streuung gleich – das Verschieben entsteht meist nicht beim Rückzug.
# Standard daher aus (1 = nur die Videobewegung); per run_multistep.py --variants 3 einschaltbar.
VARIANTS = 1
TURN_MAX, LIFT_MAX = np.pi / 2, 0.10
MAX_DISTURB = 0.01  # andere Würfel dürfen sich höchstens so weit bewegen [m]


def skill_desc(n_cubes: int, goal: str) -> dict:
    """Einschritt-Aufgabe: Würfel 0 ("red") in Zielscheibe 0 bzw. auf Würfel 1 ("near" nutzt die Zielscheibe,
    die neben Würfel 1 gelegt wird – siehe setup_scene)."""
    step = {"obj": 0, "goal": "on", "ref": 1} if goal == "on" else {"obj": 0, "goal": "zone"}
    return spec_task_desc(n_cubes, [step])


def make_skill_jobs(n: int, n_sources: int, seed0: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed0)
    jobs = []
    for i in range(n):
        u = rng.random()
        goal = "on" if u < P_ON else ("near" if u < P_ON + P_NEAR else "zone")
        on = goal == "on"
        n_cubes = 3 if (rng.random() < P_THREE or (on and rng.random() < P_TOWER)) else 2
        jobs.append({"seed": seed0 + i, "src": int(rng.integers(n_sources)), "goal": goal,
                     "cubes": n_cubes, "tower": bool(on and n_cubes == 3 and rng.random() < P_TOWER),
                     "start": bool(rng.random() < P_START),
                     "short": bool(goal == "zone" and rng.random() < P_SHORT)})  # fmt: skip
    return jobs


_K: dict = {}


def _env_for(desc: dict) -> TabletopEnv:
    key = (desc["cubes"], desc["steps"][0]["goal"])
    if key not in _K.setdefault("envs", {}):
        _K["envs"][key] = TabletopEnv(task=desc, control_mode="ee_abs", max_steps=None)
    return _K["envs"][key]


def setup_scene(env, job: dict, rng) -> dict:
    """Szene zurücksetzen (ggf. Würfel 1 auf Würfel 2 gestapelt) und Arm in eine zufällige Startpose fahren.
    Gibt die aktuelle Beobachtung zurück."""
    obs, _ = env.reset(seed=job["seed"])
    if job["tower"]:  # Würfel 1 auf Würfel 2 (Ziel liegt dann auf Ebene 2)
        cubes = {c: [*env.task.cube_xyz(env.data, i)[:2], 0.0] for i, c in enumerate(env.task.scene.cubes)}
        x2, y2 = cubes[SPEC_COLORS[2]][:2]
        cubes[SPEC_COLORS[1]] = [x2, y2, float(rng.uniform(-0.3, 0.3)), 3 * CUBE_HALF]
        obs, _ = env.reset(seed=job["seed"], options={"cubes": cubes, "zones": env.task.zones[:, :2].tolist()})
    if job.get("goal") == "near" or job.get("short"):  # Zielscheibe neben Würfel 1 (near) bzw. nahe am bewegten
        from vidlearn.sim.tasks import NEAR_MIN, WORKSPACE_HI, WORKSPACE_LO  # Würfel 0 (kurzer Versatz)

        xy = [env.task.cube_xyz(env.data, i)[:2] for i in range(len(env.task.scene.cubes))]
        anchor, lo_hi = (1, (NEAR_MIN, 0.12)) if job.get("goal") == "near" else (0, SHORT_RANGE)
        for _ in range(100):
            ang, dist = rng.uniform(-np.pi, np.pi), rng.uniform(*lo_hi)
            t = xy[anchor] + dist * np.array([np.cos(ang), np.sin(ang)])
            ok = (t >= WORKSPACE_LO - 0.03).all() and (t <= WORKSPACE_HI + 0.03).all()
            if ok and all(np.linalg.norm(t - xy[j]) >= 0.08 for j in range(len(xy)) if j != anchor):
                cubes = {c: [*xy[i], 0.0] for i, c in enumerate(env.task.scene.cubes)}
                obs, _ = env.reset(seed=job["seed"], options={"cubes": cubes, "zones": [t.tolist()]})
                break
        else:
            raise RuntimeError("kein freier Platz neben dem Bezugswürfel")
    if job["start"]:  # wie nach einem vorherigen Schritt: Arm irgendwo über dem Tisch
        p0, q0 = env.tcp_pose()
        target = np.array([rng.uniform(0.35, 0.62), rng.uniform(-0.22, 0.22), rng.uniform(0.1, 0.25)])
        pre = waypoints_to_trajectory(p0, q0, 0.0, [(target, topdown_quat(rng.uniform(-0.5, 0.5)), 0.0, 1.5)], env.dt, {})
        for a in pre.actions:
            obs, *_ = env.step(a)
    return obs


def _kinit(sources) -> None:
    import torch

    torch.set_num_threads(1)
    _K["sources"] = sources


def _krun(job: dict) -> dict:
    src = _K["sources"][job["src"]]
    desc = skill_desc(job["cubes"], job["goal"])
    env = _env_for(desc)
    rng_v = np.random.default_rng(job["seed"] + 4242)
    first_disturbed = None
    for attempt in range(int(job.get("variants", VARIANTS))):
        variant = None if attempt == 0 else {"turn": float(rng_v.uniform(-TURN_MAX, TURN_MAX)),
                                             "lift": float(rng_v.uniform(0.0, LIFT_MAX))}  # fmt: skip
        try:
            setup_scene(env, job, np.random.default_rng(job["seed"] + 991))  # jedes Mal dieselbe Szene
            p, q = env.task.cube_xyz(env.data, 0), env.data.qpos[env.task.cube_qadr["red"] + 3 : env.task.cube_qadr["red"] + 7].copy()
            place = env.task.step_target(env.data, 0)
            tr = transfer(src, p, q, place, *env.tcp_pose(), env.dt, variant=variant)
            others0 = np.array([env.task.cube_xyz(env.data, i) for i in range(1, len(env.task.scene.cubes))])
            ep = record_episode(env, tr.traj.actions, tr.yaw)
            others1 = np.array([env.task.cube_xyz(env.data, i) for i in range(1, len(env.task.scene.cubes))])
            disturbed = bool(len(others0)) and float(np.abs(others1 - others0).max()) > MAX_DISTURB
        except Exception as e:  # einzelne fehlerhafte Szene soll die Erzeugung nicht abbrechen
            return {"source": src.name, "seed": job["seed"], "success": False, "error": str(e), **job}
        if first_disturbed is None:
            first_disturbed = disturbed
        if ep["success"] and not disturbed:
            break
    out = {"source": src.name, "success": ep["success"] and not disturbed, "disturbed": disturbed,
           "first_disturbed": bool(first_disturbed), "attempt": attempt, "variant": variant,
           "steps": len(ep["target"]), **job}  # fmt: skip
    if out["success"]:
        out.update(obs=ep["obs"], target=ep["target"])
    return out


def build_skill_dataset(out: str | Path, video_paths, episodes: int = 2400, seed0: int = 0, workers: int | None = None,
                        variants: int = VARIANTS,
                        progress: bool = True) -> Path:  # fmt: skip
    """Fähigkeitsdatensatz aus Videobahnen erzeugen und speichern (Format wie dataset.save_dataset)."""
    sources = load_sources(video_paths)
    jobs = [{**j, "variants": int(variants)} for j in make_skill_jobs(episodes, len(sources), seed0)]
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 2))
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_kinit, initargs=(sources,)) as ex:
        for i, r in enumerate(ex.map(_krun, jobs, chunksize=4)):
            res.append(r)
            if progress and (i + 1) % max(1, len(jobs) // 10) == 0:
                print(f"  {i + 1}/{len(jobs)} Episoden, {sum(x['success'] for x in res)} erfolgreich ({time.time() - t0:.0f} s)", flush=True)
    meta = {"kind": "skill", "videos": [n for n, _ in video_paths], "time_s": time.time() - t0}
    return _save_skill_episodes(out, res, meta)


def _save_skill_episodes(out: str | Path, res: list[dict], meta: dict) -> Path:
    """Erfolgreiche Episoden + Statistik je Art speichern (Format wie dataset.save_dataset)."""
    eps = [{"obs": r["obs"], "target": r["target"], "source": r["source"], "seed": r["seed"], "goal": r["goal"],
            "tower": r["tower"], "start": r["start"], "cubes_n": r["cubes"]} for r in res if r["success"]]  # fmt: skip
    stats: dict[str, dict] = {}
    for r in res:
        key = "auf Turm" if r["tower"] else {"on": "auf Würfel", "near": "neben Würfel"}.get(r["goal"], "Zielscheibe")
        if r.get("short"):
            key = "kurzer Versatz"
        st = stats.setdefault(key, {"tries": 0, "ok": 0, "disturbed": 0, "first_disturbed": 0, "rescued": 0})
        st["tries"] += 1
        st["ok"] += int(r["success"])
        st["disturbed"] += int(r.get("disturbed", False))  # auch nach allen Varianten noch verschoben
        st["first_disturbed"] += int(r.get("first_disturbed", False))  # erster Versuch verschob etwas
        st["rescued"] += int(r["success"] and r.get("attempt", 0) > 0)  # erst eine Variante gelang
    meta = {"name": Path(out).name, "task": "spec", "grounding": SKILL_GROUNDING.to_dict(),
            "cubes": list(SPEC_COLORS[:3]), "stats": stats, **meta}  # fmt: skip
    # Beobachtungen haben je nach Würfelzahl unterschiedlich viele Objektposen: auf 3 auffüllen (fern, ruhend)
    for e in eps:
        poses = e["obs"]["object_poses"]
        if poses.shape[1] < 3:
            far = np.zeros((len(poses), 3 - poses.shape[1], 7), np.float32)
            far[..., :3] = [2.0, 2.0, CUBE_HALF]
            far[..., 3] = 1.0
            e["obs"]["object_poses"] = np.concatenate([poses, far], axis=1)
    return save_dataset(out, eps, meta)


# ---------------------------------------------------------------------------------------------- Selbstverbesserung
# Die Policy handelt selbst in Szenen der Fähigkeitsdaten-Verteilung; behalten wird, was gelingt, *ohne* ein anderes
# Objekt zu verschieben – die Daten wachsen um Bewegungen, die zum eigenen Körper passen (Lernen aus den Folgen statt
# einer Regel wie "erst anheben"). Szenen-Seeds getrennt von Datenerzeugung (0…) und Test (10000…).
SELF_SEED0 = 50000


def record_policy_episode(env, agent, max_steps: int = 400, hold: int = 20) -> dict:
    """Agent (z. B. Sequenzer mit Fähigkeits-Policy) in der aktuellen Szene handeln lassen; Beobachtungen und das
    ausgeführte Ziel je Schritt aufzeichnen (Format wie datagen.record_episode). Erfolg = 20 Schritte in Folge."""
    from vidlearn.learn.features import quat_yaw

    keys = ("tcp_pos", "tcp_quat", "gripper_width", "object_poses", "goal", "qpos")
    obs = env.unwrapped._get_obs()
    agent.reset(env, obs)
    rec = {k: [] for k in keys}
    targets, streak, info = [], 0, {}
    for _ in range(max_steps):
        a = np.asarray(agent.act(obs), float)
        for k in keys:
            rec[k].append(obs[k])
        targets.append([*a[:3], float(quat_yaw(a[3:7])), float(a[7])])
        obs, _, _, _, info = env.step(a)
        streak = streak + 1 if info.get("is_success") else 0
        if streak >= hold:
            break
    return {"obs": {k: np.array(v) for k, v in rec.items()}, "target": np.array(targets, np.float32),
            "success": streak >= hold}  # fmt: skip


_P: dict = {}


def _pinit(policy_path: str) -> None:
    import torch

    from vidlearn.learn.sequencer import make_seq_agent

    torch.set_num_threads(1)
    _P["agent"] = make_seq_agent({"kind": "seq_bc", "path": str(policy_path)})


def _prun(job: dict) -> dict:
    desc = skill_desc(job["cubes"], job["goal"])
    env = _env_for(desc)
    try:
        setup_scene(env, job, np.random.default_rng(job["seed"] + 991))
        n = len(env.task.scene.cubes)
        others0 = np.array([env.task.cube_xyz(env.data, i) for i in range(1, n)])
        ep = record_policy_episode(env, _P["agent"])
        others1 = np.array([env.task.cube_xyz(env.data, i) for i in range(1, n)])
        disturbed = bool(len(others0)) and float(np.abs(others1 - others0).max()) > MAX_DISTURB
    except Exception as e:  # einzelne fehlerhafte Szene soll die Erzeugung nicht abbrechen
        return {"source": "self", "success": False, "error": str(e), **job}
    out = {"source": "self", "success": ep["success"] and not disturbed, "disturbed": disturbed,
           "first_disturbed": disturbed, "steps": len(ep["target"]), **job}  # fmt: skip
    if out["success"]:
        out.update(obs=ep["obs"], target=ep["target"])
    return out


def build_self_dataset(out: str | Path, policy_path, episodes: int = 2000, seed0: int = SELF_SEED0,
                       workers: int | None = None, progress: bool = True) -> Path:  # fmt: skip
    """Selbstverbesserung: eigene Episoden der Policy in neuen Szenen, nur Erfolge ohne verschobene Nachbarobjekte."""
    jobs = make_skill_jobs(episodes, 1, seed0)
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 2))
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_pinit, initargs=(str(policy_path),)) as ex:
        for i, r in enumerate(ex.map(_prun, jobs, chunksize=4)):
            res.append(r)
            if progress and (i + 1) % max(1, len(jobs) // 10) == 0:
                print(f"  {i + 1}/{len(jobs)} eigene Episoden, {sum(x['success'] for x in res)} behalten "
                      f"({time.time() - t0:.0f} s)", flush=True)  # fmt: skip
    meta = {"kind": "self", "policy": str(policy_path), "videos": [], "time_s": time.time() - t0}
    return _save_skill_episodes(out, res, meta)
