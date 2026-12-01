"""Datenmaschine: Demos in vielen zufälligen Szenen ausführen und nur Erfolge behalten (Simulation als Prüfer).

Arten von Episoden:
    transfer   Videobahn objektbezogen auf eine zufällige Szene umgerechnet (segments.transfer) – der Kern
    replay     Videobahn unverändert in ihrer eigenen, nachgestellten Szene (Basislinie "Video roh")
    scripted   programmierter Experte (scripted.plan) – Referenz

Aufgezeichnet wird je Schritt die Beobachtung *vor* der Aktion und das geplante Ziel (Position, Gierwinkel,
Greifer). Mit `sigma` > 0 wird die ausgeführte Bahn geglättet verrauscht (DART-artig), das Label bleibt der
ungestörte Plan – so sieht die Policy Abweichungen samt Korrektur. Pro Quelle wird die Übertragungsrate
(Anteil gelungener Szenen) festgehalten: ein direktes Maß dafür, wie gut sich ein Video übertragen lässt.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from vidlearn.learn.dataset import save_dataset
from vidlearn.learn.features import quat_yaw
from vidlearn.learn.segments import SourceDemo, source_from_trajectory, transfer
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.ik import topdown_quat
from vidlearn.sim.trajectory import Trajectory
from vidlearn.task.grounding import Grounding, ground
from vidlearn.task.spec import TaskSpec

HOLD_STEPS = 20  # nach der Bahn noch 1 s halten (Policy lernt, ruhig zu bleiben)
NOISE_CORR = 0.9  # Korrelation des Bahnrauschens von Schritt zu Schritt
CACHE_SUFFIXES = ("_hands", "_detections", "_object", "_preview", "_compare", "_hands_carries")


def find_video_sources(folder: str | Path, names=None) -> list[tuple[str, Path]]:
    """Videobahnen <name>.npz (ohne Zwischenergebnisse) mit nachgestellter Szene."""
    out = []
    for p in sorted(Path(folder).glob("*.npz")):
        if p.stem.endswith(CACHE_SUFFIXES) or p.stem == "synthetic" or (names and p.stem not in names):
            continue
        try:
            traj = Trajectory.load(p)
        except Exception:
            continue
        if traj.control_mode == "ee_abs" and traj.meta.get("scene") and traj.meta.get("source_kind") == "video":
            out.append((p.stem, p))
    return out


def load_sources(paths) -> list[SourceDemo]:
    return [source_from_trajectory(Trajectory.load(p), name) for name, p in paths]


def make_jobs(kind: str, n_episodes: int, n_sources: int = 1, seed0: int = 0, sigma: float = 0.0, repeats: int = 1) -> list[dict]:
    """transfer/scripted: n_episodes Szenen (Seeds seed0…), Quellen reihum. replay: jede Quelle `repeats`-mal."""
    if kind == "replay":
        return [{"kind": kind, "src": s, "seed": 0, "sigma": sigma if r else 0.0, "noise_seed": seed0 + 1000 * s + r}
                for s in range(n_sources) for r in range(repeats)]  # fmt: skip
    return [{"kind": kind, "src": i % max(n_sources, 1), "seed": seed0 + i, "sigma": sigma, "noise_seed": seed0 + i}
            for i in range(n_episodes)]  # fmt: skip


def record_episode(env, actions: np.ndarray, yaw: np.ndarray, sigma: float = 0.0, rng=None, hold_steps: int = HOLD_STEPS) -> dict:
    """Bahn ausführen und Beobachtungen + geplante Ziele aufzeichnen (env muss zurückgesetzt sein)."""
    rng = rng or np.random.default_rng(0)
    keys = ("tcp_pos", "tcp_quat", "gripper_width", "object_poses", "goal", "qpos")
    obs = env.unwrapped._get_obs()
    rec = {k: [] for k in keys}
    targets = []
    noise = np.zeros(3)
    info: dict = {}
    n = len(actions)
    for t in range(n + hold_steps):
        a = np.asarray(actions[min(t, n - 1)], float)
        for k in keys:
            rec[k].append(obs[k])
        targets.append([*a[:3], float(yaw[min(t, n - 1)]), a[7]])
        if sigma > 0 and t < n:
            noise = NOISE_CORR * noise + np.sqrt(1 - NOISE_CORR**2) * sigma * rng.standard_normal(3)
            a = a.copy()
            a[:3] += noise
        obs, _, _, _, info = env.step(a)
    return {"obs": {k: np.array(v) for k, v in rec.items()}, "target": np.array(targets, np.float32),
            "success": bool(info.get("is_success", False))}  # fmt: skip


# ---------------------------------------------------------------------------------------------- Prozesse
_W: dict = {}


def _init(task: str, sources: list[SourceDemo], grounding: dict) -> None:
    import torch  # noqa: F401  (vermeidet Thread-Überbuchung, falls torch geladen wird)

    torch.set_num_threads(1)
    _W["env"] = TabletopEnv(task=task, control_mode="ee_abs", max_steps=None)
    _W["sources"] = sources
    _W["g"] = Grounding.from_dict(grounding)


def plan_job(env, job: dict, sources: list[SourceDemo], g: Grounding) -> tuple[np.ndarray, np.ndarray, str, dict]:
    """Szene zurücksetzen und die auszuführende Bahn bestimmen → (Aktionen, Gierwinkel, Quellname, Zusatzinfo)."""
    kind = job["kind"]
    if kind == "scripted":
        from vidlearn.sim.scripted import plan

        env.reset(seed=job["seed"])
        traj = plan(env)
        return traj.actions, quat_yaw(traj.actions[:, 3:7]), "scripted", {}
    src = sources[job["src"]]
    if kind == "replay":
        env.reset(seed=0, options=src.meta.get("scene"))
        acts = np.column_stack([src.pos, np.array([topdown_quat(y) for y in src.yaw]), src.grip])
        return acts, src.yaw, src.name, {}
    if kind == "transfer":
        env.reset(seed=job["seed"])
        p, q = g.object_pose(env)
        tr = transfer(src, p, q, g.place_pos(env), *env.tcp_pose(), env.dt)
        return tr.traj.actions, tr.yaw, src.name, tr.info
    raise ValueError(f"Unbekannte Art '{kind}'")


def _run(job: dict) -> dict:
    env, g = _W["env"], _W["g"]
    t0 = time.perf_counter()
    try:
        acts, yaw, name, info = plan_job(env, job, _W["sources"], g)
        ep = record_episode(env, acts, yaw, job["sigma"], np.random.default_rng(job["noise_seed"]))
    except Exception as e:  # einzelne fehlerhafte Szene soll die Erzeugung nicht abbrechen
        return {"source": "?", "seed": job["seed"], "success": False, "error": str(e)}
    out = {"source": name, "seed": job["seed"], "kind": job["kind"], "sigma": job["sigma"], "success": ep["success"],
           "steps": len(ep["target"]), "time_s": time.perf_counter() - t0, "time_ratio": info.get("time_ratio", 1.0)}  # fmt: skip
    if ep["success"]:
        out.update(obs=ep["obs"], target=ep["target"])
    return out


def generate(jobs: list[dict], task: str, grounding: Grounding, sources: list[SourceDemo] | None = None,
             workers: int | None = None, progress: bool = True) -> tuple[list[dict], dict]:  # fmt: skip
    """Jobs ausführen (parallel). Gibt (erfolgreiche Episoden, Statistik je Quelle) zurück."""
    sources = sources or []
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 2))
    args = (task, sources, grounding.to_dict())
    results = []
    t0 = time.time()
    if workers == 1:
        _init(*args)
        it = map(_run, jobs)
    else:
        ex = ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=args)
        it = ex.map(_run, jobs, chunksize=4)
    try:
        for i, r in enumerate(it):
            results.append(r)
            if progress and (i + 1) % max(1, len(jobs) // 10) == 0:
                ok = sum(x["success"] for x in results)
                print(f"  {i + 1}/{len(jobs)} Episoden, {ok} erfolgreich ({time.time() - t0:.0f} s)", flush=True)
    finally:
        if workers != 1:
            ex.shutdown()
    stats: dict[str, dict] = {}
    for r in results:
        s = stats.setdefault(r["source"], {"tries": 0, "ok": 0})
        s["tries"] += 1
        s["ok"] += int(r["success"])
    for s in stats.values():
        s["rate"] = s["ok"] / s["tries"]
    errors = [r["error"] for r in results if "error" in r]
    if errors:
        print(f"  {len(errors)} Fehler, z. B.: {errors[0]}")
    return [r for r in results if r["success"]], stats


# ---------------------------------------------------------------------------------------------- Datensatz bauen
def ground_sources(paths, task: str) -> tuple[Grounding, dict, list]:
    """Zuordnung für die Aufgabe; je Video wird die TaskSpec (<name>_task.json) geprüft. Gibt (Grounding, Hinweise
    je Video, verwendbare Videos) zurück. Übersprungen werden Videos, deren Bahn schon in Phase 2 in der Simulation
    scheiterte oder deren TaskSpec nicht zur Aufgabe passt (z. B. mehrere bewegte Objekte)."""
    notes, usable = {}, []
    for name, p in paths:
        spec_path = Path(p).with_name(f"{Path(p).stem}_task.json")
        if not spec_path.exists():
            notes[name] = {"motion_transfer": False, "notes": ["keine TaskSpec – Standardzuordnung"]}
            usable.append((name, p))
            continue
        spec = TaskSpec.load(spec_path)
        if spec.meta.get("sim_success") is False:
            print(f"  {name}: übersprungen – Bahn gelang schon in der nachgestellten Szene nicht (Phase 2)")
            continue
        try:
            g = ground(spec, task)
        except ValueError as e:
            print(f"  {name}: übersprungen – {e}")
            continue
        notes[name] = {"motion_transfer": g.motion_transfer, "notes": g.notes}
        usable.append((name, p))
    return ground(None, task), notes, usable


def build_dataset(kind: str, task: str, out: str | Path, episodes: int = 1000, video_paths=None, sigma: float = 0.0,
                  seed0: int = 0, repeats: int = 1, workers: int | None = None, progress: bool = True) -> tuple[Path, dict]:  # fmt: skip
    """Datensatz erzeugen und speichern. kind: "transfer" (Videos objektbezogen vermehrt), "replay" (Videos in ihrer
    eigenen Szene) oder "scripted" (Experte). Gibt (Ordner, Statistik je Quelle) zurück."""
    out = Path(out)
    video_paths = list(video_paths or [])
    requested = [n for n, _ in video_paths]
    if kind in ("transfer", "replay") and not video_paths:
        raise ValueError("Keine Videobahnen gefunden – zuerst scripts/video_to_trajectory.py ausführen.")
    if kind == "scripted":
        g, notes, sources = ground(None, task), {}, []
    else:
        g, notes, video_paths = ground_sources(video_paths, task)
        if not video_paths:
            raise ValueError("Keine verwendbaren Videobahnen (siehe Hinweise oben).")
        sources = load_sources(video_paths)
    jobs = make_jobs(kind, episodes, len(sources), seed0, sigma, repeats)
    eps, stats = generate(jobs, task, g, sources, workers, progress)
    for name, s in stats.items():
        s.update(notes.get(name, {}))
    env = TabletopEnv(task=task)
    meta = {"name": out.name, "kind": kind, "task": task, "grounding": g.to_dict(), "cubes": list(env.task.scene.cubes),
            "stats": stats, "sigma": sigma, "seed0": seed0, "episodes_tried": len(jobs),
            "videos": [n for n, _ in video_paths], "videos_requested": requested,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
    env.close()
    return save_dataset(out, eps, meta), stats


def format_stats(stats: dict) -> str:
    """Übertragungsrate je Quelle als Markdown-Tabelle."""
    lines = ["| Quelle | Szenen | gelungen | Übertragungsrate | Hinweis |", "|---|---|---|---|---|"]
    for name, s in sorted(stats.items()):
        note = "Bewegungsübertragung" if s.get("motion_transfer") else ""
        lines.append(f"| {name} | {s['tries']} | {s['ok']} | {s['rate'] * 100:.0f} % | {note} |")
    tot_t = sum(s["tries"] for s in stats.values())
    tot_ok = sum(s["ok"] for s in stats.values())
    lines.append(f"| **gesamt** | {tot_t} | {tot_ok} | {tot_ok / max(tot_t, 1) * 100:.0f} % | |")
    return "\n".join(lines)
