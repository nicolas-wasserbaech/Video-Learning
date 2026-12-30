"""Daten für die Fähigkeit "bringe Objekt X zu Ziel G" in vielfältigen Szenen (Meilenstein 3.2).

Jede Episode ist *ein* Schritt (keine Mehrschritt-Demo): Zielwürfel in eine Zielscheibe, *neben* einen anderen Würfel
(Zielscheibe 6,5–12 cm daneben – "neben X" aus dem Video) oder auf einen anderen Würfel – der auch schon auf einem
dritten stehen kann (Ablegen auf Ebene 2) – oder auf eine flache Unterlage (Quader wie Buch, Brett, Schwamm aus dem
Video) bzw. auf einen Würfel, der auf einer Unterlage steht. Damit die Fähigkeit später in einer
Schrittfolge funktioniert, variieren die Szenen so, wie es Schrittfolgen mit sich bringen: 2–3 Würfel, vorgestapelte
Türme, Unterlagen als Ziel oder als Nachbar (auch mit einem Würfel darauf), Start des Arms aus einer zufälligen Pose
(dort, wo ein vorheriger Schritt geendet hätte). Die Bewegung
stammt aus den Videobahnen (objektbezogen umgerechnet, segments.transfer); behalten werden nur Episoden, die in der
Simulation gelingen *und* dabei keinen anderen Würfel verschieben (in einer Schrittfolge würde das einen früheren
Schritt zerstören). Merkmale: Ziel = obs["goal"] (Grounding goal_kind "goal").

Ausweichen lernen (`make_avoid_jobs`, 30.12.): Der Arm beginnt tief am gerade abgelegten Würfel, tief zwischen den Würfeln oder am Rand des
Arbeitsraums, und oft steht ein Würfel im Weg. Reicht die Videobewegung nicht, probiert die Simulation andere Wege – erst kleine, dann
größere Umwege – und behält den ersten, der gelingt, ohne etwas zu verschieben, und zwar auch dann noch, wenn die Bahn leicht verwackelt
(AVOID_JITTER): Ein Weg, der haarscharf vorbeiführt, taugt nicht als Vorbild, weil die Policy ihn nie genau trifft. Wie man um Hindernisse
herumkommt, steht deshalb nirgends als Regel, die Policy lernt es aus diesen Folgen.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from vidlearn.learn.datagen import load_sources, load_step_sources, record_episode
from vidlearn.learn.dataset import save_dataset
from vidlearn.learn.segments import transfer, wrap
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.ik import topdown_quat
from vidlearn.sim.scene import CUBE_HALF
from vidlearn.sim.scripted import waypoints_to_trajectory
from vidlearn.sim.tasks import SPEC_COLORS, spec_task_desc
from vidlearn.task.grounding import Grounding

SKILL_GROUNDING = Grounding("spec", "red", "goal")
P_ON, P_NEAR, P_TOWER, P_THREE, P_START = 0.4, 0.3, 0.4, 0.6, 0.6  # Anteile: auf Würfel, neben Würfel, davon
#                                                                     auf Turm; 3 Würfel; zufällige Startpose
SKILL_DATA_VERSION = 7  # 2: "neben"-Episoden; 3: Rückzug-Varianten; 4: kurze Versätze; 5: Unterlagen (ersetzen einen
#                         Teil); 6: Unterlagen zusätzlich + Objektmaße aufgezeichnet; 7: dazu Schritte der
#                         Mehrschritt-Videos als Bewegungsquellen (phase3_skill7_<n>)
# Schritt-Quellen (datagen.step_sources_from_trajectory): Die Einzelschritt-Videos zeigen fast nur Ablegen auf dem
# Tisch; Würfel-auf-Würfel steckt in den Mehrschritt-Videos (Video_16–20). Die Policies v4 vom 27.11. hatten mit
# Video_20 (damals als ein Schritt erkannt) eine solche Quelle und lagen in den Stapel-Clips 30–40 Punkte höher.
STEP_SOURCES = True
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
# v5: Seit Teil G stehen in den Video-Szenen flache Unterlagen-Quader (halbe Kanten 3,5–10 cm, halbe Höhe 1,5–2,4 cm).
# Die Fähigkeit kannte "auf" nur als Würfel auf Würfel (Zielhöhe 7,5/12,5 cm) und Nachbarn nur als Würfel – auf einer
# Unterlage liegt das Ziel bei ≈ 5,5 cm, ein Würfel darauf bei ≈ 8 cm, ein Turm darauf bei ≈ 10,5 cm (TT9, TT15, T21:
# Loslassen vor der Unterlage, Schweben ohne Loslassen, Greifen zu hoch). Ein Anteil der Episoden bekommt deshalb eine
# Unterlage (immer das letzte Objekt, höchstens 3 Objekte): als Ziel ("auf"), mit einem Würfel darauf als Ziel ("turm"),
# oder als Nachbar bei Zielscheibe/"neben" ("zone", "near"; bei "zone" oft mit einem Würfel darauf). Eigene
# Zufallsfolge: mit P_PLATFORM = 0 entstehen genau die v4-Aufträge.
# v6: v5 *ersetzte* 35 % der Aufträge – Würfel-auf-Würfel-Episoden fielen von 480 auf 291, 2er-Stapel 67 → 56 %,
# 3er-Turm 37 → 24 %, Ausbeute Training 81 → 71 % (data/experiments/20261204_220228). Seit v6 kommen die
# Unterlagen-Aufträge *zusätzlich* (P_PLATFORM × n weitere Aufträge); die ersten n sind genau die v4-Aufträge.
P_PLATFORM = 0.35
PLATFORM_KINDS = {"auf": 0.35, "turm": 0.2, "zone": 0.3, "near": 0.15}
PLATFORM_HALF_XY, PLATFORM_HALF_Z = (0.035, 0.10), (0.01, 0.025)
P_ON_PLATFORM = 0.5  # "zone": Anteil mit einem Würfel auf der Unterlage


def skill_desc(n_cubes: int, goal: str, platform=None, ref: int = 1) -> dict:
    """Einschritt-Aufgabe: Würfel 0 ("red") in Zielscheibe 0 bzw. auf Objekt `ref` ("near" nutzt die Zielscheibe,
    die neben Würfel 1 gelegt wird – siehe setup_scene). platform: halbe Kanten [hx, hy, hz] des letzten Objekts
    (flache Unterlage) oder None."""
    step = {"obj": 0, "goal": "on", "ref": ref} if goal == "on" else {"obj": 0, "goal": "zone"}
    sizes = None if platform is None else [None] * (n_cubes - 1) + [list(platform)]
    return spec_task_desc(n_cubes, [step], sizes)


def job_desc(job: dict) -> dict:
    """Aufgabenbeschreibung eines Auftrags aus make_skill_jobs."""
    return skill_desc(job["cubes"], job["goal"], job.get("platform"), job.get("ref", 1))


def _platform_job(job: dict, rp) -> dict:
    """Auftrag mit Unterlage (letztes Objekt): Art, Maße und Objektzahl aus der eigenen Zufallsfolge rp."""
    kinds = list(PLATFORM_KINDS)
    kind = kinds[int(rp.choice(len(kinds), p=list(PLATFORM_KINDS.values())))]
    half = [round(float(rp.uniform(*PLATFORM_HALF_XY)), 3), round(float(rp.uniform(*PLATFORM_HALF_XY)), 3),
            round(float(rp.uniform(*PLATFORM_HALF_Z)), 3)]  # fmt: skip
    on_plat = kind == "turm" or (kind == "zone" and rp.random() < P_ON_PLATFORM)
    n = 3 if (kind in ("turm", "near") or on_plat or rp.random() < P_THREE) else 2
    goal = {"auf": "on", "turm": "on", "zone": "zone", "near": "near"}[kind]
    return {**job, "goal": goal, "cubes": n, "tower": False, "platform": half, "plat_kind": kind,
            "on_plat": bool(on_plat), "ref": n - 1 if kind == "auf" else 1,
            "short": bool(kind == "zone" and rp.random() < P_SHORT)}  # fmt: skip


def _base_job(rng, seed: int, n_sources: int) -> dict:
    u = rng.random()
    goal = "on" if u < P_ON else ("near" if u < P_ON + P_NEAR else "zone")
    on = goal == "on"
    n_cubes = 3 if (rng.random() < P_THREE or (on and rng.random() < P_TOWER)) else 2
    return {"seed": seed, "src": int(rng.integers(n_sources)), "goal": goal,
            "cubes": n_cubes, "tower": bool(on and n_cubes == 3 and rng.random() < P_TOWER),
            "start": bool(rng.random() < P_START),
            "short": bool(goal == "zone" and rng.random() < P_SHORT)}  # fmt: skip


def make_skill_jobs(n: int, n_sources: int, seed0: int = 0, p_platform: float | None = None) -> list[dict]:
    """n Aufträge wie v4 (Würfel), dann round(p_platform · n) zusätzliche Unterlagen-Aufträge (Szenen-Seeds danach)."""
    p_platform = P_PLATFORM if p_platform is None else p_platform
    rng = np.random.default_rng(seed0)
    rp = np.random.default_rng(seed0 + 7919)  # Unterlagen: eigene Zufallsfolge (die ersten n bleiben die v4-Aufträge)
    jobs = [_base_job(rng, seed0 + i, n_sources) for i in range(n)]
    for k in range(int(round(p_platform * n))):
        jobs.append(_platform_job(_base_job(rng, seed0 + n + k, n_sources), rp))
    return jobs


# ------------------------------------------------------------------------------------------------ Ausweichen
AVOID_SEED0 = 110000  # Szenen-Seeds der Ausweich-Daten, Proben mit Policies ab AVOID_PROBE_SEED0
AVOID_PROBE_SEED0 = 130000
AVOID_STARTS = {"abgelegt": 0.6, "tief": 0.2, "rand": 0.2}
P_IN_THE_WAY = 0.5  # Anteil der Zielscheiben-Aufträge mit einem Würfel zwischen Gegenstand und Ziel
P_AVOID_STACK = 0.5  # Anteil der übrigen Aufträge, in denen schon ein Stapel steht: weiterbauen ("auf") oder daneben ablegen
AVOID_TRIES = 12  # erster Versuch = Videobewegung, danach zufällige Umwege, die von Versuch zu Versuch größer werden dürfen
AVOID_CHECKS, AVOID_JITTER = 2, 0.005  # so oft muss der Weg auch verwackelt gelingen; Streuung [m]
# Beim Schrittwechsel hat der Greifer gerade erst losgelassen: Er öffnet sich noch und sitzt etwas über der Würfelmitte. Die ersten Übungen
# begannen mit ganz offenem, ruhendem Greifer – jeder vierte Wechsel ging dann in den ersten 0,4 s schief (sequencer, ohne festes Abheben).
RELEASE_DZ, RELEASE_ACROSS = (0.009, 0.004), 0.003  # Greifer über der Würfelmitte (Mittel, Streuung), Versatz quer zu den Fingern [m]
AVOID_DATA_VERSION = 2  # 1: Start mit offenem Greifer (phase3_skill7_ausweichen_reserve_<n>); 2: Start mitten im Loslassen
EDGE_LO, EDGE_HI = np.array([0.28, -0.32]), np.array([0.72, 0.32])  # Rand des Arbeitsraums (retarget.WS_LO/WS_HI)


def make_avoid_jobs(n: int, n_sources: int, seed0: int = AVOID_SEED0, tries: int = AVOID_TRIES, checks: int = AVOID_CHECKS) -> list[dict]:
    """Aufträge, in denen die gerade Bewegung oft etwas umstößt (siehe Modul-Docstring)."""
    rng = np.random.default_rng(seed0)
    jobs = []
    for i in range(n):
        j = _base_job(rng, seed0 + i, n_sources)
        j.update(start=False, start_at=str(rng.choice(list(AVOID_STARTS), p=list(AVOID_STARTS.values()))), variants=int(tries),
                 checks=int(checks))
        if j["goal"] == "zone" and rng.random() < P_IN_THE_WAY:
            j.update(short=False, cubes=3, in_the_way=True)
        elif rng.random() < P_AVOID_STACK:
            j.update(cubes=3, **({"tower": True} if j["goal"] == "on" else {"stacked": True}))
        jobs.append(j)
    return jobs


def build_avoid_dataset(out: str | Path, video_paths, step_paths=(), n: int = 2400, workers: int | None = None, tries: int = AVOID_TRIES,
                        progress: bool = True, skip_steps=()) -> tuple[Path, list[dict]]:  # fmt: skip
    """Ausweich-Übungen aus denselben Videobahnen wie der Fähigkeitsdatensatz; (Ordner, Ergebnisse je Szene ohne Aufzeichnung)."""
    sources, steps = skill_sources(video_paths, step_paths, progress, skip_steps)
    meta = {"kind": "ausweichen", "videos": [n_ for n_, _ in video_paths], "step_sources": [s.name for s in steps], "jitter": AVOID_JITTER,
            **({"skip_steps": sorted(skip_steps)} if skip_steps else {})}  # fmt: skip
    return build_jobs_dataset(out, sources, make_avoid_jobs(n, len(sources), tries=tries), workers, progress, meta)


def _detour(rng, size: float) -> dict:
    """Zufälliger Umweg (segments.transfer variant); size 0…1 = wie groß er höchstens ausfällt."""
    off = lambda: [*(rng.normal(0, 0.06, 2) * size), float(rng.uniform(0, 0.25) * size)]  # noqa: E731
    return {"leave": off(), "arrive": off(), "side": float(rng.uniform(-0.12, 0.12) * size), "rise": float(rng.uniform(0, 0.12) * size),
            "turn": float(rng.uniform(-TURN_MAX, TURN_MAX) * size), "lift": float(rng.uniform(0, LIFT_MAX) * size)}  # fmt: skip


def _setup_in_the_way(env, job: dict, rng) -> dict:
    """Würfel 2 ungefähr auf der Strecke von Würfel 0 zur Zielscheibe."""
    from vidlearn.sim.tasks import WORKSPACE_HI, WORKSPACE_LO

    env.reset(seed=job["seed"])
    colors = env.task.scene.cubes
    pose = {c: _pose(env, i)[:3] for i, c in enumerate(colors)}
    a, other = np.array(pose[colors[0]][:2]), np.array(pose[colors[1]][:2])
    for _ in range(500):
        z = rng.uniform(WORKSPACE_LO, WORKSPACE_HI)
        d = float(np.linalg.norm(z - a))
        m = a + rng.uniform(0.35, 0.65) * (z - a) + rng.normal(0, 0.02, 2)
        if d >= 0.2 and min(np.linalg.norm(m - a), np.linalg.norm(m - z), np.linalg.norm(m - other), np.linalg.norm(z - other)) >= 0.09:
            pose[colors[2]] = [*m.tolist(), float(rng.uniform(-np.pi / 4, np.pi / 4))]
            obs, _ = env.reset(seed=job["seed"], options={"cubes": pose, "zones": [z.tolist()]})
            return obs
    raise RuntimeError("kein Platz für ein Hindernis")


def _move_to_start(env, where: str, rng) -> dict:
    """Arm mit offenem Greifer in die Anfangslage bringen: um einen anderen Würfel ("abgelegt": wie direkt nach dem Loslassen), dicht über dem
    Tisch ("tief") oder am Rand des Arbeitsraums ("rand"). Von oben, damit dabei nichts umfällt."""
    cubes = [np.array(_pose(env, i)) for i in range(len(env.task.scene.cubes))]
    if where == "abgelegt":
        k = max(range(1, len(cubes)), key=lambda i: (round(cubes[i][3], 2), rng.random()))  # der oberste, sonst irgendeiner
        x, y, yaw, z = cubes[k]
        yaw = float(wrap(4 * yaw) / 4)  # an den Flächen, möglichst wenig gedreht
        across = float(np.clip(rng.normal(0, RELEASE_ACROSS), -0.01, 0.01))
        x, y, z = x + across * np.cos(yaw), y + across * np.sin(yaw), z + float(np.clip(rng.normal(*RELEASE_DZ), 0.0, 0.02))
    else:
        yaw = float(rng.uniform(-0.5, 0.5))
        for _ in range(500):
            xy = rng.uniform(EDGE_LO, EDGE_HI)
            z = float(rng.uniform(0.025, 0.1) if where == "tief" else rng.uniform(0.03, 0.3))
            if where == "rand":
                j = int(rng.integers(2))
                xy[j] = (EDGE_LO if rng.random() < 0.5 else EDGE_HI)[j]
            if all(np.linalg.norm(xy - c[:2]) > 0.085 or z > c[3] + 0.09 for c in cubes):
                break
        else:
            raise RuntimeError("kein freier Platz für den Greifer")
        x, y = xy
    p0, q0 = env.tcp_pose()
    q = topdown_quat(yaw)
    pre = waypoints_to_trajectory(p0, q0, 0.0, [(np.array([x, y, max(z + 0.12, 0.2)]), q, 0.0, 1.2), (np.array([x, y, z]), q, 0.0, 0.8)], env.dt, {})
    for a in [*pre.actions, *[pre.actions[-1]] * 4]:
        obs, *_ = env.step(a)
    if where == "abgelegt":
        obs = _let_go(env, pre.actions[-1])
    now = [np.array(_pose(env, i)) for i in range(len(cubes))]
    if max(float(np.linalg.norm(b[[0, 1, 3]] - a[[0, 1, 3]])) for a, b in zip(cubes, now)) > 0.005:
        raise RuntimeError("Anfangslage nicht erreichbar, ohne etwas zu verschieben")
    return obs


def _let_go(env, action: np.ndarray) -> dict:
    """Den Würfel zwischen den Fingern kurz fassen und loslassen, bis der Sequenzer weiterschalten würde (OPEN_WIDTH)."""
    from vidlearn.learn.sequencer import OPEN_WIDTH

    hold, free = np.array(action, float), np.array(action, float)
    hold[7], free[7] = 1.0, 0.0
    for _ in range(12):
        obs, *_ = env.step(hold)
    for _ in range(20):
        obs, *_ = env.step(free)
        if float(np.ravel(obs["gripper_width"])[0]) > OPEN_WIDTH:
            return obs
    raise RuntimeError("Greifer öffnet sich nicht")


_K: dict = {}
ENV_CACHE = 24  # Umgebungen je Prozess (Unterlagen haben zufällige Maße – eine Umgebung kostet ≈ 0,1 s)


def _env_for(desc: dict) -> TabletopEnv:
    key = json.dumps(desc, sort_keys=True)
    envs = _K.setdefault("envs", {})
    if key not in envs:
        if len(envs) >= ENV_CACHE:
            envs.pop(next(iter(envs))).close()
        envs[key] = TabletopEnv(task=desc, control_mode="ee_abs", max_steps=None)
    return envs[key]


def _pose(env, i: int) -> list:
    """[x, y, yaw, z] von Objekt i (für reset-Optionen)."""
    from vidlearn.learn.features import quat_yaw

    adr = env.task.cube_qadr[env.task.scene.cubes[i]]
    q = env.data.qpos[adr : adr + 7]
    return [float(q[0]), float(q[1]), float(quat_yaw(q[3:7])), float(q[2])]


def _setup_platform(env, job: dict, rng) -> dict:
    """Szene mit Unterlage (letztes Objekt, zufällig mit großem Abstand aufgestellt): ggf. Würfel 1 irgendwo auf ihre
    Oberseite, Zielscheibe neben Würfel 1 ("near") bzw. nahe am bewegten Würfel ("short") – frei von der Unterlage."""
    from vidlearn.sim.tasks import NEAR_MIN, WORKSPACE_HI, WORKSPACE_LO

    obs, _ = env.reset(seed=job["seed"])
    colors = env.task.scene.cubes
    n, ip = len(colors), len(colors) - 1
    pose = {c: _pose(env, i) for i, c in enumerate(colors)}
    hp = env.task.half(ip)
    if job.get("on_plat"):
        px, py, pyaw, _ = pose[colors[ip]]
        lim = np.maximum(hp[:2] - CUBE_HALF - 0.005, 0.0)
        u = rng.uniform(-lim, lim)
        c, s = np.cos(pyaw), np.sin(pyaw)
        pose[colors[1]] = [px + c * u[0] - s * u[1], py + s * u[0] + c * u[1], float(rng.uniform(-0.3, 0.3)),
                           2 * hp[2] + CUBE_HALF]  # fmt: skip
    zones = env.task.zones[:, :2].tolist()
    if job["goal"] == "near" or job.get("short"):
        xy = [np.array(pose[c][:2]) for c in colors]
        rad = [CUBE_HALF * np.sqrt(2)] * n
        rad[ip] = float(np.hypot(*hp[:2]))
        anchor, lo_hi = (1, (NEAR_MIN, 0.12)) if job["goal"] == "near" else (0, SHORT_RANGE)
        for _ in range(200):
            ang, dist = rng.uniform(-np.pi, np.pi), rng.uniform(*lo_hi)
            t = xy[anchor] + dist * np.array([np.cos(ang), np.sin(ang)])
            ok = (t >= WORKSPACE_LO - 0.03).all() and (t <= WORKSPACE_HI + 0.03).all()
            if ok and all(np.linalg.norm(t - xy[j]) >= max(0.08, rad[j] + 0.05) for j in range(n) if j != anchor):
                zones = [t.tolist()]
                break
        else:
            raise RuntimeError("kein freier Platz für die Zielscheibe")
    obs, _ = env.reset(seed=job["seed"], options={"cubes": pose, "zones": zones})
    return obs


def setup_scene(env, job: dict, rng) -> dict:
    """Szene zurücksetzen (ggf. Würfel 1 auf Würfel 2 gestapelt) und Arm in eine zufällige Startpose fahren.
    Gibt die aktuelle Beobachtung zurück."""
    if job.get("platform"):
        obs = _setup_platform(env, job, rng)
    elif job.get("in_the_way"):
        obs = _setup_in_the_way(env, job, rng)
    else:
        obs = _setup_cubes(env, job, rng)
    if job.get("start_at"):
        return _move_to_start(env, job["start_at"], rng)
    if job["start"]:  # wie nach einem vorherigen Schritt: Arm irgendwo über dem Tisch
        p0, q0 = env.tcp_pose()
        target = np.array([rng.uniform(0.35, 0.62), rng.uniform(-0.22, 0.22), rng.uniform(0.1, 0.25)])
        pre = waypoints_to_trajectory(p0, q0, 0.0, [(target, topdown_quat(rng.uniform(-0.5, 0.5)), 0.0, 1.5)], env.dt, {})
        for a in pre.actions:
            obs, *_ = env.step(a)
    return obs


def _setup_cubes(env, job: dict, rng) -> dict:
    """Szene nur mit Würfeln (bis v4)."""
    obs, _ = env.reset(seed=job["seed"])
    if job["tower"] or job.get("stacked"):  # Würfel 1 auf Würfel 2 (tower: das Ziel liegt dann auf Ebene 2)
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
            if ok and all(np.linalg.norm(t - xy[j]) >= 0.08 for j in range(len(xy)) if np.linalg.norm(xy[j] - xy[anchor]) > 0.02):
                cubes = {c: _pose(env, i) if job.get("stacked") else [*xy[i], 0.0] for i, c in enumerate(env.task.scene.cubes)}
                obs, _ = env.reset(seed=job["seed"], options={"cubes": cubes, "zones": [t.tolist()]})
                break
        else:
            raise RuntimeError("kein freier Platz neben dem Bezugswürfel")
    return obs


def _kinit(sources) -> None:
    import torch

    torch.set_num_threads(1)
    _K["sources"] = sources


def _try(env, job: dict, src, variant, sigma: float = 0.0, rng=None) -> tuple[dict, bool]:
    """Szene des Auftrags aufbauen und die Videobewegung (ggf. abgewandelt, ggf. verwackelt) ausführen: (Episode, etwas verschoben?)."""
    setup_scene(env, job, np.random.default_rng(job["seed"] + 991))  # jedes Mal dieselbe Szene
    p, q = env.task.cube_xyz(env.data, 0), env.data.qpos[env.task.cube_qadr["red"] + 3 : env.task.cube_qadr["red"] + 7].copy()
    tr = transfer(src, p, q, env.task.step_target(env.data, 0), *env.tcp_pose(), env.dt, variant=variant)
    others0 = np.array([env.task.cube_xyz(env.data, i) for i in range(1, len(env.task.scene.cubes))])
    ep = record_episode(env, tr.traj.actions, tr.yaw, sigma, rng)
    others1 = np.array([env.task.cube_xyz(env.data, i) for i in range(1, len(env.task.scene.cubes))])
    return ep, bool(len(others0)) and float(np.abs(others1 - others0).max()) > MAX_DISTURB


def _krun(job: dict) -> dict:
    src = _K["sources"][job["src"]]
    env = _env_for(job_desc(job))
    rng_v, rng_c = np.random.default_rng(job["seed"] + 4242), np.random.default_rng(job["seed"] + 77)
    first_disturbed, shaky = None, 0
    tries = int(job.get("variants", VARIANTS))
    for attempt in range(tries):
        variant = None if attempt == 0 else _detour(rng_v, attempt / (tries - 1)) if job.get("start_at") else {"turn": float(rng_v.uniform(-TURN_MAX, TURN_MAX)),
                                             "lift": float(rng_v.uniform(0.0, LIFT_MAX))}  # fmt: skip
        try:
            ep, disturbed = _try(env, job, src, variant)
            if first_disturbed is None:
                first_disturbed = disturbed
            good = ep["success"] and not disturbed
            for _ in range(int(job.get("checks", 0)) if good else 0):  # gelingt der Weg auch leicht verwackelt?
                ep_c, disturbed_c = _try(env, job, src, variant, AVOID_JITTER, rng_c)
                if disturbed_c or not ep_c["success"]:
                    good = False
                    shaky += 1
                    break
        except Exception as e:  # einzelne fehlerhafte Szene soll die Erzeugung nicht abbrechen
            return {"source": src.name, "seed": job["seed"], "success": False, "error": str(e), **job}
        if good:
            break
    out = {"source": src.name, "success": good, "disturbed": disturbed,
           "first_disturbed": bool(first_disturbed), "attempt": attempt, "shaky": shaky, "variant": variant,
           "steps": len(ep["target"]), **job}  # fmt: skip
    if out["success"]:
        out.update(obs=ep["obs"], target=ep["target"])
    return out


def build_skill_dataset(out: str | Path, video_paths, episodes: int = 2400, seed0: int = 0, workers: int | None = None,
                        variants: int = VARIANTS, progress: bool = True, step_paths=(), skip_steps=()) -> Path:  # fmt: skip
    """Fähigkeitsdatensatz aus Videobahnen erzeugen und speichern (Format wie dataset.save_dataset). step_paths:
    Mehrschritt-Videobahnen, deren einzelne Schritte zusätzliche Quellen werden (datagen.load_step_sources), ohne die in
    skip_steps (nicht verstanden, datagen.understood_only)."""
    sources, steps = skill_sources(video_paths, step_paths, progress, skip_steps)
    jobs = [{**j, "variants": int(variants)} for j in make_skill_jobs(episodes, len(sources), seed0)]
    t0 = time.time()
    res = run_skill_jobs(sources, jobs, workers, progress)
    meta = {"kind": "skill", "videos": [n for n, _ in video_paths], "step_sources": [s.name for s in steps],
            **({"skip_steps": sorted(skip_steps)} if skip_steps else {}), "time_s": time.time() - t0}
    return _save_skill_episodes(out, res, meta)


def skill_sources(video_paths, step_paths=(), progress: bool = True, skip_steps=()) -> tuple[list, list]:
    """Bewegungsquellen der Fähigkeitsdaten: Einzelschritt-Videobahnen + Schritte der Mehrschritt-Videos.
    Gibt (alle Quellen, nur die Schritt-Quellen) zurück."""
    steps = load_step_sources(step_paths, verbose=progress, skip=skip_steps)
    return load_sources(video_paths) + steps, steps


def run_skill_jobs(sources, jobs: list[dict], workers: int | None = None, progress: bool = True) -> list[dict]:
    """Aufträge (make_skill_jobs) parallel ausführen: Szene aufbauen, Videobewegung übertragen, aufzeichnen (_krun)."""
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 2))
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_kinit, initargs=(sources,)) as ex:
        for i, r in enumerate(ex.map(_krun, jobs, chunksize=4)):
            res.append(r)
            if progress and (i + 1) % max(1, len(jobs) // 10) == 0:
                print(f"  {i + 1}/{len(jobs)} Episoden, {sum(x['success'] for x in res)} erfolgreich ({time.time() - t0:.0f} s)", flush=True)
    return res


def job_kind(job: dict) -> str:
    """Art eines Auftrags (für Statistiken): auf Würfel, auf Turm, neben Würfel, Zielscheibe, kurzer Versatz, Unterlagen."""
    if job.get("start_at"):
        start = {"abgelegt": "Start am abgelegten Würfel", "tief": "Start dicht über dem Tisch", "rand": "Start am Rand"}[job["start_at"]]
        return start + (", Würfel im Weg" if job.get("in_the_way") else ", Stapel" if job["tower"] or job.get("stacked") else "")
    if job.get("plat_kind"):
        return {"auf": "auf Unterlage", "turm": "auf Würfel auf Unterlage", "zone": "Zielscheibe, Unterlage daneben",
                "near": "neben Würfel, Unterlage daneben"}[job["plat_kind"]]  # fmt: skip
    if job.get("short"):
        return "kurzer Versatz"
    return "auf Turm" if job["tower"] else {"on": "auf Würfel", "near": "neben Würfel"}.get(job["goal"], "Zielscheibe")


def _save_skill_episodes(out: str | Path, res: list[dict], meta: dict) -> Path:
    """Erfolgreiche Episoden + Statistik je Art speichern (Format wie dataset.save_dataset)."""
    eps = [{"obs": r["obs"], "target": r["target"], "source": r["source"], "seed": r["seed"], "goal": r["goal"],
            "tower": r["tower"], "start": r["start"], "cubes_n": r["cubes"], "platform": r.get("plat_kind")}
           for r in res if r["success"]]  # fmt: skip
    stats: dict[str, dict] = {}
    for r in res:
        key = job_kind(r)
        st = stats.setdefault(key, {"tries": 0, "ok": 0, "disturbed": 0, "first_disturbed": 0, "rescued": 0})
        st["tries"] += 1
        st["ok"] += int(r["success"])
        st["disturbed"] += int(r.get("disturbed", False))  # auch nach allen Varianten noch verschoben
        st["first_disturbed"] += int(r.get("first_disturbed", False))  # erster Versuch verschob etwas
        st["rescued"] += int(r["success"] and r.get("attempt", 0) > 0)  # erst eine Variante gelang
    per_source: dict[str, list[int]] = {}  # Quelle -> [Versuche, behalten]
    for r in res:
        c = per_source.setdefault(r["source"], [0, 0])
        c[0] += 1
        c[1] += int(r["success"])
    meta = {"name": Path(out).name, "task": "spec", "grounding": SKILL_GROUNDING.to_dict(),
            "cubes": list(SPEC_COLORS[:3]), "stats": stats, "per_source": per_source, **meta}  # fmt: skip
    # Beobachtungen haben je nach Würfelzahl unterschiedlich viele Objektposen: auf 3 auffüllen (fern, ruhend)
    for e in eps:
        poses = e["obs"]["object_poses"]
        if poses.shape[1] < 3:
            far = np.zeros((len(poses), 3 - poses.shape[1], 7), np.float32)
            far[..., :3] = [2.0, 2.0, CUBE_HALF]
            far[..., 3] = 1.0
            e["obs"]["object_poses"] = np.concatenate([poses, far], axis=1)
        half = e["obs"].get("object_half")
        if half is not None and half.shape[1] < 3:
            pad = np.full((len(half), 3 - half.shape[1], 3), CUBE_HALF, np.float32)
            e["obs"]["object_half"] = np.concatenate([half, pad], axis=1)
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

    keys = ("tcp_pos", "tcp_quat", "gripper_width", "object_poses", "goal", "qpos", "object_half")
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
    env = _env_for(job_desc(job))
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


# ---------------------------------------------------------------------------------------------- Datensteuerung
# Fähigkeitsdaten gezielt dort erzeugen, wo die Policies eines Laufs uneinig sind (ensemble.EnsembleMonitor, 06.12.:
# die relative Uneinigkeit rel_max trennt Fehlschläge von Erfolgen mit AUC 0,83–0,90). Ein Vorrat neuer Szenen (gleiche
# Mischung wie make_skill_jobs, eigene Seeds) wird von den Policies selbst gespielt – je Szene handelt eine von ihnen,
# die übrigen werden nebenbei befragt; die Szenen mit der größten Uneinigkeit bekommen Demos aus den Videobahnen wie
# sonst (_krun, Übertragung der Videobewegung). Gegenprobe: gleich viele zufällig gewählte Szenen aus demselben Vorrat
# (trennt „mehr Daten“ von „Daten an der richtigen Stelle“). Ob die Policy dabei Erfolg hatte, wird nur berichtet, nicht
# zur Auswahl genutzt – die Uneinigkeit braucht kein Erfolgsurteil (auf dem echten Roboter gäbe es keins).
STEER_SEED0 = 90000  # Szenen-Seeds des Vorrats (Daten 0…, Test 10000…, Selbstverbesserung 50000…, RL 70000…)
STEER_SCORES = ("rel_max", "d_max", "d_mean", "z_max", "z_feat")

_S: dict = {}


def _sinit(policy_paths: list[str]) -> None:
    import torch

    from vidlearn.learn.sequencer import make_seq_agent

    torch.set_num_threads(1)
    _S["agents"] = [make_seq_agent({"kind": "seq_bc", "path": p, "ensemble": list(policy_paths)}) for p in policy_paths]


def _srun(job: dict) -> dict:
    agent = _S["agents"][job["act"] % len(_S["agents"])]
    env = _env_for(job_desc(job))
    try:
        setup_scene(env, job, np.random.default_rng(job["seed"] + 991))
        n = len(env.task.scene.cubes)
        others0 = np.array([env.task.cube_xyz(env.data, i) for i in range(1, n)])
        ep = record_policy_episode(env, agent)
        others1 = np.array([env.task.cube_xyz(env.data, i) for i in range(1, n)])
        disturbed = bool(len(others0)) and float(np.abs(others1 - others0).max()) > MAX_DISTURB
    except Exception as e:  # einzelne fehlerhafte Szene soll die Bewertung nicht abbrechen
        return {**job, "error": str(e), "rel_max": None}
    w = agent.monitor.summary() if agent.monitor is not None else {}
    return {**job, "success": bool(ep["success"]), "disturbed": disturbed, "steps": len(ep["target"]),
            **{k: w.get(k) for k in STEER_SCORES}}  # fmt: skip


def score_skill_jobs(policy_paths, jobs: list[dict], workers: int | None = None, progress: bool = True) -> list[dict]:
    """Jede Szene des Vorrats einmal von den Policies spielen lassen (handelnde Policy reihum, die übrigen messen die
    Uneinigkeit). Ergebnis je Auftrag: Auftrag + act + success, disturbed, steps, rel_max, d_max, d_mean, z_max, z_feat."""
    from vidlearn.learn.sequencer import default_workers

    paths = [str(p) for p in policy_paths]
    if len(paths) < 2:
        raise ValueError("Datensteuerung braucht mindestens zwei Policies (Uneinigkeit)")
    jobs = [{**j, "act": i % len(paths)} for i, j in enumerate(jobs)]
    workers = workers or default_workers()
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_sinit, initargs=(paths,)) as ex:
        for i, r in enumerate(ex.map(_srun, jobs, chunksize=4)):
            res.append(r)
            if progress and (i + 1) % max(1, len(jobs) // 10) == 0:
                print(f"  {i + 1}/{len(jobs)} Szenen bewertet, Policy-Erfolg "
                      f"{np.mean([bool(x.get('success')) for x in res]) * 100:.0f} % ({time.time() - t0:.0f} s)", flush=True)
    return res


def select_jobs(scored: list[dict], k: int, mode: str = "uneinig", seed: int = 0) -> list[dict]:
    """k Szenen aus dem bewerteten Vorrat: "uneinig" = größte relative Uneinigkeit (rel_max), "zufall" = zufällig
    (Gegenprobe, gleicher Vorrat). Rückgabe ohne die Bewertungsfelder, in der Reihenfolge des Vorrats."""
    ok = [i for i, r in enumerate(scored) if r.get("rel_max") is not None]
    k = min(k, len(ok))
    if mode == "uneinig":
        chosen = sorted(sorted(ok, key=lambda i: -scored[i]["rel_max"])[:k])
    elif mode == "zufall":
        chosen = sorted(np.random.default_rng(seed).choice(ok, k, replace=False).tolist())
    else:
        raise ValueError(f"unbekannte Auswahl '{mode}' (uneinig | zufall)")
    drop = {"act", "success", "disturbed", "steps", "error", *STEER_SCORES}
    return [{x: v for x, v in scored[i].items() if x not in drop} for i in chosen]


def build_jobs_dataset(out: str | Path, sources, jobs: list[dict], workers: int | None = None, progress: bool = True,
                       meta: dict | None = None) -> tuple[Path, list[dict]]:  # fmt: skip
    """Fähigkeitsdatensatz für vorgegebene Aufträge (z. B. select_jobs) mit schon geladenen Quellen (skill_sources).
    meta: z. B. videos, step_sources, Auswahl. Gibt (Pfad, Ergebnisse je Auftrag ohne Aufzeichnung) zurück."""
    if max(j["src"] for j in jobs) >= len(sources):
        raise ValueError("Aufträge passen nicht zu den Quellen (src außerhalb)")
    t0 = time.time()
    res = run_skill_jobs(sources, jobs, workers, progress)
    path = _save_skill_episodes(out, res, {"kind": "skill", "time_s": time.time() - t0, **(meta or {})})
    return path, [{k: v for k, v in r.items() if k not in ("obs", "target")} for r in res]
