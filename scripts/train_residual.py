"""Residual-RL (Roadmap B4): Korrektur zur Fähigkeits-Policy mit PPO lernen und mit der Basis vergleichen.

    python scripts/train_residual.py                         # 60 Iterationen à 6 × 512 Schritte, dann Vergleich
    python scripts/train_residual.py --iters 2 --envs 2 --horizon 64 --n 10 --yield-n 0    # Kurzprobe

Läuft auf der CPU (Simulationsprozesse); neben einer Videoauswertung mit --envs begrenzen. Ergebnis:
data/experiments/<zeit>/residual.md (Standardaufgaben Basis vs. Basis + Korrektur, Ausbeute in den Video-Szenen).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_multistep import STANDARD_TASKS, describe, n_cubes  # noqa: E402

from vidlearn.learn.evaluate import TEST_SEED0  # noqa: E402
from vidlearn.learn.rl import train_residual  # noqa: E402
from vidlearn.learn.sequencer import evaluate_spec, mean_steps_done, video_scene_task  # noqa: E402
from vidlearn.paths import DATA_DIR, VIDEO_OUT_DIR  # noqa: E402
from vidlearn.sim.tasks import spec_task_desc  # noqa: E402
from vidlearn.sim.trajectory import Trajectory  # noqa: E402

V4 = DATA_DIR / "experiments" / "20261127_185012" / "policies" / "skill_flow_s0.pt"


def compare(agents: dict, n: int, workers, tasks_dir: Path | None, yield_n: int) -> dict:
    res = {}
    for name, steps in STANDARD_TASKS.items():
        desc = spec_task_desc(n_cubes(steps), steps)
        for label, spec in agents.items():
            r = evaluate_spec(f"{name}: {label}", spec, desc, n, TEST_SEED0, workers)
            res.setdefault(name, {})[label] = (r.rate, mean_steps_done(r))
            print(f"  {name} – {label}: {r.rate * 100:.0f} % (Schritte {mean_steps_done(r):.2f})", flush=True)
    if yield_n > 0 and tasks_dir is not None:
        for p in sorted(Path(tasks_dir).glob("*_task.json")):
            npz = p.with_name(p.stem.removesuffix("_task") + ".npz")
            vs = video_scene_task(Trajectory.load(npz)) if npz.exists() else None
            if vs is None:
                continue
            for label, spec in agents.items():
                r = evaluate_spec(p.stem, spec, vs[0], yield_n, TEST_SEED0, workers, scene=vs[1])
                res.setdefault("Ausbeute", {}).setdefault(label, []).append(r.rate)
        for label, rates in res.get("Ausbeute", {}).items():
            print(f"  Ausbeute – {label}: {np.mean(rates) * 100:.0f} % ({sum(x >= 0.5 for x in rates)} von {len(rates)})")
    return res


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path, default=V4, help="feste Fähigkeits-Policy (Basis)")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--envs", type=int, default=6, help="parallele Simulationsprozesse")
    ap.add_argument("--horizon", type=int, default=512, help="Schritte je Prozess und Iteration")
    ap.add_argument("--mode", choices=("single", "multi", "mix"), default="multi",
                    help="Trainingsszenen: Einzelschritt (Fähigkeit), Mehrschritt-Aufgaben oder beides")
    ap.add_argument("--init", type=Path, help="vorhandene Korrektur (residual.pt) fortsetzen")
    ap.add_argument("--n", type=int, default=100, help="Test-Szenen je Standardaufgabe")
    ap.add_argument("--yield-n", type=int, default=20)
    ap.add_argument("--tasks-dir", type=Path, default=VIDEO_OUT_DIR)
    ap.add_argument("--workers", type=int, default=None, help="Prozesse für die Auswertung")
    args = ap.parse_args()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = DATA_DIR / "experiments" / stamp
    t0 = time.time()
    print(f"PPO auf der Korrektur ({args.iters} Iterationen, {args.envs} Prozesse) ...")
    res_path = train_residual(args.policy, out, args.iters, args.envs, args.horizon, mode=args.mode, init=args.init)
    print("Vergleich Basis vs. Basis + Korrektur ...")
    agents = {"Basis": {"kind": "seq_bc", "path": str(args.policy)},
              "Basis + Korrektur": {"kind": "seq_bc_res", "path": str(args.policy), "residual": str(res_path)}}  # fmt: skip
    res = compare(agents, args.n, args.workers or args.envs, args.tasks_dir, args.yield_n)
    log = json.loads((out / "residual_log.json").read_text(encoding="utf-8"))
    lines = [f"# Residual-RL {stamp}", "",
             f"Basis {args.policy} · Szenen {args.mode} · PPO {args.iters} Iterationen × {args.envs} Prozesse × {args.horizon} Schritte "
             f"({log[-1]['steps']} Schritte, {log[-1]['episodes']} Episoden) · Laufzeit {(time.time() - t0) / 60:.0f} min", "",
             f"Training (letzte 200 Episoden): Erfolg {log[-1]['success'] or 0:.2f}, anderes Objekt verschoben "
             f"{log[-1]['disturbed'] or 0:.2f} (Start: {log[0]['success'] or 0:.2f} / {log[0]['disturbed'] or 0:.2f})", "",
             "| Aufgabe | Basis | Basis + Korrektur |", "|---|---|---|"]  # fmt: skip
    for name in STANDARD_TASKS:
        b, r = res[name]["Basis"], res[name]["Basis + Korrektur"]
        lines.append(f"| {name} | {b[0] * 100:.0f} % ({b[1]:.1f} Schr.) | {r[0] * 100:.0f} % ({r[1]:.1f} Schr.) |")
    if "Ausbeute" in res:
        y = {k: (np.mean(v), sum(x >= 0.5 for x in v), len(v)) for k, v in res["Ausbeute"].items()}
        lines.append(f"| Ausbeute (Video-Szenen) | {y['Basis'][0] * 100:.0f} % ({y['Basis'][1]} von {y['Basis'][2]}) | "
                     f"{y['Basis + Korrektur'][0] * 100:.0f} % ({y['Basis + Korrektur'][1]} von {y['Basis + Korrektur'][2]}) |")
    lines += ["", f"{args.n} Test-Szenen je Aufgabe, 1 Basis-Policy (Seed 0); Korrektur deterministisch (Mittelwert).", ""]
    (out / "residual.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Bericht: {out / 'residual.md'}")
    _ = describe
    return 0


if __name__ == "__main__":
    sys.exit(main())
