"""Selbstverbesserung der Fähigkeits-Policy (Roadmap B4: Lernen aus den Folgen statt fester Regeln).

Je Runde handelt die aktuelle Policy selbst in neuen Szenen der Fähigkeitsdaten-Verteilung (neben, dicht neben, Turm,
kurze Versätze, Zielscheibe). Behalten werden nur Episoden, die gelingen *und kein anderes Objekt verschieben*; sie
kommen zu den bisherigen Daten, die Policy wird neu trainiert. Je Runde: Standardaufgaben (1 Trainings-Seed), am Ende
3 Seeds + Ausbeute in den nachgestellten Video-Szenen – vergleichbar mit run_multistep.py.

    python scripts/self_improve.py                                  # 3 Runden à 2000 Episoden ab Policy v4
    python scripts/self_improve.py --rounds 1 --episodes 300 --n 20 --final-seeds 1 --yield-n 0   # Kurzprobe

Läuft rein auf der CPU (Simulation in Prozessen); neben einer Videoauswertung (die ebenfalls CPU braucht) besser nicht
starten oder mit --workers begrenzen. Ergebnis: data/experiments/<zeit>/self_improve.md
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

from vidlearn.learn.dataset import load_dataset  # noqa: E402
from vidlearn.learn.evaluate import TEST_SEED0  # noqa: E402
from vidlearn.learn.policy import PolicyConfig  # noqa: E402
from vidlearn.learn.sequencer import evaluate_spec, mean_steps_done, train_skill, video_scene_task  # noqa: E402
from vidlearn.learn.skills import SELF_SEED0, build_self_dataset  # noqa: E402
from vidlearn.paths import DATA_DIR, VIDEO_OUT_DIR  # noqa: E402
from vidlearn.sim.tasks import spec_task_desc  # noqa: E402
from vidlearn.sim.trajectory import Trajectory  # noqa: E402
from vidlearn.task.spec import TaskSpec  # noqa: E402

V4 = DATA_DIR / "experiments" / "20261127_185012"


def evaluate_standard(policies, n: int, workers) -> dict[str, float]:
    out = {}
    for name, steps in STANDARD_TASKS.items():
        desc = spec_task_desc(n_cubes(steps), steps)
        rs = [evaluate_spec(name, {"kind": "seq_bc", "path": str(p)}, desc, n, TEST_SEED0, workers) for p in policies]
        out[name] = float(np.mean([r.rate for r in rs]))
        print(f"    {name}: {out[name] * 100:.0f} %  (Schritte {np.mean([mean_steps_done(r) for r in rs]):.2f})", flush=True)
    return out


def video_yield(policies, tasks_dir: Path, n: int, workers) -> tuple[float, int, int]:
    """Mittlere Erfolgsquote der Policy in den nachgestellten Video-Szenen, Videos mit ≥ 50 %, Anzahl Videos."""
    rates = []
    for p in sorted(Path(tasks_dir).glob("*_task.json")):
        npz = p.with_name(p.stem.removesuffix("_task") + ".npz")
        if not npz.exists():
            continue
        vs = video_scene_task(Trajectory.load(npz))
        if vs is None:
            continue
        desc_v, scene_v = vs
        rs = [evaluate_spec(p.stem, {"kind": "seq_bc", "path": str(pp)}, desc_v, n, TEST_SEED0, workers, scene=scene_v)
              for pp in policies]  # fmt: skip
        rates.append(float(np.mean([r.rate for r in rs])))
        print(f"    {p.stem.removesuffix('_task')}: {describe(desc_v)} | {rates[-1] * 100:.0f} %", flush=True)
    return (float(np.mean(rates)) if rates else 0.0), sum(r >= 0.5 for r in rates), len(rates)


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=DATA_DIR / "datasets" / "phase3_skill4_2400",
                    help="Fähigkeitsdaten aus Videos, die erhalten bleiben (Standard: v4, 2400 Episoden)")
    ap.add_argument("--policy", type=Path, default=V4 / "policies" / "skill_flow_s0.pt", help="Start-Policy")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=2000, help="eigene Episoden je Runde")
    ap.add_argument("--steps", type=int, default=20000, help="Gradientenschritte je Training")
    ap.add_argument("--n", type=int, default=100, help="Test-Szenen je Standardaufgabe")
    ap.add_argument("--final-seeds", type=int, default=3, help="Trainings-Seeds für die Schlussauswertung")
    ap.add_argument("--yield-n", type=int, default=20, help="Episoden je Video-Szene für die Ausbeute (0 = aus)")
    ap.add_argument("--tasks-dir", type=Path, default=VIDEO_OUT_DIR, help="TaskSpecs für die Ausbeute")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = DATA_DIR / "experiments" / stamp
    (out_dir / "policies").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows: list[dict] = []

    def report():
        names = list(STANDARD_TASKS)
        lines = [f"# Selbstverbesserung {stamp}", "",
                 f"Start-Policy {args.policy} · Grunddaten {args.base.name} · {args.episodes} eigene Episoden je Runde · "
                 f"Behalten: gelingt und verschiebt kein anderes Objekt · {args.n} Test-Szenen je Aufgabe · "
                 f"Laufzeit {(time.time() - t0) / 60:.0f} min", "",
                 "| Stand | Episoden | behalten (verschoben) | " + " | ".join(names) + " | Ausbeute |",
                 "|---|---|---|" + "---|" * len(names) + "---|"]  # fmt: skip
        for r in rows:
            cells = " | ".join(f"{r['tasks'][k] * 100:.0f} %" for k in names)
            y = f"{r['yield'][0] * 100:.0f} % ({r['yield'][1]} von {r['yield'][2]})" if r.get("yield") else "–"
            lines.append(f"| {r['label']} | {r['episodes']} | {r.get('kept', '–')} | {cells} | {y} |")
        lines += ["", "Je Runde 1 Trainings-Seed; „Schluss“ = Mittel über die Schluss-Seeds (wie run_multistep.py).", ""]
        (out_dir / "self_improve.md").write_text("\n".join(lines), encoding="utf-8")
        (out_dir / "self_improve.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")

    base = load_dataset(args.base)
    datasets = [base]
    print(f"Runde 0: Start-Policy {args.policy.name} ({len(base.episodes)} Episoden aus Videos)")
    rows.append({"label": "Runde 0 (Start)", "episodes": len(base.episodes),
                 "tasks": evaluate_standard([args.policy], args.n, args.workers)})  # fmt: skip
    report()
    current = args.policy
    for r in range(1, args.rounds + 1):
        print(f"Runde {r}: eigene Episoden mit {Path(current).name} ...", flush=True)
        ds = build_self_dataset(out_dir / f"self_r{r}", current, args.episodes, SELF_SEED0 + 100000 * r, args.workers)
        d = load_dataset(ds)
        datasets.append(d)
        st = d.meta["stats"]
        kept = sum(v["ok"] for v in st.values())
        dist = sum(v["disturbed"] for v in st.values())
        print(f"  behalten {kept} von {sum(v['tries'] for v in st.values())} (verschoben: {dist}) – {st}", flush=True)
        pol, _ = train_skill(datasets, PolicyConfig(steps=args.steps, seed=0), progress=False)
        current = pol.save(out_dir / "policies" / f"round{r}_s0.pt")
        n_eps = sum(len(x.episodes) for x in datasets)
        rows.append({"label": f"Runde {r}", "episodes": n_eps, "kept": f"{kept} ({dist})", "stats": st,
                     "tasks": evaluate_standard([current], args.n, args.workers)})  # fmt: skip
        report()
    print("Schluss: alle Daten, mehrere Seeds ...", flush=True)
    final = [current]
    for s in range(1, args.final_seeds):
        pol, _ = train_skill(datasets, PolicyConfig(steps=args.steps, seed=s), progress=False)
        final.append(pol.save(out_dir / "policies" / f"final_s{s}.pt"))
    row = {"label": f"Schluss ({len(final)} Seeds)", "episodes": sum(len(x.episodes) for x in datasets),
           "tasks": evaluate_standard(final, args.n, args.workers)}  # fmt: skip
    if args.yield_n > 0:
        row["yield"] = video_yield(final, args.tasks_dir, args.yield_n, args.workers)
    rows.append(row)
    report()
    print(f"Bericht: {out_dir / 'self_improve.md'}  ({(time.time() - t0) / 60:.0f} min)")
    _ = TaskSpec  # (Import für Typprüfung der TaskSpecs in video_yield nicht nötig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
