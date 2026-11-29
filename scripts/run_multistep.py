"""Meilenstein 3.2: Mehrschritt-Aufgaben aus Videos – ohne Aufgabencode und ohne Mehrschritt-Demos (Hypothese H4).

Ablauf (Bericht in data/experiments/<zeitstempel>/multistep.md):
  1. Aufgaben: aus den TaskSpecs der Videos mit mehreren Schritten (data/from_video/*_task.json, z. B. Stapeln,
     Turm) über task.grounding → Mehrschritt-Aufgabe (tasks.SpecTask); dazu Standardaufgaben (2er-Stapel, 3er-Turm,
     zwei Objekte ablegen)
  2. Fähigkeit "bringe Objekt X zu Ziel G": Datensatz nur aus *Einzelschritt*-Episoden in vielfältigen Szenen
     (learn/skills.py, Bewegung aus den Einzelschritt-Videos objektbezogen umgerechnet), Policy (Flow Matching) mit
     mehreren Trainings-Seeds
  3. Auswertung auf ungesehenen, zufälligen Szenen je Aufgabe:
       Sequenzer + Fähigkeits-Policy (aus Videos)   Sequenzer + programmierter Experte (Obergrenze)
       Videobahn unverändert abgespielt (Gegenprobe, nur Aufgaben aus Videos)

Beispiele:
  python scripts/run_multistep.py                 # vollständig (≈ 30 min)
  python scripts/run_multistep.py --quick         # Funktionsprüfung (≈ 5 min, Zahlen nicht aussagekräftig)
  python scripts/run_multistep.py --tasks-dir data/from_video_test --policies data/experiments/<zeit>/policies --no-standard
                                                  # ungesehene Testclips mit schon trainierten Fähigkeits-Policies
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from vidlearn.learn.datagen import find_video_sources, ground_sources
from vidlearn.learn.dataset import load_dataset
from vidlearn.learn.evaluate import TEST_SEED0, save_results
from vidlearn.learn.policy import PolicyConfig, train_policy
from vidlearn.learn.sequencer import evaluate_spec, ground_steps, mean_steps_done, video_scene_task
from vidlearn.learn.skills import SKILL_DATA_VERSION, VARIANTS, build_skill_dataset
from vidlearn.paths import DATA_DIR, VIDEO_OUT_DIR
from vidlearn.sim.tasks import spec_task_desc
from vidlearn.sim.trajectory import Trajectory
from vidlearn.task.spec import TaskSpec

STANDARD_TASKS = {
    "2er-Stapel": [{"obj": 0, "goal": "zone"}, {"obj": 1, "goal": "on", "ref": 0}],
    "3er-Turm": [{"obj": 0, "goal": "zone"}, {"obj": 1, "goal": "on", "ref": 0}, {"obj": 2, "goal": "on", "ref": 1}],
    "zwei ablegen": [{"obj": 0, "goal": "zone"}, {"obj": 1, "goal": "zone"}],
    "neben X ablegen": [{"obj": 0, "goal": "near", "ref": 1, "offset": [0.0, 0.08]}],
    "stapeln, dann daneben": [{"obj": 0, "goal": "zone"}, {"obj": 1, "goal": "on", "ref": 0},
                              {"obj": 2, "goal": "near", "ref": 0, "offset": [0.0, 0.09]}],
    # Prüfszenario wie T1: dicht neben einem ruhenden Objekt (kleinster Abstand) – ein flacher, seitlicher Rückzug wie
    # beim Menschen schiebt es weg; ob die Policy das vermeidet, kommt aus den Daten, nicht aus einer Regel
    "dicht neben X": [{"obj": 0, "goal": "near", "ref": 1, "offset": [0.0, 0.065]}],
}


def n_cubes(steps: list) -> int:
    return 1 + max(max(s["obj"], s["ref"] if s["goal"] in ("on", "near") else 0) for s in steps)


def video_tasks(folder: Path = VIDEO_OUT_DIR) -> list[tuple[str, dict, list, Path]]:
    """(Name, Aufgabenbeschreibung, Hinweise, Videobahn) für alle Videos mit mehreren Schritten in `folder`."""
    out = []
    for p in sorted(Path(folder).glob("*_task.json")):
        spec = TaskSpec.load(p)
        if len([s for s in spec.steps if s.t_release is not None]) < 2:
            continue
        try:
            desc, notes = ground_steps(spec)
        except ValueError as e:
            print(f"  {p.stem}: übersprungen – {e}")
            continue
        out.append((p.stem.removesuffix("_task"), desc, notes, p.with_name(p.stem.removesuffix("_task") + ".npz")))
    return out


def describe(desc: dict) -> str:
    parts = []
    for s in desc["steps"]:
        o = f"Würfel {s['obj'] + 1}"
        parts.append({"zone": f"{o} -> Zielscheibe", "on": f"{o} -> auf Würfel {s['ref'] + 1}",
                      "near": f"{o} -> neben Würfel {s['ref'] + 1}"}[s["goal"]])  # fmt: skip
    return ", ".join(parts)


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=2400, help="Einzelschritt-Episoden für die Fähigkeit")
    ap.add_argument("--steps", type=int, default=20000, help="Gradientenschritte je Policy")
    ap.add_argument("--seeds", type=int, default=3, help="Trainings-Seeds")
    ap.add_argument("--n", type=int, default=100, help="Test-Szenen je Aufgabe und Agent")
    ap.add_argument("--quick", action="store_true", help="Kurzlauf: 600 Episoden, 4000 Schritte, 20 Szenen, 1 Seed")
    ap.add_argument("--fresh", action="store_true", help="Fähigkeitsdatensatz neu erzeugen")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--tasks-dir", type=Path, default=VIDEO_OUT_DIR,
                    help="Ordner mit den TaskSpecs (<name>_task.json) der Videos (Standard: data/from_video)")
    ap.add_argument("--policies", type=Path,
                    help="vorhandene Fähigkeits-Policies (*.pt) aus diesem Ordner laden statt neu zu trainieren")
    ap.add_argument("--no-standard", action="store_true", help="nur Aufgaben aus Videos, keine Standardaufgaben")
    ap.add_argument("--variants", type=int, default=VARIANTS,
                    help="Versuche je Fähigkeits-Szene (1 = nur die Videobewegung, ohne Rückzug-Varianten)")
    ap.add_argument("--yield-n", type=int, default=20,
                    help="Ausbeute: Episoden je Video in seiner nachgestellten Szene (leicht verrauscht); 0 = aus")
    args = ap.parse_args()
    if args.quick:
        args.episodes, args.steps, args.n, args.seeds = 600, 4000, 20, 1
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = DATA_DIR / "experiments" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("1) Aufgaben aus Videos")
    vt = video_tasks(args.tasks_dir)
    for name, desc, notes, _ in vt:
        print(f"  {name}: {describe(desc)}" + (f" ({'; '.join(notes)})" if notes else ""))
    # gleiche Struktur = gleiche Sim-Aufgabe (Szenen sind zufällig): einmal auswerten, Videos dazu nennen
    tasks: dict[str, dict] = {}
    for name, steps in ({} if args.no_standard else STANDARD_TASKS).items():
        desc = spec_task_desc(n_cubes(steps), steps)
        tasks[json.dumps(desc, sort_keys=True)] = {"name": name, "desc": desc, "videos": []}
    for name, desc, _, traj in vt:
        key = json.dumps(desc, sort_keys=True)
        tasks.setdefault(key, {"name": f"aus {name}", "desc": desc, "videos": []})["videos"].append((name, traj))

    print("\n2) Fähigkeit aus Einzelschritt-Videos")
    ds = DATA_DIR / "datasets" / (f"phase3_skill{SKILL_DATA_VERSION}_{args.episodes}"
                                  + (f"_v{args.variants}" if args.variants != VARIANTS else ""))
    if args.policies:  # schon trainiert (z. B. für ungesehene Testclips): nichts neu erzeugen
        policies = sorted(Path(args.policies).glob("*.pt"))
        if not policies:
            ap.error(f"keine Policies (*.pt) in {args.policies}")
        print(f"  {len(policies)} vorhandene Policies aus {args.policies}")
        args.seeds = len(policies)
        data = load_dataset(ds) if (ds / "meta.json").exists() else None
        paths = [(n, None) for n in (data.meta.get("videos", []) if data else [])]
    else:
        paths = ground_sources(find_video_sources(VIDEO_OUT_DIR), "pick_place")[2]
        if not (ds / "meta.json").exists() or args.fresh or \
                sorted(json.loads((ds / "meta.json").read_text(encoding="utf-8")).get("videos", [])) != sorted(n for n, _ in paths):  # fmt: skip
            print(f"  Erzeuge {ds.name} aus {len(paths)} Videos ...")
            build_skill_dataset(ds, paths, args.episodes, workers=args.workers, progress=False, variants=args.variants)
        data = load_dataset(ds)
        print(f"  {ds.name}: {len(data.episodes)} Episoden – {data.meta['stats']}")
        policies = []
        for s in range(args.seeds):
            print(f"  Trainiere Fähigkeit (Seed {s}) ...", flush=True)
            pol, _ = train_policy(data, PolicyConfig(steps=args.steps, seed=s), progress=False)
            policies.append(pol.save(out_dir / "policies" / f"skill_flow_s{s}.pt"))

    print("\n3) Auswertung")
    rows, results = [], []
    for t in tasks.values():
        name, desc = t["name"], t["desc"]
        row = {"task": name, "desc": describe(desc), "steps": len(desc["steps"]), "videos": [v for v, _ in t["videos"]]}
        agents = [("Fähigkeit (Videos)", [{"kind": "seq_bc", "path": str(p)} for p in policies]),
                  ("Experte je Schritt", [{"kind": "seq_scripted"}])]  # fmt: skip
        trajs = [{"kind": "replay", "path": str(tr)} for _, tr in t["videos"] if tr.exists()]
        if trajs:
            agents.append(("Videobahn abspielen", trajs))
        for label, specs in agents:
            rs = [evaluate_spec(f"{name}: {label}", sp, desc, args.n, TEST_SEED0, args.workers) for sp in specs]
            for r in rs:
                print(f"  {r.line()} | Schritte im Mittel {mean_steps_done(r):.2f}", flush=True)
            results += rs
            row[label] = {"rates": [r.rate for r in rs], "ci": [list(r.ci) for r in rs],
                          "steps_done": [mean_steps_done(r) for r in rs]}  # fmt: skip
        rows.append(row)

    # Ausbeute: kann die Policy, was das jeweilige Video zeigt – in dessen nachgestellter Szene?
    yield_rows = []
    if args.yield_n > 0:
        print()
        print("4) Ausbeute je Video (Policy in der nachgestellten Szene)")
        for p in sorted(Path(args.tasks_dir).glob("*_task.json")):
            name = p.stem.removesuffix("_task")
            npz = p.with_name(name + ".npz")
            if not npz.exists():
                continue
            spec = TaskSpec.load(p)
            vs = video_scene_task(Trajectory.load(npz))
            if vs is None:
                continue
            desc_v, scene_v = vs
            rs = [evaluate_spec(f"{name}: Video-Szenario", {"kind": "seq_bc", "path": str(pp)}, desc_v, args.yield_n,
                                TEST_SEED0, args.workers, scene=scene_v) for pp in policies]  # fmt: skip
            rates = [r.rate for r in rs]
            yield_rows.append({"video": name, "task": describe(desc_v), "steps": len(desc_v["steps"]),
                               "replay": spec.meta.get("sim_success"), "policy": rates,
                               "steps_done": [mean_steps_done(r) for r in rs]})  # fmt: skip
            print(f"  {name}: {describe(desc_v)} | Videobahn {'ja' if spec.meta.get('sim_success') else 'nein'} | "
                  f"Policy {np.mean(rates) * 100:.0f} %", flush=True)

    def cell(v):
        if v is None:
            return "–"
        rates = [x * 100 for x in v["rates"]]
        st = np.mean(v["steps_done"])
        if len(rates) > 1:
            return f"{np.mean(rates):.0f} % ({min(rates):.0f}–{max(rates):.0f}) · {st:.1f} Schr."
        lo, hi = v["ci"][0]
        return f"{rates[0]:.0f} % [{lo * 100:.0f}–{hi * 100:.0f}] · {st:.1f} Schr."

    labels = ["Fähigkeit (Videos)", "Experte je Schritt", "Videobahn abspielen"]
    n_eps = len(data.episodes) if data is not None else "?"
    stats = json.dumps(data.meta["stats"], ensure_ascii=False) if data is not None else "–"
    origin = f"vorhandene Policies aus {args.policies}" if args.policies else f"{args.steps} Trainingsschritte"
    lines = [f"# Meilenstein 3.2 – Mehrschritt-Aufgaben {stamp}", "",
             f"Aufgaben aus {args.tasks_dir}" + (" (nur Videos)" if args.no_standard else " + Standardaufgaben"), "",
             f"Fähigkeit aus {n_eps} Einzelschritt-Episoden ({len(paths)} Einzelschritt-Videos: "
             f"{', '.join(n for n, _ in paths)}) · {origin} · {args.seeds} Trainings-Seeds · "
             f"{args.n} ungesehene Szenen je Aufgabe (Seeds ab {TEST_SEED0}) · Laufzeit {(time.time() - t0) / 60:.0f} min", "",
             f"Datensatz (Erfolg / Versuche je Art; verworfen auch, wenn ein anderer Würfel verschoben wurde): {stats}", "",
             "| Aufgabe | Schritte | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]  # fmt: skip
    for r in rows:
        src = f" – aus {', '.join(r['videos'])}" if r["videos"] else ""
        lines.append(f"| {r['task']} ({r['desc']}){src} | {r['steps']} | " + " | ".join(cell(r.get(lab)) for lab in labels) + " |")
    lines += ["", "Erfolg = alle Schritte der Reihe nach erreicht und am Ende gleichzeitig erfüllt (20 Schritte lang), "
              "Greifer offen. Runde Klammern: Spanne über die Trainings-Seeds; eckige: 95-%-Konfidenzintervall. "
              "„Schr.“ = im Mittel der Reihe nach erreichte Schritte. Die Fähigkeit sah nur Einzelschritt-Episoden; die "
              "Schrittfolge kommt aus der TaskSpec des Videos (Sequenzer, learn/sequencer.py). Videos mit gleicher "
              "Schrittstruktur ergeben dieselbe Sim-Aufgabe (ein Würfel je Objekt, zufällige Szenen); die Videobahn wird "
              "je Video abgespielt (Spanne über die Videos).", ""]  # fmt: skip
    if yield_rows:
        ok = [np.mean(r["policy"]) for r in yield_rows]
        lines += ["## Ausbeute je Video", "",
                  f"Policy (Fähigkeit + Sequenzer, dieselben Policies) in der *nachgestellten* Szene jedes Videos, je "
                  f"{args.yield_n} leicht verrauschte Fassungen (±1 cm, ±6°). Die Videobahn ist nur die 1:1 übertragene "
                  "menschliche Bewegung; was am Ende handelt, ist die Policy. Mittel über alle Videos: "
                  f"**{np.mean(ok) * 100:.0f} %**, Videos mit ≥ 50 %: {sum(x >= 0.5 for x in ok)} von {len(ok)}.", "",
                  "| Video | erkannte Aufgabe | Videobahn in eigener Szene | Policy im Video-Szenario |", "|---|---|---|---|"]  # fmt: skip
        for r in yield_rows:
            rates = [x * 100 for x in r["policy"]]
            pol = f"{np.mean(rates):.0f} %" + (f" ({min(rates):.0f}–{max(rates):.0f})" if len(rates) > 1 else "")
            lines.append(f"| {r['video']} | {r['task']} | {'gelingt' if r['replay'] else 'scheitert'} | {pol} |")
        lines.append("")
    (out_dir / "multistep.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "yield.json").write_text(json.dumps(yield_rows, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "multistep.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    save_results(results, out_dir / "results.json")
    print(f"\nBericht: {out_dir / 'multistep.md'}  ({(time.time() - t0) / 60:.0f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
