"""Meilenstein 3.2: Mehrschritt-Aufgaben aus Videos – ohne Aufgabencode und ohne Mehrschritt-Demos (Hypothese H4).

Ablauf (Bericht in data/experiments/<zeitstempel>/multistep.md):
  1. Aufgaben: aus den TaskSpecs der Videos mit mehreren Schritten (data/from_video/*_task.json, z. B. Stapeln,
     Turm) über task.grounding → Mehrschritt-Aufgabe (tasks.SpecTask); dazu Standardaufgaben (2er-Stapel, 3er-Turm,
     zwei Objekte ablegen)
  2. Fähigkeit "bringe Objekt X zu Ziel G": Datensatz nur aus *Einzelschritt*-Episoden in vielfältigen Szenen
     (learn/skills.py, Bewegung aus den Einzelschritt-Videos objektbezogen umgerechnet), Policy (Flow Matching) mit
     mehreren Trainings-Seeds. Dazu Ausweich-Übungen (skills.make_avoid_jobs): Wege vorbei an anderen Gegenständen, die die
     Simulation gefunden hat; Augenblicke dicht an einem anderen Gegenstand zählen beim Lernen mehr (--heikel)
  3. Auswertung auf ungesehenen, zufälligen Szenen je Aufgabe:
       Sequenzer + Fähigkeits-Policy (aus Videos)   Sequenzer + programmierter Experte (Obergrenze)
       Videobahn unverändert abgespielt (Gegenprobe, nur Aufgaben aus Videos)

Beispiele:
  python scripts/run_multistep.py                 # vollständig (≈ 30 min)
  python scripts/run_multistep.py --quick         # Funktionsprüfung (≈ 5 min, Zahlen nicht aussagekräftig)
  python scripts/run_multistep.py --tasks-dir data/from_video_test --policies data/experiments/<zeit>/policies --no-standard
                                                  # ungesehene Testclips mit schon trainierten Fähigkeits-Policies
  python scripts/run_multistep.py --tasks-dir data/from_video_test --policies <…> --no-standard --nur-ausbeute
                                                  # Vorprüfung: nur die Ausbeute je Video (kein Gate)
  python scripts/run_multistep.py --zusatzdaten data/datasets/phase3_skill7_steuer_uneinig_800 --yield-n 20
                                                  # Fähigkeitsdaten + Zusatzdaten (z. B. aus steer_skill_data.py)

Schneller messen, ohne andere Zahlen: Ergebnisse von Experte und Videobahn hängen nicht von der Policy ab und werden in
data/eval_cache/ wiederverwendet (der Schlüssel enthält den Sim-Code; --kein-cache rechnet neu). Episoden, in denen ein
nötiges Objekt vom Tisch gefallen ist, enden früher (sequencer._hopeless – das Ergebnis steht dann fest). Die
Arbeitsprozesse bleiben über alle Auswertungen bestehen.

Warnsignal (learn/ensemble.py, nur Messung): Bei mehreren Policies plant jede Episode wie bisher, die übrigen Policies
werden nebenbei mit denselben Merkmalen und demselben Startrauschen befragt; ihre Uneinigkeit und die Eingangsprüfung
(Merkmale in Standardabweichungen der Trainingsverteilung) landen je Episode in results.json / yield.json und im
Bericht (Abschnitt „Warnsignal“). Schwellen aus den gelungenen Episoden auf Zufallsszenen dieses Laufs, sonst aus
--warn-kalibrierung (warnsignal.json eines früheren Laufs); --kein-warnsignal schaltet die Messung ab.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from vidlearn.learn.datagen import find_video_sources, ground_sources, load_certainty, multistep_sources, understood_only
from vidlearn.learn.dataset import concat_datasets, load_dataset
from vidlearn.learn.ensemble import feature_range, signal_report
from vidlearn.learn.evaluate import TEST_SEED0, save_results
from vidlearn.learn.policy import Policy, PolicyConfig, train_policy
from vidlearn.learn.sequencer import default_workers, evaluate_spec, ground_steps, mean_steps_done, video_scene_task
from vidlearn.learn.skills import (AVOID_DATA_VERSION, SKILL_DATA_VERSION, STEP_SOURCES, VARIANTS, build_avoid_dataset,
                                   build_skill_dataset)  # fmt: skip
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
    # flache Unterlagen (Buch, Brett, Schwamm – seit Teil G in den Video-Szenen; Fähigkeitsdaten ab v5), wie TT9,
    # TT15 und T21
    "auf Unterlage": [{"obj": 0, "goal": "on", "ref": 1}],
    "auf Unterlage, dann frei": [{"obj": 0, "goal": "on", "ref": 2}, {"obj": 1, "goal": "zone"}],
    "Turm auf Unterlage": [{"obj": 0, "goal": "on", "ref": 2}, {"obj": 1, "goal": "on", "ref": 0}],
}
STANDARD_SIZES = {  # halbe Kantenlängen der Unterlagen (übrige Objekte: 5-cm-Würfel)
    "auf Unterlage": [None, [0.06, 0.045, 0.015]],
    "auf Unterlage, dann frei": [None, None, [0.05, 0.05, 0.015]],
    "Turm auf Unterlage": [None, None, [0.05, 0.05, 0.015]],
}


def n_cubes(steps: list) -> int:
    return 1 + max(max(s["obj"], s["ref"] if s["goal"] in ("on", "near") else 0) for s in steps)


def standard_desc(name: str) -> dict:
    """Aufgabenbeschreibung einer Standardaufgabe (mit Unterlagen-Maßen, falls vorhanden)."""
    steps = STANDARD_TASKS[name]
    return spec_task_desc(n_cubes(steps), steps, STANDARD_SIZES.get(name))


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
    sizes = desc.get("sizes") or []
    kind = lambda i: "Quader" if i < len(sizes) and sizes[i] else "Würfel"  # noqa: E731
    parts = []
    for s in desc["steps"]:
        o = f"Würfel {s['obj'] + 1}"
        parts.append({"zone": f"{o} -> Zielscheibe", "on": f"{o} -> auf {kind(s.get('ref', 0))} {s.get('ref', 0) + 1}",
                      "near": f"{o} -> neben {kind(s.get('ref', 0))} {s.get('ref', 0) + 1}"}[s["goal"]])  # fmt: skip
    return ", ".join(parts)


def dataset_dir(ds: Path, videos: list[str], steps: bool, skip) -> Path:
    """Ordner der Fähigkeitsdaten aus genau diesen Videos. Entstand der vorhandene aus anderen, bekommen die neuen einen eigenen: Mit dem alten
    Datensatz sind frühere Policies gelernt, er bleibt."""
    if not (ds / "meta.json").exists():
        return ds
    old = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    if (sorted(old.get("videos", [])), bool(old.get("step_sources")), sorted(old.get("skip_steps", []))) == (sorted(videos), steps, sorted(skip)):
        return ds
    return ds.with_name(f"{ds.name}_{zlib.crc32(repr(sorted(videos)).encode()):08x}")


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=2400,
                    help="Einzelschritt-Aufträge (Würfel) für die Fähigkeit; dazu skills.P_PLATFORM × so viele mit Unterlage")
    ap.add_argument("--steps", type=int, default=60000, help="Gradientenschritte je Policy")
    ap.add_argument("--breite", type=int, default=1024, help="Neuronen je Schicht des Netzes")
    ap.add_argument("--heikel", type=int, default=8, metavar="N",
                    help="so oft zählen Augenblicke mit offenem Greifer dicht an einem anderen Gegenstand beim Lernen (1 = wie alle)")
    ap.add_argument("--uebungen", type=int, default=3600,
                    help="Ausweich-Übungen: Szenen, für die die Simulation einen sauberen Weg sucht; 0 = ohne")
    ap.add_argument("--seeds", type=int, default=3, help="Trainings-Seeds")
    ap.add_argument("--n", type=int, default=100, help="Test-Szenen je Aufgabe und Agent")
    ap.add_argument("--quick", action="store_true", help="Kurzlauf: 600 Episoden, 4000 Schritte, 20 Szenen, 1 Seed")
    ap.add_argument("--fresh", action="store_true", help="Fähigkeitsdatensatz neu erzeugen")
    ap.add_argument("--skilldaten", type=Path, metavar="ORDNER",
                    help="diesen vorhandenen Fähigkeitsdatensatz nehmen, statt ihn aus den heutigen Videobahnen zu erzeugen")
    ap.add_argument("--zusatzdaten", type=Path, nargs="+",
                    help="weitere Fähigkeitsdatensätze, die beim Training dazukommen (z. B. aus steer_skill_data.py)")
    ap.add_argument("--no-step-sources", action="store_true",
                    help="Schritte der Mehrschritt-Videos nicht als Bewegungsquellen nutzen (Datensatz-Endung _ohne_schritte)")
    ap.add_argument("--nur-verstanden", nargs="?", const="data/understand/sicherheit.json", default=None, metavar="JSON",
                    help="nur aus Schritten lernen, die ein unabhängiger Beobachter bestätigt (train_understanding.py sicherheit); "
                    "Datensatz-Endung _verstanden")
    ap.add_argument("--workers", type=int, default=None,
                    help=f"Arbeitsprozesse für Datenerzeugung und Auswertung (Standard Auswertung: {default_workers()})")
    ap.add_argument("--kein-cache", action="store_true",
                    help="Experte und Videobahn neu rechnen statt aus data/eval_cache/ (das Ergebnis ist dasselbe)")
    ap.add_argument("--nur-ausbeute", action="store_true",
                    help="nur die Ausbeute je Video, keine Auswertung auf Zufallsszenen (Vorprüfung, nicht fürs Gate)")
    ap.add_argument("--tasks-dir", type=Path, default=VIDEO_OUT_DIR,
                    help="Ordner mit den TaskSpecs (<name>_task.json) der Videos (Standard: data/from_video)")
    ap.add_argument("--policies", type=Path,
                    help="vorhandene Fähigkeits-Policies (*.pt) aus diesem Ordner laden statt neu zu trainieren")
    ap.add_argument("--no-standard", action="store_true", help="nur Aufgaben aus Videos, keine Standardaufgaben")
    ap.add_argument("--variants", type=int, default=VARIANTS,
                    help="Versuche je Fähigkeits-Szene (1 = nur die Videobewegung, ohne Rückzug-Varianten)")
    ap.add_argument("--features", type=int, choices=(1, 2, 3), default=3,
                    help="Merkmalsversion neuer Policies (1 = Objekte als Mittelpunkte, 2 = nächste Oberfläche + Ausdehnung, "
                    "3 = wie 1, aber 'kein anderer Gegenstand' heißt 'weit weg' statt 'am Greifer')")
    ap.add_argument("--abheben", type=float, default=None, metavar="M",
                    help="fest vorgegebenes Abheben beim Schrittwechsel [m]; ohne Angabe so, wie die Policy gelernt hat: mit Übungen keins "
                    "(sie fährt selbst vom abgelegten Gegenstand weg), sonst 8 cm")
    ap.add_argument("--yield-n", type=int, default=20,
                    help="Ausbeute: Episoden je Video in seiner nachgestellten Szene (leicht verrauscht); 0 = aus")
    ap.add_argument("--kein-warnsignal", action="store_true",
                    help="Uneinigkeit der Policies nicht messen (sonst nebenbei, Verhalten unverändert)")
    ap.add_argument("--warn-kalibrierung", type=Path,
                    help="warnsignal.json eines früheren Laufs (Schwellen, hat Vorrang); Standard: aus den Zufallsszenen "
                         "dieses Laufs, sonst <--policies>/../warnsignal.json")
    args = ap.parse_args()
    if args.quick:
        args.episodes, args.steps, args.n, args.seeds, args.uebungen = 600, 4000, 20, 1, min(args.uebungen, 240)
    if args.zusatzdaten and args.policies:
        ap.error("--zusatzdaten gilt nur beim Training (nicht mit --policies)")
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
    for name in [] if args.no_standard else STANDARD_TASKS:
        desc = standard_desc(name)
        tasks[json.dumps(desc, sort_keys=True)] = {"name": name, "desc": desc, "videos": []}
    for name, desc, _, traj in vt:
        key = json.dumps(desc, sort_keys=True)
        tasks.setdefault(key, {"name": f"aus {name}", "desc": desc, "videos": []})["videos"].append((name, traj))

    print("\n2) Fähigkeit aus Einzelschritt-Videos")
    part = ("_ohne_schritte" if args.no_step_sources else "") + ("_verstanden" if args.nur_verstanden else "")
    ds = DATA_DIR / "datasets" / (f"phase3_skill{SKILL_DATA_VERSION}_{args.episodes}"
                                  + (f"_v{args.variants}" if args.variants != VARIANTS else "") + part)
    if args.policies:  # schon trainiert (z. B. für ungesehene Testclips): nichts neu erzeugen
        policies = sorted(Path(args.policies).glob("*.pt"))
        if not policies:
            ap.error(f"keine Policies (*.pt) in {args.policies}")
        print(f"  {len(policies)} vorhandene Policies aus {args.policies}")
        args.seeds = len(policies)
        first = Policy.load(policies[0])
        args.features = first.cfg.features
        parts = [DATA_DIR / "datasets" / n for n in first.meta.get("datasets") or []]  # zusammengesetzt
        own = DATA_DIR / "datasets" / str(first.meta.get("dataset") or ds.name)  # Datensatz, mit dem sie trainiert wurden
        ds = own if (own / "meta.json").exists() else ds
        if parts and all((q / "meta.json").exists() for q in parts):
            data = concat_datasets([load_dataset(q) for q in parts])
        else:
            data = load_dataset(ds) if (ds / "meta.json").exists() else None
        paths = [(n, None) for n in (data.meta.get("videos", []) if data else [])]
    else:
        found, unsure = find_video_sources(VIDEO_OUT_DIR), set()
        if args.nur_verstanden:
            found, unsure, notes = understood_only(found, load_certainty(args.nur_verstanden))
            print("  Nur verstandene Schritte als Quellen" + "".join(f"\n    ausgelassen – {n}" for n in notes))
        paths = ground_sources(found, "pick_place")[2]
        step_paths = multistep_sources(found) if STEP_SOURCES and not args.no_step_sources else []
        ds = args.skilldaten or (ds if args.fresh else dataset_dir(ds, [n for n, _ in paths], bool(step_paths), unsure))
        if not args.skilldaten and (args.fresh or not (ds / "meta.json").exists()):
            print(f"  Erzeuge {ds.name} aus {len(paths)} Videos"
                  + (f" + Schritten aus {len(step_paths)} Mehrschritt-Videos" if step_paths else "") + " ...")
            build_skill_dataset(ds, paths, args.episodes, workers=args.workers, progress=False, variants=args.variants,
                                step_paths=step_paths, skip_steps=unsure)  # fmt: skip
        data = load_dataset(ds)
        print(f"  {ds.name}: {len(data.episodes)} Episoden – {data.meta['stats']}")
        more = list(args.zusatzdaten or [])
        if args.uebungen:
            av = DATA_DIR / "datasets" / f"phase3_skill{SKILL_DATA_VERSION}_ausweichen{AVOID_DATA_VERSION}_{args.uebungen}{part}"
            av = av if args.fresh else dataset_dir(av, [n for n, _ in paths], bool(step_paths), unsure)
            if args.fresh or not (av / "meta.json").exists():
                print(f"  Erzeuge {av.name}: {args.uebungen} Ausweich-Übungen ...", flush=True)
                build_avoid_dataset(av, paths, step_paths, args.uebungen, args.workers, progress=False, skip_steps=unsure)
            more.insert(0, av)
        if more:
            extra = [load_dataset(q) for q in more]
            for q, d in zip(more, extra):
                print(f"  + {q.name}: {len(d.episodes)} Episoden – {d.meta['stats']}")
            data = concat_datasets([data] + extra)
        policies = []
        for s in range(args.seeds):
            print(f"  Trainiere Fähigkeit (Seed {s}) ...", flush=True)
            cfg = PolicyConfig(steps=args.steps, seed=s, features=args.features, hidden=args.breite, critical=args.heikel,
                               lift=0.0 if args.uebungen else None)
            pol, _ = train_policy(data, cfg, progress=False)
            policies.append(pol.save(out_dir / "policies" / f"skill_flow_s{s}.pt"))

    print("\n3) Auswertung" + (" – übersprungen (--nur-ausbeute)" if args.nur_ausbeute else ""))
    rows, results = [], []
    cache_dir = None if args.kein_cache else DATA_DIR / "eval_cache"
    ens = [str(p) for p in policies] if len(policies) > 1 and not args.kein_warnsignal else None
    ood_range = None  # gesehener Merkmalsbereich für ältere Policies, die ihn noch nicht mitbringen
    if ens:
        p0 = Policy.load(policies[0])
        if not (p0.meta or {}).get("x_range") and data is not None:
            lo, hi = feature_range(data.training_arrays(p0.cfg.horizon, p0.cfg.features)[0])
            ood_range = out_dir / "merkmalsbereich.json"
            ood_range.write_text(json.dumps({"lo": lo, "hi": hi, "features": p0.cfg.features,
                                             "datensatz": data.meta.get("name")}), encoding="utf-8")  # fmt: skip

    def skill_spec(p) -> dict:
        extra = {"ensemble": ens, **({"ood_range": str(ood_range)} if ood_range else {})} if ens else {}
        if args.abheben is not None:
            extra["lift"] = args.abheben
        return {"kind": "seq_bc", "path": str(p), **extra}

    calib_eps = []  # Episoden der Fähigkeit auf Zufallsszenen (Trainingsverteilung) für die Warnschwellen
    for t in [] if args.nur_ausbeute else tasks.values():
        name, desc = t["name"], t["desc"]
        row = {"task": name, "desc": describe(desc), "steps": len(desc["steps"]), "videos": [v for v, _ in t["videos"]]}
        agents = [("Fähigkeit (Videos)", [skill_spec(p) for p in policies]),
                  ("Experte je Schritt", [{"kind": "seq_scripted"}])]  # fmt: skip
        trajs = [{"kind": "replay", "path": str(tr)} for _, tr in t["videos"] if tr.exists()]
        if trajs:
            agents.append(("Videobahn abspielen", trajs))
        for label, specs in agents:
            try:
                rs = [evaluate_spec(f"{name}: {label}", sp, desc, args.n, TEST_SEED0, args.workers, cache_dir=cache_dir)
                      for sp in specs]  # fmt: skip
            except RuntimeError as e:
                if "keine freie Position" not in str(e):
                    raise
                # viele bzw. große Objekte: nicht jede Zufallsszene geht auf – die Ausbeute im Video-Szenario geht trotzdem
                row["hinweis"] = "Zufallsszenen nicht stellbar (Objekte passen nicht zufällig auf den Tisch)"
                print(f"  {name}: {row['hinweis']} - ausgelassen", flush=True)
                break
            for r in rs:
                print(f"  {r.line()} | Schritte im Mittel {mean_steps_done(r):.2f}", flush=True)
            results += rs
            if label.startswith("Fähigkeit"):
                calib_eps += [e for r in rs for e in r.episodes]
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
            rs = [evaluate_spec(f"{name}: Video-Szenario", skill_spec(pp), desc_v, args.yield_n, TEST_SEED0, args.workers,
                                scene=scene_v) for pp in policies]  # fmt: skip
            rates = [r.rate for r in rs]
            yield_rows.append({"video": name, "task": describe(desc_v), "steps": len(desc_v["steps"]),
                               "replay": spec.meta.get("sim_success"), "policy": rates,
                               "steps_done": [mean_steps_done(r) for r in rs],
                               "episodes": [r.episodes for r in rs]})  # fmt: skip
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
    origin = (f"vorhandene Policies aus {args.policies}" if args.policies else f"{args.steps} Trainingsschritte, {args.breite} Neuronen je Schicht, heikle Augenblicke × {args.heikel}")
    origin += f" · Merkmale Version {args.features}"
    if args.abheben is not None:
        origin += f" · Abheben beim Schrittwechsel {100 * args.abheben:.0f} cm"
    if data is not None and data.meta.get("parts"):
        origin += f" · Daten: {' + '.join(data.meta['parts'])}"
    step_src = data.meta.get("step_sources", []) if data is not None else []
    per_src = data.meta.get("per_source", {}) if data is not None else {}
    step_note = ("; dazu Schritte aus Mehrschritt-Videos als Quellen: "
                 + ", ".join(f"{s} ({per_src[s][1]}/{per_src[s][0]})" if s in per_src else s for s in step_src)
                 if step_src else "")  # fmt: skip
    lines = [f"# Meilenstein 3.2 – Mehrschritt-Aufgaben {stamp}", "",
             f"Aufgaben aus {args.tasks_dir}" + (" (nur Videos)" if args.no_standard else " + Standardaufgaben"), "",
             f"Fähigkeit aus {n_eps} Einzelschritt-Episoden ({len(paths)} Einzelschritt-Videos: "
             f"{', '.join(n for n, _ in paths)}{step_note}) · {origin} · {args.seeds} Trainings-Seeds · "
             f"{args.n} ungesehene Szenen je Aufgabe (Seeds ab {TEST_SEED0}) · Laufzeit {(time.time() - t0) / 60:.0f} min", "",
             f"Datensatz (Erfolg / Versuche je Art; verworfen auch, wenn ein anderer Würfel verschoben wurde): {stats}", "",
             "| Aufgabe | Schritte | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]  # fmt: skip
    for r in rows:
        src = f" – aus {', '.join(r['videos'])}" if r["videos"] else ""
        src += f" – {r['hinweis']}" if r.get("hinweis") else ""
        lines.append(f"| {r['task']} ({r['desc']}){src} | {r['steps']} | " + " | ".join(cell(r.get(lab)) for lab in labels) + " |")
    lines += ["", "Erfolg = alle Schritte der Reihe nach erreicht und am Ende gleichzeitig erfüllt (20 Schritte lang), "
              "Greifer offen. Runde Klammern: Spanne über die Trainings-Seeds; eckige: 95-%-Konfidenzintervall. "
              "„Schr.“ = im Mittel der Reihe nach erreichte Schritte. Die Fähigkeit sah nur Einzelschritt-Episoden; die "
              "Schrittfolge kommt aus der TaskSpec des Videos (Sequenzer, learn/sequencer.py). Videos mit gleicher "
              "Schrittstruktur ergeben dieselbe Sim-Aufgabe (ein Würfel je Objekt, zufällige Szenen); die Videobahn wird "
              "je Video abgespielt (Spanne über die Videos).", ""]  # fmt: skip
    # Warnsignal: Schwellen aus diesem Lauf (Zufallsszenen) oder aus einem früheren; geprüft auf beiden Szenenarten
    thresholds, calib_src = None, "Zufallsszenen dieses Laufs"
    kal = args.warn_kalibrierung  # ausdrücklich angegeben: gilt immer (gleiche Schwellen für alle Sets)
    if kal is None and not any((e.get("warn") or {}).get("n") for e in calib_eps) and args.policies:
        kal = Path(args.policies).parent / "warnsignal.json"
    if ens and kal and Path(kal).exists():
        thresholds = json.loads(Path(kal).read_text(encoding="utf-8"))["thresholds"]
        calib_src = str(kal)
    yield_eps = [e for r in yield_rows for eps in r.get("episodes", []) for e in eps]
    warn_lines, thr = signal_report(calib_eps, {"Zufallsszenen (Fähigkeit)": calib_eps, "Video-Szenen (Ausbeute)": yield_eps},
                                    thresholds) if ens else ([], {})  # fmt: skip
    if ens and thr:
        (out_dir / "warnsignal.json").write_text(json.dumps({"thresholds": thr, "quelle": calib_src,
                                                             "policies": ens}, indent=1, ensure_ascii=False),
                                                 encoding="utf-8")  # fmt: skip
        warn_lines.insert(2, f"Schwellen aus: {calib_src}.")
        warn_lines.insert(3, "")

    def warn_cell(r) -> str:
        ws = [e["warn"] for eps in r.get("episodes", []) for e in eps if (e.get("warn") or {}).get("n")]
        if not ws:
            return "–"
        d = np.mean([w["d_max"] for w in ws])
        t = thr.get("rel_max")  # trennt am besten (AUC 0,83–0,90 auf allen Sets, 06.12.)
        return f"{d:.1f} cm" + (f" · {np.mean([w['rel_max'] > t for w in ws]) * 100:.0f} %" if t is not None else "")

    if yield_rows:
        ok = [np.mean(r["policy"]) for r in yield_rows]
        lines += ["## Ausbeute je Video", "",
                  f"Policy (Fähigkeit + Sequenzer, dieselben Policies) in der *nachgestellten* Szene jedes Videos, je "
                  f"{args.yield_n} leicht verrauschte Fassungen (±1 cm, ±6°). Die Videobahn ist nur die 1:1 übertragene "
                  "menschliche Bewegung; was am Ende handelt, ist die Policy. Mittel über alle Videos: "
                  f"**{np.mean(ok) * 100:.0f} %**, Videos mit ≥ 50 %: {sum(x >= 0.5 for x in ok)} von {len(ok)}.", "",
                  "| Video | erkannte Aufgabe | Videobahn in eigener Szene | Policy im Video-Szenario | "
                  "Uneinigkeit (max. d je Episode, Mittel · gewarnt nach rel) |", "|---|---|---|---|---|"]  # fmt: skip
        for r in yield_rows:
            rates = [x * 100 for x in r["policy"]]
            pol = f"{np.mean(rates):.0f} %" + (f" ({min(rates):.0f}–{max(rates):.0f})" if len(rates) > 1 else "")
            lines.append(f"| {r['video']} | {r['task']} | {'gelingt' if r['replay'] else 'scheitert'} | {pol} | "
                         f"{warn_cell(r)} |")  # fmt: skip
        lines.append("")
    lines += warn_lines
    (out_dir / "multistep.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "yield.json").write_text(json.dumps(yield_rows, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "multistep.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    save_results(results, out_dir / "results.json")
    print(f"\nBericht: {out_dir / 'multistep.md'}  ({(time.time() - t0) / 60:.0f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
