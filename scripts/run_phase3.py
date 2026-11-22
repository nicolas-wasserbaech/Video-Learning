"""Phase-3-Vergleich: Wie gut wird aus wenigen Videos eine Policy, die neue Szenen löst?

Ablauf (alles automatisch, Bericht in data/experiments/<zeitstempel>/report.md):
  1. Datensätze: Videos objektbezogen vermehrt (geprüft) · Videos roh (eigene Szene) · programmierter Experte
  2. Policies trainieren (zustandsbasiert, zielkonditioniert, Aktions-Chunks), je Variante mit mehreren
     Trainings-Seeds (--seeds) – beim Stapeln schwankt das Ergebnis stark zwischen Trainingsläufen
  3. Auswertung auf ungesehenen Szenen, ohne und mit Störungen:
       R0  Videobahn abspielen            R1  objektbezogen umgerechnete Videobahn, offen abgespielt
       P-Experte · P-Video-roh · P-Video-vermehrt (Policies im geschlossenen Regelkreis)
  4. Skalierung: Vielfalt (1/2/4/alle Videos bei gleicher Episodenzahl) und Menge (Episoden, alle Videos)
  5. Bewegungsübertragung: Pick-and-Place-Videos für die Aufgabe "stack" (Stapeln)

Beispiele:
  python scripts/run_phase3.py                 # vollständig (≈ 30–40 min auf RTX 5060 + 8 Prozessen)
  python scripts/run_phase3.py --quick         # Kurzlauf zum Ausprobieren (≈ 5 min)
  python scripts/run_phase3.py --no-stack --no-scaling

Datensätze werden unter data/datasets/phase3_* zwischengespeichert und wiederverwendet (--fresh erzeugt neu).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from vidlearn.learn.datagen import build_dataset, find_video_sources, format_stats, ground_sources
from vidlearn.learn.dataset import load_dataset
from vidlearn.learn.evaluate import TEST_SEED0, EvalResult, evaluate, save_results, wilson
from vidlearn.learn.policy import PolicyConfig, train_policy
from vidlearn.paths import DATA_DIR, VIDEO_OUT_DIR
from vidlearn.task.grounding import ground


def get_dataset(kind: str, task: str, episodes: int, paths, fresh: bool, workers, repeats: int = 1) -> Path:
    out = DATA_DIR / "datasets" / f"phase3_{task}_{kind}_{episodes}"
    if (out / "meta.json").exists() and not fresh:
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        if sorted(meta.get("videos_requested", meta.get("videos", []))) == sorted(n for n, _ in paths) or kind == "scripted":
            print(f"  Datensatz aus Zwischenspeicher: {out.name}")
            return out
    print(f"  Erzeuge Datensatz {out.name} ...")
    build_dataset(kind, task, out, episodes, paths, repeats=repeats, workers=workers, progress=False)
    return out


def merge(name: str, parts: list[EvalResult]) -> EvalResult:
    n = sum(p.n for p in parts)
    k = sum(p.successes for p in parts)
    eps = [e for p in parts for e in p.episodes]
    steps = [e["steps"] for e in eps if e["success"]]
    return EvalResult(name, parts[0].task, parts[0].perturb, n, k, k / n, wilson(k, n), float(np.mean(steps)) if steps else None, eps)


def eval_per_video(label: str, kind: str, paths, task: str, n: int, perturb: str, workers) -> EvalResult:
    """Offene Agenten (R0/R1) je Video auf einem Teil der Test-Seeds, zusammengefasst."""
    g = ground(None, task)
    parts, seed = [], TEST_SEED0
    for j, (name, p) in enumerate(paths):
        nj = n // len(paths) + (1 if j < n % len(paths) else 0)
        if nj == 0:
            continue
        parts.append(evaluate(f"{label}:{name}", {"kind": kind, "source": [name, str(p)]}, task, g, nj, perturb, seed, workers))
        seed += nj
    return merge(label, parts)


def cell(r) -> str:
    """Einzelergebnis: Rate [95-%-KI]; mehrere Trainings-Seeds: Mittel (Spanne über die Seeds)."""
    if r is None:
        return "–"
    if isinstance(r, list):
        if len(r) > 1:
            rates = [x.rate * 100 for x in r]
            return f"{np.mean(rates):.0f} % ({min(rates):.0f}–{max(rates):.0f})"
        r = r[0]
    return f"{r.rate * 100:.0f} % [{r.ci[0] * 100:.0f}–{r.ci[1] * 100:.0f}]"


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="pick_place", choices=["pick_place"])
    ap.add_argument("--videos", action="append", default=[], metavar="NAME", help="nur diese Videobahnen")
    ap.add_argument("--episodes", type=int, default=1200, help="Szenen je Datensatz")
    ap.add_argument("--steps", type=int, default=20000, help="Gradientenschritte je Policy")
    ap.add_argument("--n", type=int, default=100, help="Test-Szenen je Auswertung")
    ap.add_argument("--perturb", action="append", help="Störungen (Standard: none, push, obs_noise)")
    ap.add_argument("--quick", action="store_true", help="Kurzlauf: 240 Episoden, 4000 Schritte, 30 Szenen")
    ap.add_argument("--no-scaling", action="store_true", help="Skalierungskurven auslassen")
    ap.add_argument("--no-stack", action="store_true", help="Bewegungsübertragung auf 'stack' auslassen")
    ap.add_argument("--seeds", type=int, default=3, help="Trainings-Seeds je Policy im Hauptvergleich")
    ap.add_argument("--fresh", action="store_true", help="Datensätze neu erzeugen")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    if args.quick:
        args.episodes, args.steps, args.n, args.seeds = 240, 4000, 30, 1
    perturbs = args.perturb or ["none", "push", "obs_noise"]
    task = args.task
    paths = find_video_sources(VIDEO_OUT_DIR, args.videos or None)
    paths = ground_sources(paths, task)[2]  # nur Videos, deren Bahn in Phase 2 gelang und deren TaskSpec passt
    if not paths:
        print(f"Keine Videobahnen in {VIDEO_OUT_DIR} – zuerst scripts/video_to_trajectory.py ausführen.")
        return 1
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = DATA_DIR / "experiments" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"Phase-3-Vergleich ({len(paths)} Videos: {', '.join(n for n, _ in paths)}) -> {out_dir}")
    results: list[EvalResult] = []
    table: dict[str, dict[str, list[EvalResult]]] = {}

    def train(name: str, data, seed: int = 0) -> Path:
        print(f"  Trainiere {name} ({len(data.episodes)} Episoden, Seed {seed}) ...", flush=True)
        pol, _ = train_policy(data, PolicyConfig(steps=args.steps, seed=seed), progress=False)
        return pol.save(out_dir / "policies" / f"{name}_s{seed}.pt")

    def train_seeds(name: str, data) -> list[Path]:
        return [train(name, data, s) for s in range(args.seeds)]

    def run_eval(label: str, spec_or_fn, perturb_list, task_=task):
        """spec_or_fn: Funktion (Störung → Ergebnis), eine Policy-Datei oder eine Liste (mehrere Seeds)."""
        g = ground(None, task_)
        for p in perturb_list:
            if callable(spec_or_fn):
                rs = [spec_or_fn(p)]
            else:
                files = spec_or_fn if isinstance(spec_or_fn, list) else [spec_or_fn]
                rs = [evaluate(label, {"kind": "bc", "path": str(f)}, task_, g, args.n, p, TEST_SEED0, args.workers) for f in files]
            for r in rs:
                r.name = label
                results.append(r)
                print("    " + r.line(), flush=True)
            table.setdefault(label, {})[p] = rs

    # 1) Datensätze
    print("\n1) Datensätze")
    ds_video = get_dataset("transfer", task, args.episodes, paths, args.fresh, args.workers)
    ds_script = get_dataset("scripted", task, args.episodes, [], args.fresh, args.workers)
    ds_replay = get_dataset("replay", task, len(paths), paths, args.fresh, args.workers)
    video_data = load_dataset(ds_video)

    # 2) + 3) Policies und Auswertung
    print("\n2) Policies trainieren und auswerten")
    p_script = train_seeds("P-Experte", load_dataset(ds_script))
    p_replay = train("P-Video-roh", load_dataset(ds_replay))
    p_video = train_seeds("P-Video-vermehrt", video_data)
    print("  Auswertung:")
    run_eval("R0 Videobahn abspielen", lambda p: eval_per_video("R0", "replay", paths, task, args.n, p, args.workers), perturbs[:1])
    run_eval("R1 umgerechnet, offen", lambda p: eval_per_video("R1", "transfer", paths, task, args.n, p, args.workers), perturbs)
    run_eval("P-Experte", p_script, perturbs)
    run_eval("P-Video-roh", p_replay, perturbs[:1])
    run_eval("P-Video-vermehrt", p_video, perturbs)

    # 4) Skalierung
    scaling = {"diversity": [], "quantity": []}
    if not args.no_scaling:
        print("\n3) Skalierung")
        names = [n for n, _ in paths]
        per_video = max(1, args.episodes // len(names))
        rng = np.random.default_rng(0)
        for k in sorted({1, 2, 4, 8, len(names)} & set(range(1, len(names) + 1))):
            chosen = sorted(rng.choice(names, k, replace=False).tolist())
            sub = video_data.subset(chosen, per_video, seed=k)
            path = train(f"Vielfalt_{k}", sub)
            r = evaluate(f"{k} Video(s), {len(sub.episodes)} Ep.", {"kind": "bc", "path": str(path)}, task, ground(None, task),
                         args.n, "none", TEST_SEED0, args.workers)  # fmt: skip
            print("    " + r.line(), flush=True)
            scaling["diversity"].append({"videos": chosen, "episodes": len(sub.episodes), "result": r})
            results.append(r)
        for e in sorted({per_video, 2 * per_video, 4 * per_video, len(video_data.episodes)}):
            if e > len(video_data.episodes):
                continue
            sub = video_data.subset(None, e, seed=e)
            path = p_video[0] if e == len(video_data.episodes) else train(f"Menge_{e}", sub)
            r = table["P-Video-vermehrt"]["none"][0] if e == len(video_data.episodes) else evaluate(
                f"alle Videos, {e} Ep.", {"kind": "bc", "path": str(path)}, task, ground(None, task), args.n, "none",
                TEST_SEED0, args.workers)  # fmt: skip
            print("    " + r.line(), flush=True)
            scaling["quantity"].append({"episodes": len(sub.episodes), "result": r})
            if e != len(video_data.episodes):
                results.append(r)

    # 5) Bewegungsübertragung auf stack
    stack_rows = []
    stack_stats = None
    if not args.no_stack:
        print("\n4) Bewegungsübertragung auf 'stack'")
        ds_sv = get_dataset("transfer", "stack", args.episodes, paths, args.fresh, args.workers)
        ds_ss = get_dataset("scripted", "stack", args.episodes, [], args.fresh, args.workers)
        stack_stats = json.loads((ds_sv / "meta.json").read_text(encoding="utf-8"))["stats"]
        ps_v = train_seeds("Stack-Video-vermehrt", load_dataset(ds_sv))
        ps_s = train_seeds("Stack-Experte", load_dataset(ds_ss))
        g = ground(None, "stack")
        for label, files in (("Stack: P-Experte", ps_s), ("Stack: P-Video-vermehrt", ps_v)):
            rs = [evaluate(label, {"kind": "bc", "path": str(f)}, "stack", g, args.n, "none", TEST_SEED0, args.workers) for f in files]
            for r in rs:
                print("    " + r.line(), flush=True)
            stack_rows.append((label, rs))
            results += rs
        r = eval_per_video("Stack: R1 umgerechnet, offen", "transfer", paths, "stack", args.n, "none", args.workers)
        print("    " + r.line(), flush=True)
        stack_rows.append((r.name, [r]))
        results.append(r)

    # Bericht
    stats = json.loads((ds_video / "meta.json").read_text(encoding="utf-8"))["stats"]
    lines = [
        f"# Phase 3 – Vergleich {stamp}", "",
        f"Videos ({len(paths)}): {', '.join(n for n, _ in paths)}  ",
        f"Aufgabe: {task} · {args.episodes} Szenen je Datensatz · {args.steps} Trainingsschritte · {args.n} ungesehene "
        f"Test-Szenen (Seeds ab {TEST_SEED0}) · Laufzeit {(time.time() - t0) / 60:.0f} min", "",
        "## Übertragen: Übertragungsrate je Video", "",
        "Anteil zufälliger Szenen, in denen die objektbezogen umgerechnete Videobahn in der Simulation gelingt "
        "(nur diese Episoden kommen in den Datensatz).", "", format_stats(stats), "",
        "## Handeln: Erfolgsrate auf ungesehenen Szenen", "",
        "| Variante | " + " | ".join(perturbs) + " |", "|---|" + "---|" * len(perturbs),
    ]  # fmt: skip
    for label, row in table.items():
        lines.append(f"| {label} | " + " | ".join(cell(row.get(p)) for p in perturbs) + " |")
    lines += ["", f"Eckige Klammern: 95-%-Konfidenzintervall (Wilson) eines Laufs; runde Klammern: Spanne über "
              f"{args.seeds} Trainings-Seeds (Mittelwert davor). R0/R1 sind offene Abspielungen (ohne Lernen); "
              "P-* sind Policies im geschlossenen Regelkreis. push = Objekt vor dem Greifen 3–5 cm versetzt, "
              "obs_noise = Objektposen ±5 mm verrauscht.", ""]  # fmt: skip
    if scaling["diversity"]:
        lines += ["## Skalierung", "", "(je ein Trainings-Seed)", "",
                  "**Vielfalt** (gleiche Episodenzahl je Video, mehr verschiedene Videos):", "",
                  "| Videos | Episoden | Erfolg |", "|---|---|---|"]  # fmt: skip
        lines += [f"| {', '.join(s['videos'])} | {s['episodes']} | {cell(s['result'])} |" for s in scaling["diversity"]]
        lines += ["", "**Menge** (alle Videos, mehr umgerechnete Episoden):", "", "| Episoden | Erfolg |", "|---|---|"]
        lines += [f"| {s['episodes']} | {cell(s['result'])} |" for s in scaling["quantity"]]
        lines.append("")
    if stack_rows:
        lines += ["## Bewegungsübertragung auf 'stack'", "",
                  "Die Pick-and-Place-Videos zeigen kein Stapeln; übertragen wird nur die objektbezogene Bewegung "
                  "(Ablegen auf dem blauen Würfel statt in der Zone).", "", format_stats(stack_stats), "",
                  "| Variante | Erfolg |", "|---|---|"]  # fmt: skip
        lines += [f"| {label} | {cell(rs)} |" for label, rs in stack_rows]
        lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    save_results(results, out_dir / "results.json")
    print(f"\nBericht: {out_dir / 'report.md'}  ({(time.time() - t0) / 60:.0f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
