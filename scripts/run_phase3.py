"""Phase-3-Vergleich: Wie gut wird aus wenigen Videos eine Policy, die neue Szenen löst?

Ablauf (alles automatisch, Bericht in data/experiments/<zeitstempel>/report.md):
  1. Datensätze: Videos objektbezogen vermehrt (geprüft) · Videos roh (eigene Szene) · programmierter Experte
  2. Policies trainieren (zustandsbasiert, zielkonditioniert, Aktions-Chunks) – je Policy-Kopf (--heads: l1 =
     Regression, flow = Flow Matching, multimodal) und mit mehreren Trainings-Seeds (--seeds)
  3. Auswertung auf ungesehenen Szenen, ohne und mit Störungen:
       R0  Videobahn abspielen            R1  objektbezogen umgerechnete Videobahn, offen abgespielt
       P-Experte · P-Video-roh · P-Video-vermehrt (Policies im geschlossenen Regelkreis)
  4. Skalierung: Vielfalt (1/2/4/8/alle Videos bei gleicher Episodenzahl) und Menge (Episoden, alle Videos)
  5. Bewegungsübertragung: Pick-and-Place-Videos für die Aufgabe "stack" (Stapeln)

Beispiele:
  python scripts/run_phase3.py                       # vollständig, beide Köpfe (≈ 70 min auf RTX 5060 + 8 Prozessen)
  python scripts/run_phase3.py --heads flow          # nur Flow Matching (≈ 40 min)
  python scripts/run_phase3.py --quick               # Funktionsprüfung (≈ 15 min) – Zahlen nicht aussagekräftig,
                                                     # v. a. Flow Matching braucht mehr als 4000 Trainingsschritte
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
from vidlearn.learn.policy import HEADS, PolicyConfig, train_policy
from vidlearn.paths import DATA_DIR, VIDEO_OUT_DIR
from vidlearn.task.grounding import ground

HEAD_NAMES = {"l1": "L1", "flow": "Flow"}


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
    ap.add_argument("--heads", default="l1,flow", help=f"Policy-Köpfe, kommagetrennt ({', '.join(HEADS)})")
    ap.add_argument("--seeds", type=int, default=3, help="Trainings-Seeds je Policy im Hauptvergleich")
    ap.add_argument("--quick", action="store_true", help="Kurzlauf: 240 Episoden, 4000 Schritte, 30 Szenen, 1 Seed")
    ap.add_argument("--no-scaling", action="store_true", help="Skalierungskurven auslassen")
    ap.add_argument("--no-stack", action="store_true", help="Bewegungsübertragung auf 'stack' auslassen")
    ap.add_argument("--fresh", action="store_true", help="Datensätze neu erzeugen")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    if args.quick:
        args.episodes, args.steps, args.n, args.seeds = 240, 4000, 30, 1
    heads = [h.strip() for h in args.heads.split(",") if h.strip()]
    if not heads or any(h not in HEADS for h in heads):
        ap.error(f"--heads: erlaubt sind {', '.join(HEADS)}")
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
    print(f"Phase-3-Vergleich ({len(paths)} Videos: {', '.join(n for n, _ in paths)}; Köpfe: {', '.join(heads)}) -> {out_dir}")
    results: list[EvalResult] = []
    table: dict[str, dict[str, list[EvalResult]]] = {}

    def train(name: str, data, head: str, seed: int = 0) -> Path:
        print(f"  Trainiere {name} ({len(data.episodes)} Episoden, Kopf {head}, Seed {seed}) ...", flush=True)
        pol, _ = train_policy(data, PolicyConfig(steps=args.steps, seed=seed, head=head), progress=False)
        return pol.save(out_dir / "policies" / f"{name}_{head}_s{seed}.pt")

    def evals(label: str, files: list[Path], perturb: str, task_: str = task) -> list[EvalResult]:
        g = ground(None, task_)
        rs = [evaluate(label, {"kind": "bc", "path": str(f)}, task_, g, args.n, perturb, TEST_SEED0, args.workers) for f in files]
        for r in rs:
            print("    " + r.line(), flush=True)
        results.extend(rs)
        return rs

    def run_eval(label: str, spec_or_fn, perturb_list):
        """spec_or_fn: Funktion (Störung → Ergebnis) oder Liste von Policy-Dateien (mehrere Seeds)."""
        for p in perturb_list:
            if callable(spec_or_fn):
                rs = [spec_or_fn(p)]
                rs[0].name = label
                print("    " + rs[0].line(), flush=True)
                results.extend(rs)
            else:
                rs = evals(label, spec_or_fn, p)
            table.setdefault(label, {})[p] = rs

    # 1) Datensätze
    print("\n1) Datensätze")
    ds_video = get_dataset("transfer", task, args.episodes, paths, args.fresh, args.workers)
    ds_script = get_dataset("scripted", task, args.episodes, [], args.fresh, args.workers)
    ds_replay = get_dataset("replay", task, len(paths), paths, args.fresh, args.workers)
    video_data, script_data = load_dataset(ds_video), load_dataset(ds_script)

    # 2) + 3) Policies und Auswertung
    print("\n2) Offene Abspielungen und Policies")
    run_eval("R0 Videobahn abspielen", lambda p: eval_per_video("R0", "replay", paths, task, args.n, p, args.workers), perturbs[:1])
    run_eval("R1 umgerechnet, offen", lambda p: eval_per_video("R1", "transfer", paths, task, args.n, p, args.workers), perturbs)
    run_eval("P-Video-roh", [train("P-Video-roh", load_dataset(ds_replay), heads[-1])], perturbs[:1])
    for head in heads:
        hn = HEAD_NAMES[head]
        run_eval(f"P-Experte ({hn})", [train("P-Experte", script_data, head, s) for s in range(args.seeds)], perturbs)
        run_eval(f"P-Video-vermehrt ({hn})", [train("P-Video-vermehrt", video_data, head, s) for s in range(args.seeds)], perturbs)

    # 4) Skalierung (je Kopf ein Trainings-Seed)
    scaling: dict[str, list] = {"diversity": [], "quantity": []}
    if not args.no_scaling:
        print("\n3) Skalierung")
        names = [n for n, _ in paths]
        per_video = max(1, args.episodes // len(names))
        rng = np.random.default_rng(0)
        for k in sorted({1, 2, 4, 8, len(names)} & set(range(1, len(names) + 1))):
            chosen = sorted(rng.choice(names, k, replace=False).tolist())
            sub = video_data.subset(chosen, per_video, seed=k)
            row = {"videos": chosen, "episodes": len(sub.episodes), "result": {}}
            for head in heads:
                row["result"][head] = evals(f"{k} Video(s), {len(sub.episodes)} Ep., {head}", [train(f"Vielfalt_{k}", sub, head)], "none")
            scaling["diversity"].append(row)
        for e in sorted({per_video, 2 * per_video, 4 * per_video, len(video_data.episodes)}):
            if e > len(video_data.episodes):
                continue
            sub = video_data.subset(None, e, seed=e)
            row = {"episodes": len(sub.episodes), "result": {}}
            for head in heads:
                if e == len(video_data.episodes):  # = Hauptvergleich (Seed 0)
                    row["result"][head] = table[f"P-Video-vermehrt ({HEAD_NAMES[head]})"]["none"][:1]
                else:
                    row["result"][head] = evals(f"alle Videos, {e} Ep., {head}", [train(f"Menge_{e}", sub, head)], "none")
            scaling["quantity"].append(row)

    # 5) Bewegungsübertragung auf stack
    stack_rows: list[tuple[str, list[EvalResult]]] = []
    stack_stats = None
    if not args.no_stack:
        print("\n4) Bewegungsübertragung auf 'stack'")
        sv = load_dataset(get_dataset("transfer", "stack", args.episodes, paths, args.fresh, args.workers))
        ss = load_dataset(get_dataset("scripted", "stack", args.episodes, [], args.fresh, args.workers))
        stack_stats = sv.meta["stats"]
        for head in heads:
            hn = HEAD_NAMES[head]
            for label, data, name in ((f"Stack: P-Experte ({hn})", ss, "Stack-Experte"),
                                      (f"Stack: P-Video-vermehrt ({hn})", sv, "Stack-Video-vermehrt")):  # fmt: skip
                stack_rows.append((label, evals(label, [train(name, data, head, s) for s in range(args.seeds)], "none", "stack")))
        r = eval_per_video("Stack: R1 umgerechnet, offen", "transfer", paths, "stack", args.n, "none", args.workers)
        print("    " + r.line(), flush=True)
        stack_rows.append((r.name, [r]))
        results.append(r)

    # Bericht
    stats = video_data.meta["stats"]
    lines = [
        f"# Phase 3 – Vergleich {stamp}", "",
        f"Videos ({len(paths)}): {', '.join(n for n, _ in paths)}  ",
        f"Aufgabe: {task} · {args.episodes} Szenen je Datensatz · {args.steps} Trainingsschritte · {args.n} ungesehene "
        f"Test-Szenen (Seeds ab {TEST_SEED0}) · Policy-Köpfe: {', '.join(HEAD_NAMES[h] for h in heads)}"
        + (f" (Flow-Temperatur {PolicyConfig().flow_temp:g})" if "flow" in heads else "")
        + f" · Laufzeit {(time.time() - t0) / 60:.0f} min", "",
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
              "P-* sind Policies im geschlossenen Regelkreis – L1 = Regression (ein Mittelwert je Zustand), "
              "Flow = Flow Matching (erzeugt einen der gezeigten Bewegungsstile). push = Objekt vor dem Greifen "
              "3–5 cm versetzt, obs_noise = Objektposen ±5 mm verrauscht.", ""]  # fmt: skip
    hcols = " | ".join(HEAD_NAMES[h] for h in heads)
    if scaling["diversity"]:
        lines += ["## Skalierung", "", "(je ein Trainings-Seed)", "",
                  "**Vielfalt** (gleiche Episodenzahl je Video, mehr verschiedene Videos):", "",
                  f"| Videos | Episoden | {hcols} |", "|---|---|" + "---|" * len(heads)]  # fmt: skip
        lines += [f"| {', '.join(s['videos'])} | {s['episodes']} | " + " | ".join(cell(s["result"][h]) for h in heads) + " |"
                  for s in scaling["diversity"]]  # fmt: skip
        lines += ["", "**Menge** (alle Videos, mehr umgerechnete Episoden):", "", f"| Episoden | {hcols} |",
                  "|---|" + "---|" * len(heads)]  # fmt: skip
        lines += [f"| {s['episodes']} | " + " | ".join(cell(s["result"][h]) for h in heads) + " |" for s in scaling["quantity"]]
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
