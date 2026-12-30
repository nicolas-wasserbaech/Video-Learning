"""Ausweichen lernen: Übungsdaten, in denen der Greifer an Hindernissen vorbei muss, und die Probe, ob eine Policy es kann.

Der Arm beginnt tief am gerade abgelegten Würfel, dicht über dem Tisch oder am Rand des Arbeitsraums, oft steht ein Würfel im Weg. Die
Simulation probiert Wege aus (erst die Videobewegung, dann immer größere Umwege) und behält, was gelingt, ohne etwas zu verschieben
(learn/skills.py, make_avoid_jobs). Eine Regel "erst hochfahren" gibt es nicht – die Policy lernt es aus diesen Folgen.

Beispiele:
  python scripts/ausweichen.py --auftraege 1600                        # → data/datasets/phase3_skill7_ausweichen_1600/
  python scripts/run_multistep.py --zusatzdaten data/datasets/phase3_skill7_ausweichen_1600 --abheben 0   # damit lernen und messen
  python scripts/ausweichen.py --probe data/experiments/20261206_132852/policies data/experiments/<neu>/policies   # kann sie es?
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from vidlearn.learn.datagen import find_video_sources, ground_sources, multistep_sources
from vidlearn.learn.skills import (AVOID_PROBE_SEED0, AVOID_TRIES, SKILL_DATA_VERSION, build_jobs_dataset, job_kind, make_avoid_jobs,
                                   score_skill_jobs, skill_sources)  # fmt: skip
from vidlearn.paths import DATA_DIR, VIDEO_OUT_DIR


def probe(folders: list[Path], n: int, workers: int | None) -> list[str]:
    """Policies in neuen Szenen derselben Art (andere Seeds): gelungen und dabei nichts verschoben, je Anfangslage."""
    jobs = make_avoid_jobs(n, 1, AVOID_PROBE_SEED0)
    res = {f: score_skill_jobs(sorted(f.glob("*.pt")), jobs, workers, progress=False) for f in folders}
    L = ["| Anfangslage | Szenen | " + " | ".join(f"{f.parent.name}: gelungen, nichts verschoben | etwas verschoben" for f in folders) + " |",
         "|---|---|" + "---|---|" * len(folders)]  # fmt: skip
    rows = [r for r in res[folders[0]] if "error" not in r]
    for k in [*sorted({job_kind(r) for r in rows}), "alle"]:
        sel = {f: [r for r in res[f] if "error" not in r and k in (job_kind(r), "alle")] for f in folders}
        cells = [f"{100 * np.mean([r['success'] and not r['disturbed'] for r in q]):.0f} % | {100 * np.mean([r['disturbed'] for r in q]):.0f} %"
                 for q in sel.values()]  # fmt: skip
        L.append(f"| {k} | {len(sel[folders[0]])} | " + " | ".join(cells) + " |")
    return L


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auftraege", type=int, default=1600, help="Szenen, für die ein sauberer Weg gesucht wird")
    ap.add_argument("--versuche", type=int, default=AVOID_TRIES, help="Wege je Szene, bis einer gelingt")
    ap.add_argument("--probe", type=Path, nargs="+", metavar="ORDNER", help="keine Daten erzeugen, sondern die Policies dieser Ordner prüfen")
    ap.add_argument("--szenen", type=int, default=300, help="Szenen der Probe")
    ap.add_argument("--workers", type=int, default=None, help="Arbeitsprozesse")
    args = ap.parse_args()
    if args.probe:
        print("\n".join(probe(args.probe, args.szenen, args.workers)))
        return 0
    t0 = time.time()
    found = find_video_sources(VIDEO_OUT_DIR)
    paths = ground_sources(found, "pick_place")[2]
    sources, steps = skill_sources(paths, multistep_sources(found), progress=False)
    print(f"{len(sources)} Bewegungsquellen aus {VIDEO_OUT_DIR}")
    out = DATA_DIR / "datasets" / f"phase3_skill{SKILL_DATA_VERSION}_ausweichen_{args.auftraege}"
    meta = {"kind": "ausweichen", "videos": [n for n, _ in paths], "step_sources": [s.name for s in steps]}
    _, res = build_jobs_dataset(out, sources, make_avoid_jobs(args.auftraege, len(sources), tries=args.versuche), args.workers, meta=meta)
    print("\n| Anfangslage | Szenen | Videobewegung reicht | Weg gefunden |\n|---|---|---|---|")
    for k in sorted({job_kind(r) for r in res}):
        q = [r for r in res if job_kind(r) == k]
        print(f"| {k} | {len(q)} | {sum(r['success'] and r['attempt'] == 0 for r in q)} | {sum(r['success'] for r in q)} |")
    print(f"\n{sum(r['success'] for r in res)} von {len(res)} Szenen behalten → {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
