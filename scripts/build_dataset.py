"""Demo-Datensatz für das Policy-Training erzeugen (Phase 3, "Übertragen").

Beispiele:
  python scripts/build_dataset.py --source video --task pick_place --episodes 1200    # alle Videos, vermehrt
  python scripts/build_dataset.py --source video --videos Video_1 --videos Video_2     # nur diese Videos
  python scripts/build_dataset.py --source scripted --episodes 1200                    # Referenz: Experte
  python scripts/build_dataset.py --source replay                                      # Videos unverändert
  python scripts/build_dataset.py --source video --task stack                          # Bewegungsübertragung

Quellen:
  video     Videobahnen aus data/from_video (scripts/video_to_trajectory.py) werden objektbezogen auf zufällige
            Szenen umgerechnet und in der Simulation geprüft – nur Erfolge kommen in den Datensatz.
  replay    jede Videobahn unverändert in ihrer eigenen, nachgestellten Szene (Basislinie "Video roh")
  scripted  programmierter Experte (Referenz/Obergrenze)

Ausgabe: data/datasets/<name>/ (episodes.npz, meta.json) und die Übertragungsrate je Video.
"""

from __future__ import annotations

import argparse
import sys

from vidlearn.learn.datagen import build_dataset, find_video_sources, format_stats
from vidlearn.paths import DATA_DIR, VIDEO_OUT_DIR

KINDS = {"video": "transfer", "replay": "replay", "scripted": "scripted"}


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=list(KINDS), default="video")
    ap.add_argument("--task", choices=["pick_place", "stack"], default="pick_place")
    ap.add_argument("--videos", action="append", default=[], metavar="NAME", help="nur diese Videobahnen (Standard: alle)")
    ap.add_argument("--episodes", type=int, default=1200, help="Anzahl Szenen (video/scripted)")
    ap.add_argument("--repeats", type=int, default=1, help="replay: Wiederholungen je Video (ab der 2. mit --sigma)")
    ap.add_argument("--sigma", type=float, default=0.0, help="Bahnrauschen [m] (DART-artig, Standard aus)")
    ap.add_argument("--seed0", type=int, default=0, help="erster Seed der Szenen (Test-Seeds ab 10000 meiden)")
    ap.add_argument("--workers", type=int, default=None, help="parallele Prozesse (Standard: min(8, CPUs-2))")
    ap.add_argument("--name", help="Name des Datensatzes (Standard: <task>_<source>)")
    args = ap.parse_args()

    kind = KINDS[args.source]
    paths = find_video_sources(VIDEO_OUT_DIR, args.videos or None) if kind != "scripted" else []
    if kind != "scripted":
        if not paths:
            print(f"Keine Videobahnen in {VIDEO_OUT_DIR} – zuerst scripts/video_to_trajectory.py ausführen.")
            return 1
        print("Videos: " + ", ".join(n for n, _ in paths))
    name = args.name or f"{args.task}_{args.source}"
    out = DATA_DIR / "datasets" / name
    print(f"Erzeuge Datensatz '{name}' ({args.source}, Aufgabe {args.task}) ...")
    try:
        path, stats = build_dataset(kind, args.task, out, args.episodes, paths, args.sigma, args.seed0, args.repeats, args.workers)
    except ValueError as e:
        print(f"FEHLER: {e}")
        return 1
    print("\n" + format_stats(stats))
    print(f"\nDatensatz gespeichert: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
