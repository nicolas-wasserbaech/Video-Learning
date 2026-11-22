"""Pipeline gegen von Hand annotierte Greif-/Ablegezeitpunkte auswerten (Evaluations-Set).

Beispiele:
  python scripts/evaluate_videos.py                                   # Trainings_Videos/Annotations.xml
  python scripts/evaluate_videos.py --only Video_6_hard --only Video_1
  python scripts/evaluate_videos.py --prompt Video_1_Figure="action figure,toy figure,figurine"

Die Annotationstabelle braucht je Video eine Zeile (erste Spalte = Dateiname ohne Endung) mit den Spalten
"Aufnahme" und "Ablage" (mm:ss.hh), optional "Prompt" (Objektbegriffe, englisch). Videos ohne Prompt nutzen den
Standard-Prompt (Würfel). Zwischenergebnisse werden mit scripts/video_to_trajectory.py geteilt (data/from_video/).
Ergebnis: Tabelle in der Konsole und Bericht in data/eval/ (Markdown, CSV, JSON).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

from vidlearn.paths import DATA_DIR, ROOT, VIDEO_OUT_DIR
from vidlearn.video.detector import DEFAULT_PROMPT
from vidlearn.video.evaluation import EvalRow, format_markdown, load_annotations, summarize
from vidlearn.video.pipeline import PipelineOptions, run_video

VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def find_video(folder: Path, name: str) -> Path | None:
    return next((folder / f"{name}{s}" for s in VIDEO_SUFFIXES if (folder / f"{name}{s}").exists()), None)


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, default=ROOT / "Trainings_Videos" / "Annotations.xml")
    ap.add_argument("--videos", type=Path, help="Ordner mit den Videos (Standard: Ordner der Annotationsdatei)")
    ap.add_argument("--prompt", action="append", default=[], metavar="VIDEO=BEGRIFFE", help="Prompt für ein Video")
    ap.add_argument("--only", action="append", default=[], metavar="VIDEO", help="nur diese Videos auswerten")
    ap.add_argument("--tolerance", type=float, default=0.5, help="Toleranz für die Trefferquote [s]")
    ap.add_argument("--redetect", action="store_true", help="Zwischenergebnisse neu berechnen")
    ap.add_argument("--verbose", action="store_true", help="Ausgaben der Pipeline anzeigen")
    args = ap.parse_args()

    anns = load_annotations(args.annotations)
    folder = args.videos or args.annotations.parent
    prompts = dict(p.split("=", 1) for p in args.prompt)
    names = [n for n in anns if not args.only or n in args.only]
    print(f"{len(names)} annotierte Videos aus {args.annotations}")

    rows: list[EvalRow] = []
    for name in names:
        ann = anns[name]
        video = find_video(folder, name)
        if video is None:
            print(f"  {name}: Video nicht gefunden – übersprungen")
            continue
        prompt = prompts.get(name) or ann.prompt or DEFAULT_PROMPT
        opts = PipelineOptions(object_prompt=prompt, redetect=args.redetect)
        t0 = time.time()
        log = io.StringIO()
        try:
            if args.verbose:
                result = run_video(video, VIDEO_OUT_DIR / f"{name}.npz", opts)
            else:
                with redirect_stdout(log):
                    result = run_video(video, VIDEO_OUT_DIR / f"{name}.npz", opts)
            rep = result.retarget.report
            note = f"{rep['n_grasps']} Greifphasen" if rep["n_grasps"] != 1 else ""
            row = EvalRow(name, ann, result.t_grasp, result.t_release, result.sim.success,
                          (result.sim.tracking_err_max or 0) * 1000, note)  # fmt: skip
        except Exception as e:  # ein fehlerhaftes Video soll die Auswertung nicht abbrechen
            row = EvalRow(name, ann, None, None, False, None, f"Fehler: {e}")
        rows.append(row)
        eg, er = row.err_grasp, row.err_release
        print(f"  {name:16s} Aufnahme Δ {eg:+5.2f} s | Ablage Δ {er:+5.2f} s | Simulation {'Erfolg' if row.success else 'gescheitert'}"
              f"  ({time.time() - t0:.0f} s)" if eg is not None and er is not None else f"  {name:16s} {row.note}")  # fmt: skip

    summary = summarize(rows, args.tolerance)
    md = format_markdown(rows, summary)
    print("\n" + md)

    out_dir = DATA_DIR / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (out_dir / f"report_{stamp}.md").write_text(f"# Auswertung {stamp}\n\nAnnotationen: {args.annotations}\n\n{md}\n", encoding="utf-8")
    with open(out_dir / f"report_{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["video", "aufnahme_annotiert", "aufnahme_erkannt", "delta_aufnahme", "ablage_annotiert",
                    "ablage_erkannt", "delta_ablage", "simulation_erfolg", "hinweis"])  # fmt: skip
        for r in rows:
            w.writerow([r.name, r.annotation.grasp, r.t_grasp, r.err_grasp, r.annotation.release, r.t_release,
                        r.err_release, r.success, r.note])  # fmt: skip
    (out_dir / f"report_{stamp}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\nBericht: {out_dir / f'report_{stamp}.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
