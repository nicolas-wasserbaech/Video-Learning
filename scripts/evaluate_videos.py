"""Pipeline gegen von Hand annotierte Greif-/Ablegezeitpunkte auswerten (Evaluations-Set).

Beispiele:
  python scripts/evaluate_videos.py                                   # Trainings_Videos/Annotations.xml
  python scripts/evaluate_videos.py --only Video_6_hard --only Video_1
  python scripts/evaluate_videos.py --prompt Video_1_Figure="action figure,toy figure,figurine"
  python scripts/evaluate_videos.py --annotations Test_Videos/Test_Annotations.xml --out data/from_video_test   # Testset

Die Annotationstabelle braucht je Schritt eine Zeile (erste Spalte = Dateiname ohne Endung) mit den Spalten
"Aufnahme" und "Ablage" (mm:ss.hh), optional "Prompt" (Objektbegriffe, englisch) und "Ziel" (frei | neben <Objekt> |
auf <Objekt>). Mehrschritt-Videos: mehrere Zeilen mit demselben Namen. Videos ohne Prompt nutzen den
Standard-Prompt (Würfel). Zwischenergebnisse werden mit scripts/video_to_trajectory.py geteilt (data/from_video/).
Verglichen werden Zeitpunkte (Greifen/Ablegen), Zielrelation, Bezugs-Gegenstand und Schrittanzahl (aus der TaskSpec,
<name>_task.json), dazu je Clip, ob er ganz verstanden ist (alle Schritte, Zeiten ±1 s, Relation).
Ergebnis: Tabelle in der Konsole und Bericht in data/eval/ (Markdown, CSV, JSON). Die ehrliche Ende-zu-Ende-Zahl
(verstanden und von der Policy gelöst) liefert scripts/end_to_end.py aus dem CSV-Bericht und der Ausbeute.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

from vidlearn.paths import DATA_DIR, ROOT, VIDEO_OUT_DIR
from vidlearn.video.detector import normalize_prompt
from vidlearn.video.evaluation import (Annotation, EvalRow, annotated_refs, format_markdown, load_annotations,
                                      ref_matches, summarize)  # fmt: skip
from vidlearn.video.pipeline import PipelineOptions, run_video

VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def object_prompt(label: str | None) -> str:
    """Prompt aus dem Label der Annotation (Objekte mit "/" getrennt, Umschreibungen mit ","), aufbereitet wie in der
    Pipeline (detector.normalize_prompt)."""
    return normalize_prompt(label)


def find_video(folder: Path, name: str) -> Path | None:
    """Videodatei zum annotierten Namen; auch mit Namenszusatz ("Video_12_ToyCar" → Video_12_ToyCar_mehrstufig.mp4)."""
    exact = next((folder / f"{name}{s}" for s in VIDEO_SUFFIXES if (folder / f"{name}{s}").exists()), None)
    if exact is not None:
        return exact
    more = sorted(p for p in folder.glob(f"{name}_*") if p.suffix.lower() in VIDEO_SUFFIXES)
    return more[0] if len(more) == 1 else None


def evaluate_clip(name: str, ann: Annotation, video: Path, out: Path, opts: PipelineOptions, verbose: bool = False) -> tuple[list[EvalRow], float]:
    """Ein Clip durch die Pipeline, verglichen mit seiner Annotation: (Zeile je Schritt, Dauer [s])."""
    t0 = time.time()
    try:
        with nullcontext() if verbose else redirect_stdout(io.StringIO()):
            result = run_video(video, out / f"{name}.npz", opts)
        rep = result.retarget.report
        note = f"{rep['n_grasps']} Greifphasen" if rep["n_grasps"] != 1 else ""
        if ann.cuts or (result.ranges and len(result.ranges) > 1):  # Schnitte: erkannt vs. annotiert
            n_cut = max(len(result.ranges or []) - 1, 0)
            cut = f"Schnitte {n_cut} (annotiert {ann.cuts if ann.cuts is not None else '?'})"
            if result.skip:
                cut += f", {len(result.skip)} Einstellung(en) übersprungen"
            note = "; ".join(x for x in (note, cut) if x)
        if result.replays:  # zeitverzögerte Schnitte (Wiederholung übersprungen)
            rep = ", ".join(f"Wiederholung nach Schnitt {r['t_cut']:.1f} s ({r['delay']:.1f} s)" for r in result.replays)
            note = "; ".join(x for x in (note, rep) if x)
        if ann.remark:
            note = "; ".join(x for x in (note, ann.remark) if x)
        det = result.spec.steps if result.spec is not None else []
        n_complete = sum(st.t_release is not None for st in det)  # nur Schritte mit erkanntem Ablegen zählen
        trk = (result.sim.tracking_err_max or 0) * 1000

        def ref_name(d):  # Name des Bezugs (Unterlage, Nachbar oder bewegtes Objekt), None = keiner
            i = None if d is None or d.goal_type == "free" else d.goal.get("ref")
            objs = result.spec.objects if result.spec is not None else []
            return objs[i].name if i is not None and 0 <= i < len(objs) else None

        if len(ann.steps) <= 1:  # ein Schritt: erstes Greifen / letztes Ablegen (wie bisher)
            new = [EvalRow(name, ann, result.t_grasp, result.t_release, result.sim.success, trk, note,
                           det[-1].goal_type if det else None, n_complete,
                           ref_detected=ref_name(det[-1] if det else None))]  # fmt: skip
        else:  # Schritt für Schritt
            new = []
            labels = [o.lower() for o in ann.objects]  # Reihenfolge = Objektgruppen im Prompt
            groups = (result.spec.meta.get("object_groups") or []) if result.spec is not None else []
            for k, st in enumerate(ann.steps):
                d = det[k] if k < len(det) else None
                a = Annotation(f"{name} #{k + 1}", st.grasp, st.release, ann.prompt, st.goal, ann.steps)
                ok = None
                if len(labels) > 1 and d is not None and d.obj < len(groups) and st.label:
                    ok = groups[d.obj] == labels.index(st.label.strip().lower())
                new.append(EvalRow(a.name, a, d.t_grasp if d else None, d.t_release if d else None, result.sim.success,
                                   trk, note if k == 0 else "", d.goal_type if d else None,
                                   n_complete if k == 0 else None, ok, ref_name(d)))  # fmt: skip
    except Exception as e:  # ein fehlerhaftes Video soll die Auswertung nicht abbrechen
        new = [EvalRow(name, ann, None, None, False, None, f"Fehler: {e}")]
    return new, time.time() - t0


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, default=ROOT / "Trainings_Videos" / "Annotations.xml")
    ap.add_argument("--videos", type=Path, help="Ordner mit den Videos (Standard: Ordner der Annotationsdatei)")
    ap.add_argument("--prompt", action="append", default=[], metavar="VIDEO=BEGRIFFE", help="Prompt für ein Video")
    ap.add_argument("--only", action="append", default=[], metavar="VIDEO", help="nur diese Videos auswerten")
    ap.add_argument("--tolerance", type=float, default=0.5, help="Toleranz für die Trefferquote [s]")
    ap.add_argument("--out", type=Path, default=VIDEO_OUT_DIR,
                    help="Ordner für Zwischenergebnisse, Bahnen und TaskSpecs (Standard: data/from_video – die "
                         "Phase-3-Datenmaschine liest dort ihre Quellen; ein Testset daher getrennt ablegen, z. B. "
                         "data/from_video_test)")
    ap.add_argument("--goal-fix", action="append", default=[], metavar="VIDEO#SCHRITT=ZIEL",
                    help="Ziel eines Schritts für die Auswertung ersetzen, ohne die Annotationsdatei zu ändern, "
                         "z. B. \"TT6#1=auf Buch\" (Tippfehler in der Annotation)")
    ap.add_argument("--no-labels", action="store_true",
                    help="Objekte nicht aus der Label-Spalte, sondern vom lokalen Bild-Sprach-Modell benennen lassen "
                         "(--object-prompt auto; wie bei YouTube-Videos ohne Annotation)")
    ap.add_argument("--redetect", action="store_true", help="Zwischenergebnisse neu berechnen")
    ap.add_argument("--tracker", default="greifen", choices=["greifen", "zustaende"],
                    help="Objektverfolgung (siehe video_to_trajectory.py --tracker)")
    ap.add_argument("--static-objects", action="store_true",
                    help="nie bewegte Objekte in die Szene stellen (siehe video_to_trajectory.py --static-objects)")
    ap.add_argument("--zustandswechsel", action=argparse.BooleanOptionalAction, default=True,
                    help="Schritte über Schnitte absichern, Standard (siehe video_to_trajectory.py --zustandswechsel)")
    ap.add_argument("--ortswechsel", action=argparse.BooleanOptionalAction, default=True,
                    help="fehlende Schritte aus Ortswechseln ergänzen, Standard (siehe video_to_trajectory.py --ortswechsel)")
    ap.add_argument("--verstehen", choices=["regeln", "netz"], default="netz",
                    help="wer entscheidet, wann gegriffen und abgelegt wird: netz (Standard) = zwei unabhängige Modelle sehen das Video "
                         "an, gelernte Auswertung (docs/README_ausfuehrlich_de.md); regeln = feste Regeln, auch wenn ein Modell fehlt")
    ap.add_argument("--relation", choices=["regeln", "netz"], default="netz",
                   help="wer entscheidet, ob auf etwas oder daneben abgelegt wird: netz (Standard) = das Video-Modell mit gelernter Auswertung "
                        "(nur mit --verstehen netz); regeln = Lage der Kästen im Bild")
    ap.add_argument("--kamerabewegung", action=argparse.BooleanOptionalAction, default=True,
                   help="Schwenk und Zoom der Kamera herausrechnen (nur mit --verstehen netz); --no-kamerabewegung = aus")
    ap.add_argument("--umzuege", action=argparse.BooleanOptionalAction, default=True,
                   help="jeden erkannten Gegenstand einzeln verfolgen: mehrere schnell nacheinander umgestellte Gegenstände werden "
                        "einzelne Schritte (Standard, wirkt nur mit Drehbuch; --no-umzuege schaltet ab)")
    ap.add_argument("--bestand", action=argparse.BooleanOptionalAction, default=True,
                   help="laufend prüfen, welche Plätze belegt sind: verschmolzene Schritte teilen "
                        "(nur mit Drehbuch); --no-bestand = aus")
    ap.add_argument("--drehbuch", action=argparse.BooleanOptionalAction, default=True,
                   help="ohne vorgegebene Namen (Standard): erst aus dem ganzen Video bestimmen, welcher Gegenstand in welchem Schritt "
                        "gegriffen wird, danach Hand und Objekte suchen; --no-drehbuch = Aufzählung für den ganzen Clip")
    ap.add_argument("--oeffnen", action=argparse.BooleanOptionalAction, default=False,
                    help="Loslassen auch am Öffnen der Hand erkennen, Option (siehe video_to_trajectory.py --oeffnen)")
    ap.add_argument("--prozesse", type=int, default=1,
                    help="so viele Clips gleichzeitig; mehr als 1 nur, wenn die teuren Zwischenergebnisse (Hände, Objekte, Masken) schon da sind "
                         "– sonst reicht der Grafikspeicher nicht")
    ap.add_argument("--verbose", action="store_true", help="Ausgaben der Pipeline anzeigen")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    anns = load_annotations(args.annotations)
    for fix in args.goal_fix:  # z. B. "TT6#1=auf Buch"
        key, text = fix.split("=", 1)
        name, _, k = key.partition("#")
        steps = anns[name.strip()].steps
        steps[int(k or 1) - 1].goal = text.strip()
        anns[name.strip()].goal = steps[0].goal
        print(f"  Ziel korrigiert: {name.strip()} Schritt {int(k or 1)} = '{text.strip()}'")
    unknown = sorted({n for a in anns.values() for st in a.steps for _, n in annotated_refs(st.goal)
                      if ref_matches(n, "") is None})  # fmt: skip
    if unknown:  # Bezug wird dort nicht bewertet – Namen in evaluation.REF_TERMS ergänzen
        print(f"  Hinweis: Bezugsnamen ohne Zuordnung (nicht bewertet): {', '.join(unknown)}")
    folder = args.videos or args.annotations.parent
    prompts = dict(p.split("=", 1) for p in args.prompt)
    names = [n for n in anns if not args.only or n in args.only]
    print(f"{len(names)} annotierte Videos aus {args.annotations}")

    jobs = []
    for name in names:
        video = find_video(folder, name)
        if video is None:
            print(f"  {name}: Video nicht gefunden – übersprungen")
            continue
        prompt = prompts.get(name) or ("auto" if args.no_labels else object_prompt(anns[name].prompt))
        opts = PipelineOptions(object_prompt=prompt, redetect=args.redetect, tracker=args.tracker,
                               static_objects=args.static_objects, zustandswechsel=args.zustandswechsel,
                               ortswechsel=args.ortswechsel, oeffnen=args.oeffnen, verstehen=args.verstehen,
                               drehbuch=args.drehbuch, relation=args.relation, kamerabewegung=args.kamerabewegung, bestand=args.bestand, umzuege=args.umzuege)
        jobs.append((name, anns[name], video, args.out, opts, args.verbose))

    rows: list[EvalRow] = []
    with ProcessPoolExecutor(args.prozesse) if args.prozesse > 1 else nullcontext() as pool:
        for new, seconds in pool.map(evaluate_clip, *zip(*jobs)) if pool and jobs else (evaluate_clip(*j) for j in jobs):
            rows += new
            row, name = new[0], new[0].name.split(" #")[0]
            eg, er = row.err_grasp, row.err_release
            print(f"  {name:16s} Aufnahme Δ {eg:+5.2f} s | Ablage Δ {er:+5.2f} s | Simulation {'Erfolg' if row.success else 'gescheitert'}"
                  f"  ({seconds:.0f} s)" if eg is not None and er is not None else f"  {name:16s} {row.note}", flush=True)  # fmt: skip

    summary = summarize(rows, args.tolerance)
    md = format_markdown(rows, summary)
    print("\n" + md)

    out_dir = DATA_DIR / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    prefix = "report" if Path(args.out).resolve() == VIDEO_OUT_DIR.resolve() else f"{Path(args.out).name}_report"
    (out_dir / f"{prefix}_{stamp}.md").write_text(f"# Auswertung {stamp}\n\nAnnotationen: {args.annotations} · Ergebnisse in {args.out}\n\n{md}\n", encoding="utf-8")
    with open(out_dir / f"{prefix}_{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["video", "aufnahme_annotiert", "aufnahme_erkannt", "delta_aufnahme", "ablage_annotiert",
                    "ablage_erkannt", "delta_ablage", "ziel_annotiert", "ziel_erkannt", "simulation_erfolg", "hinweis",
                    "bezug_erkannt", "bezug_richtig", "schritte_erkannt"])  # fmt: skip
        for r in rows:
            w.writerow([r.name, r.annotation.grasp, r.t_grasp, r.err_grasp, r.annotation.release, r.t_release,
                        r.err_release, r.annotation.goal, r.goal_detected, r.success, r.note, r.ref_detected,
                        r.ref_correct, r.steps_detected])  # fmt: skip
    (out_dir / f"{prefix}_{stamp}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\nBericht: {out_dir / f'{prefix}_{stamp}.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
