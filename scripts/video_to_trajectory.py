"""Video → Handbahn → Roboter-Trajektorie (Phase 2).

Erkennt Hand und Objekt im Video, rekonstruiert die 3D-Handbahn, erkennt Greifen/Loslassen an der Objektbewegung,
überträgt die Bahn auf den Panda-Greifer, stellt die Szene nach (Würfel am Greifpunkt, Ziel am Ablegepunkt) und
bewertet das Ergebnis in der Simulation.

Beispiele:
  python scripts/video_to_trajectory.py --synthetic --play                          # Vorführung ohne Video
  python scripts/video_to_trajectory.py meinvideo.mp4 --preview --compare         # Kamera und Gegenstände werden selbst bestimmt
  python scripts/video_to_trajectory.py meinvideo.mp4 --pitch 90                     # Neigung von Hand vorgeben
  python scripts/video_to_trajectory.py meinvideo.mp4 --object-prompt "rubik's cube"  # Objekt per Text-Prompt
  python scripts/video_to_trajectory.py meinvideo.mp4 --object-prompt "rubik's cube / cylinder,soap bubbles"  # mehrere Objekte
  python scripts/video_to_trajectory.py meinvideo.mp4 --object mark                 # Objekt per Maus markieren
  python scripts/video_to_trajectory.py meinvideo.mp4 --object-box 640,570,190,225 --object-time 0

Objekt (--object):
  auto    prompt, falls der Detektor installiert ist und etwas findet, sonst change (Standard)
  prompt  Objekterkennung per Text-Prompt (YOLOE-26, --object-prompt, englische Begriffe); in jedem Frame erkannt,
          kurze Verdeckungen durch die Hand werden mit einem Tracker überbrückt
  change  Bildbereich, der sich zwischen Clipanfang und -ende verändert hat und den die Hand berührt
          (feste Kamera nötig, Objekt muss am Ende woanders liegen)
  mark    Objekt in einem Fenster per Rechteck markieren (ENTER bestätigt)
  none    keine Objektverfolgung; Greifen wird am Daumen-Zeigefinger-Abstand erkannt (nur für Pinzettengriffe)
  Ist der Detektor installiert, wird auch eine markierte/vorgegebene Box per Prompt weiterverfolgt.

Tipps für eigene Aufnahmen: Kamera fest (Stativ/angelehnt), Hand und Objekt gut sichtbar, ein Objekt pro Clip;
Kameraneigung und Bildwinkel werden aus dem Bild geschätzt (MoGe-2, Tischebene um das ruhende Objekt);
--pitch/--fov übersteuern die Schätzung (30 = schräg gegenüber, 90 = senkrecht von oben).

Ausgaben – Ordner: Videos aus Trainings_Videos/ nach data/from_video/ (dort liest die Phase-3-Datenmaschine ihre
Trainingsquellen), alle anderen Videos nach data/from_video_test/ (Testvideos geraten so nicht ins Training);
mit --out frei wählbar:
  <name>.npz            Trajektorie (abspielbar mit scripts/play_trajectory.py)
  <name>_hands.npz      Zwischenergebnis der Handerkennung (Cache; mit --redetect neu berechnen)
  <name>_detections.npz Objekterkennung auf allen Frames (Cache)
  <name>_object.npz     Zwischenergebnis der Objektverfolgung (Cache; wird bei anderem Prompt/Modus neu berechnet)
  <name>_camera.json    geschätzte Kamerageometrie (Cache)
  <name>_preview.mp4    Video mit eingezeichneter Hand, Objekt und Greifzustand (--preview)
  <name>_compare.mp4    Video und Simulation nebeneinander, rechts die verstandenen Schritte in Worten (--compare)
  <name>_schritte.txt   die verstandenen Schritte in Worten
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vidlearn.paths import DATA_DIR, VIDEO_OUT_DIR

TEST_OUT_DIR = DATA_DIR / "from_video_test"


def default_out(video: Path) -> Path:
    """Trainingsvideos (Ordner Trainings_Videos) → data/from_video (Quellen der Datenmaschine), sonst → data/from_video_test."""
    folder = VIDEO_OUT_DIR if Path(video).resolve().parent.name == "Trainings_Videos" else TEST_OUT_DIR
    return folder / f"{Path(video).stem}.npz"
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.rollout import run_trajectory
from vidlearn.task.language import as_text
from vidlearn.video.detector import DEFAULT_MODEL, DEFAULT_PROMPT
from vidlearn.video.pipeline import PipelineOptions, make_spec, process_track, run_video
from vidlearn.video.preview import write_comparison, write_preview
from vidlearn.video.synthetic import make_synthetic_track


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path, nargs="?", help="Videodatei (mp4, mov, ...)")
    ap.add_argument("--synthetic", action="store_true", help="synthetische Handbewegung statt Video")
    ap.add_argument("--out", type=Path, help="Ausgabedatei (.npz); Standard: data/from_video/<name>.npz für Videos aus "
                    "Trainings_Videos/, sonst data/from_video_test/<name>.npz")
    g = ap.add_argument_group("Handerkennung")
    g.add_argument("--hand", default="auto", choices=["auto", "left", "right"], help="auto = Hand mit der meisten Bewegung")
    g.add_argument("--start", type=float, default=0.0, help="Startzeit im Video [s]")
    g.add_argument("--end", type=float, help="Endzeit im Video [s]")
    g.add_argument("--stride", type=int, default=1, help="nur jeden n-ten Frame analysieren")
    g.add_argument("--redetect", action="store_true", help="Cache ignorieren")
    g = ap.add_argument_group("Objekt & Greiferkennung")
    g.add_argument("--object", default="auto", choices=["auto", "prompt", "change", "mark", "none"], help="siehe oben")
    g.add_argument("--object-prompt", default="auto",
                   help=f"auto (Standard) = das lokale Bild-Sprach-Modell (Qwen3.5, offline) bestimmt selbst, was gegriffen wird; "
                        f"sonst Objektbegriff(e), englisch, kommagetrennt, mehrere Objekte mit '/' trennen, z. B. "
                        f"\"toy cube,rubik's cube / blue rubik's cube\" – nur dann vorgeben, wenn sie sicher stimmen "
                        f"(ohne Modell gilt: {DEFAULT_PROMPT})")
    g.add_argument("--tracker", default="greifen", choices=["greifen", "zustaende"],
                   help="Objektverfolgung: greifen = greifzentriert (Standard) – Tragephasen aus der Hand, Objekt per "
                        "SAM 2 an der Greifstelle (ohne SAM 2 automatisch zustaende); zustaende = genannte Objekte + "
                        "Zustandsfolge (bisheriger Tracker)")
    g.add_argument("--no-replays", action="store_true",
                   help="zeitverzögerte Schnitte nicht erkennen (sonst: wiederholt die neue Einstellung ein Stück der "
                        "Handlung, wird die Wiederholung übersprungen und der Roboter wartet)")
    g.add_argument("--static-objects", action="store_true",
                   help="nie bewegte Objekte (zweite Tasse, Maus …) am Clipanfang erkennen und als ruhende Würfel in die "
                        "Szene stellen (wo gegriffen oder abgelegt wird, nur mit Platz für die Finger)")
    g.add_argument("--zustandswechsel", action=argparse.BooleanOptionalAction, default=True,
                   help="Schritte über Schnitte absichern (Standard): trägt die Hand ein Objekt über einen Schnitt und ist "
                        "danach nicht erkannt (oft nur Finger am Bildrand), wird das Objekt selbst in der neuen "
                        "Einstellung gesucht und bis zum Abstellen verfolgt, statt es am Schnitt abzulegen; wiederholt "
                        "die neue Einstellung ein Ablegen, entfällt der doppelte Schritt")
    g.add_argument("--ortswechsel", action=argparse.BooleanOptionalAction, default=True,
                   help="fehlende Schritte ergänzen (Standard): sieht die Objekterkennung ein Objekt erst an der einen, dann an einer "
                        "anderen Stelle ruhen, wird es auch ohne erkannte Hand als getragen verfolgt")
    g.add_argument("--verstehen", choices=["regeln", "netz"], default="netz",
                    help="wer entscheidet, wann gegriffen und abgelegt wird: netz (Standard) = zwei unabhängige Modelle sehen das Video "
                         "an, gelernte Auswertung (docs/README_ausfuehrlich_de.md); regeln = feste Regeln, auch wenn ein Modell fehlt")
    g.add_argument("--relation", choices=["regeln", "netz"], default="netz",
                   help="wer entscheidet, ob auf etwas oder daneben abgelegt wird: netz (Standard) = das Video-Modell mit gelernter Auswertung "
                        "(nur mit --verstehen netz); regeln = Lage der Kästen im Bild")
    g.add_argument("--kamerabewegung", action=argparse.BooleanOptionalAction, default=True,
                   help="Schwenk und Zoom der Kamera herausrechnen (nur mit --verstehen netz); --no-kamerabewegung = aus")
    g.add_argument("--umzuege", action=argparse.BooleanOptionalAction, default=True,
                   help="jeden erkannten Gegenstand einzeln verfolgen: mehrere schnell nacheinander umgestellte Gegenstände werden "
                        "einzelne Schritte (Standard, wirkt nur mit Drehbuch; --no-umzuege schaltet ab)")
    g.add_argument("--bestand", action=argparse.BooleanOptionalAction, default=True,
                   help="laufend prüfen, welche Plätze belegt sind: verschmolzene Schritte teilen "
                        "(nur mit Drehbuch); --no-bestand = aus")
    g.add_argument("--drehbuch", action=argparse.BooleanOptionalAction, default=True,
                   help="ohne vorgegebene Namen (Standard): erst aus dem ganzen Video bestimmen, welcher Gegenstand in welchem Schritt "
                        "gegriffen wird, danach Hand und Objekte suchen; --no-drehbuch = Aufzählung für den ganzen Clip")
    g.add_argument("--oeffnen", action=argparse.BooleanOptionalAction, default=False,
                   help="Loslassen auch am Öffnen der Hand erkennen (Option): bleibt die Hand am abgestellten Objekt, "
                        "zählt, wann sich Daumen und Zeigefinger dort öffnen, nicht erst das Wegbewegen")
    g.add_argument("--objects", default="auto",
                   help="Anzahl bewegter Objekte: auto (Standard; mehrere auch bei einem Prompt, z. B. zwei gleichartige "
                        "Würfel – nur übernommen, wenn mindestens zwei bewegt werden), 1 (genau ein Objekt) oder eine Zahl")
    g.add_argument("--detector-model", default=DEFAULT_MODEL, help=f"YOLOE-Modell (Standard: {DEFAULT_MODEL})")
    g.add_argument("--object-box", help="Startbox des Objekts 'x,y,w,h' in Pixeln des Videos")
    g.add_argument("--object-time", type=float, help="Zeitpunkt [s], zu dem --object-box / die Markierung gilt")
    g = ap.add_argument_group("Kamera & Retargeting")
    g.add_argument("--task", default="pick_place", choices=["pick_place", "stack"])
    g.add_argument("--pitch", default="auto", help="Kameraneigung nach unten [Grad] oder auto (aus dem Bild geschätzt)")
    g.add_argument("--fov", default="auto", help="Bildwinkel entlang der längeren Bildseite [Grad] oder auto")
    g.add_argument("--mirror", action="store_true", help="Video ist gespiegelt (Selfie-Kamera)")
    g.add_argument("--orientation", default="fixed", choices=["fixed", "yaw"], help="Handdrehung übernehmen (yaw)?")
    g.add_argument("--scale", type=float, default=1.0, help="Maßstab Mensch → Roboter")
    g.add_argument("--no-fit", action="store_true", help="nicht automatisch an den Arbeitsraum anpassen")
    g.add_argument("--time-scale", type=float, default=1.0, help=">1 = langsamer ausführen")
    g.add_argument("--grip-threshold", type=float, help="Greifschwelle Daumen-Zeigefinger [cm] (Standard: automatisch)")
    g.add_argument("--grip-pause", type=float, default=0.4, help="Haltezeit an Greifereignissen [s]")
    g.add_argument("--no-contact-fix", action="store_true", help="keine Höhenkorrektur am Ablegepunkt")
    g = ap.add_argument_group("Ausgabe")
    g.add_argument("--preview", action="store_true", help="Video mit eingezeichneter Hand erzeugen")
    g.add_argument("--compare", action="store_true", help="Video und Simulation nebeneinander erzeugen")
    g.add_argument("--camera", default="auto", help="Sim-Kamera für --compare (auto: overhead bei Neigung >= 60°, sonst front)")
    g.add_argument("--play", action="store_true", help="Ergebnis im Viewer abspielen")
    g.add_argument("--speed", type=float, default=1.0, help="Abspielgeschwindigkeit im Viewer")
    args = ap.parse_args()

    if args.synthetic == (args.video is not None):
        ap.error("Entweder eine Videodatei oder --synthetic angeben.")
    opts = PipelineOptions(
        hand=args.hand, start=args.start, end=args.end, stride=args.stride, redetect=args.redetect,
        object=args.object, object_prompt=args.object_prompt, max_objects=args.objects, detector_model=args.detector_model,
        tracker=args.tracker,
        static_objects=args.static_objects,
        replays=not args.no_replays,
        zustandswechsel=args.zustandswechsel,
        ortswechsel=args.ortswechsel,
        oeffnen=args.oeffnen,
        verstehen=args.verstehen,
        drehbuch=args.drehbuch, relation=args.relation, kamerabewegung=args.kamerabewegung, bestand=args.bestand, umzuege=args.umzuege,
        object_box=args.object_box, object_time=args.object_time, task=args.task,
        pitch=None if str(args.pitch).lower() == "auto" else float(args.pitch),
        fov=None if str(args.fov).lower() == "auto" else float(args.fov),
        mirror=args.mirror, orientation=args.orientation, scale=args.scale, fit_workspace=not args.no_fit,
        time_scale=args.time_scale, grip_threshold_cm=args.grip_threshold, grip_pause=args.grip_pause,
        contact_fix=not args.no_contact_fix,
    )  # fmt: skip
    record = (args.camera if args.camera != "auto" else "auto") if args.compare else None
    try:
        if args.synthetic:
            name, video = "synthetic", None
            track, truth = make_synthetic_track(pitch_deg=opts.pitch or 30.0, fov_deg=opts.fov or 66.0, noise_px=2.0,
                                                noise_m=0.003, drop_rate=0.1)  # fmt: skip
            print("Synthetische Handbewegung erzeugt (Greifen bei A, Ablegen bei B, mit Rauschen und Aussetzern).")
            obj = truth["object_track"] if args.object != "none" else None
            if record == "auto":
                record = "overhead" if (opts.pitch or 30.0) >= 60 else "front"
            out = args.out or VIDEO_OUT_DIR / f"{name}.npz"
            result = process_track(track, obj, opts, record_camera=record)
            result.spec = make_spec(result, None, out, opts)
        else:
            if not args.video.exists():
                ap.error(f"Video nicht gefunden: {args.video}")
            name, video = args.video.stem, args.video
            out = args.out or default_out(video)
            print(f"Ausgaben nach {out.parent}")
            result = run_video(video, out, opts, record_camera=record)
    except ValueError as e:
        print(f"FEHLER: {e}")
        return 1
    track, obj, res, cfg, frames = result.track, result.obj, result.retarget, result.cfg, result.frames
    print("\nRetargeting:")
    print(res.format_report())
    traj = res.trajectory
    print(f"\nTrajektorie gespeichert: {traj.save(out)}")
    print(f"Simulation: {result.sim.summary()}")
    if result.spec is not None:
        print(f"\nAufgabe ({out.with_name(out.stem + '_task.json')}):")
        print(as_text(result.spec))

    if args.preview:
        print(f"Vorschau: {write_preview(track, res, out.with_name(f'{out.stem}_preview.mp4'), video, obj)}")
    if frames:
        cmp = write_comparison(track, res, frames, out.with_name(f"{out.stem}_compare.mp4"), video, fps=1 / traj.dt, obj=obj,
                               spec=result.spec)
        print(f"Vergleich: {cmp}")

    if args.play:
        env = TabletopEnv(task=traj.meta.get("task_desc") or cfg.task, render_mode="human", max_steps=None)
        env.speed = args.speed
        env.status_text = f"Quelle={name}"
        env.reset(seed=0, options=traj.meta.get("scene"))
        r = run_trajectory(env, traj, hold_s=1.0)
        print(f"Viewer: {r.summary()}")
        if env.viewer_running:
            print("Viewer bleibt offen – Fenster schließen zum Beenden.")
            while env.viewer_running:
                env.step(traj.actions[-1])
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
