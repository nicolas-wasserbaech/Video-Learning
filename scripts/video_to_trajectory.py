"""Video → Handbahn → Roboter-Trajektorie (Phase 2).

Erkennt Hand und Objekt im Video, rekonstruiert die 3D-Handbahn, erkennt Greifen/Loslassen an der Objektbewegung,
überträgt die Bahn auf den Panda-Greifer, stellt die Szene nach (Würfel am Greifpunkt, Ziel am Ablegepunkt) und
bewertet das Ergebnis in der Simulation.

Beispiele:
  python scripts/video_to_trajectory.py --synthetic --play                          # Vorführung ohne Video
  python scripts/video_to_trajectory.py meinvideo.mp4 --preview --compare         # Kamera wird automatisch geschätzt
  python scripts/video_to_trajectory.py meinvideo.mp4 --pitch 90                     # Neigung von Hand vorgeben
  python scripts/video_to_trajectory.py meinvideo.mp4 --object-prompt "rubik's cube"  # Objekt per Text-Prompt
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

Ausgaben (Standard: data/from_video/<name>...):
  <name>.npz            Trajektorie (abspielbar mit scripts/play_trajectory.py)
  <name>_hands.npz      Zwischenergebnis der Handerkennung (Cache; mit --redetect neu berechnen)
  <name>_detections.npz Objekterkennung auf allen Frames (Cache)
  <name>_object.npz     Zwischenergebnis der Objektverfolgung (Cache; wird bei anderem Prompt/Modus neu berechnet)
  <name>_camera.json    geschätzte Kamerageometrie (Cache)
  <name>_preview.mp4    Video mit eingezeichneter Hand, Objekt und Greifzustand (--preview)
  <name>_compare.mp4    Video und Simulation nebeneinander (--compare)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vidlearn.paths import VIDEO_OUT_DIR
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.rollout import run_trajectory
from vidlearn.video.camera import CameraEstimate, GeometryEstimator, estimate_camera, geometry_available
from vidlearn.video.detector import DEFAULT_MODEL, DEFAULT_PROMPT, OpenVocabDetector, detector_available
from vidlearn.video.hands import HandTrack, extract_hand_track, video_info
from vidlearn.video.interaction import grip_from_object, grip_from_states
from vidlearn.video.object_states import FrameDetections, detect_all, refine_events, track_object_states_shots
from vidlearn.video.shots import detect_shots, shot_ranges
from vidlearn.video.objects import ObjectTrack, find_moved_object, select_object_interactive, track_object
from vidlearn.video.preview import write_comparison, write_preview
from vidlearn.video.retarget import RetargetConfig, retarget
from vidlearn.video.synthetic import make_synthetic_track


def _same_range(meta: dict, args) -> bool:
    return meta.get("start") == args.start and meta.get("end") == args.end and meta.get("stride") == args.stride


def load_or_extract(video: Path, cache: Path, args) -> HandTrack:
    if cache.exists() and not args.redetect:
        track = HandTrack.load(cache)
        m = track.meta
        same_src = Path(m.get("source", "")).resolve() == video.resolve()
        if same_src and _same_range(m, args) and args.hand in ("auto", m.get("hand")):
            print(f"Handerkennung aus Cache: {cache}")
            return track
    print(f"Handerkennung in {video} ...")
    track = extract_hand_track(video, hand=args.hand, start=args.start, end=args.end, stride=args.stride)
    track.save(cache)
    return track


def _make_detector(args):
    """YOLOE-Detektor mit den Prompts aus --object-prompt, oder None (nicht installiert / nicht gewünscht)."""
    if args.object in ("change", "none") or not detector_available():
        if args.object == "prompt":
            raise SystemExit("--object prompt braucht Ultralytics: powershell -ExecutionPolicy Bypass -File setup.ps1")
        return None
    det = OpenVocabDetector(model=args.detector_model)
    det.set_prompts(args.object_prompt.split(","))
    print(f"Objekterkennung: {args.detector_model} auf {det.device}, Prompt {det.prompts}")
    return det


def load_or_detect(video: Path, det, cache: Path, args) -> FrameDetections:
    """Objekterkennung auf allen Frames (zwischengespeichert; neu bei anderem Prompt/Modell/Ausschnitt)."""
    if cache.exists() and not args.redetect:
        dets = FrameDetections.load(cache)
        m = dets.meta
        if _same_range(m, args) and m.get("prompts") == det.prompts and m.get("model") == det.model_name:
            print(f"Objekterkennung aus Cache: {cache}")
            return dets
    print("Objekterkennung auf allen Frames ...")
    dets = detect_all(video, det, start=args.start, end=args.end, stride=args.stride)
    dets.save(cache)
    return dets


def load_or_track_object(video: Path, track: HandTrack, out: Path, args, ranges=None) -> ObjectTrack | None:
    """Objekt bestimmen und verfolgen; Ergebnis zwischenspeichern.

    Mit Detektor: Erkennung auf allen Frames → Zustandsfolge (ruht / in der Hand) per Viterbi mit physikalischen
    Regeln → Zeitpunkte lokal verfeinern. Ohne Detektor bzw. ohne Treffer: Veränderungserkennung + CSRT."""
    cache = out.with_name(f"{out.stem}_object.npz")
    # "version" ändern, wenn sich die Verfolgung grundlegend ändert – alte Caches werden dann neu berechnet
    wanted = {"object": args.object, "prompt": args.object_prompt, "model": args.detector_model, "version": 3,
              "shots": [list(r) for r in (ranges or [(0, len(track))])]}
    manual = bool(args.object_box) or args.object == "mark"
    if not manual and cache.exists() and not args.redetect:
        obj = ObjectTrack.load(cache)
        if _same_range(obj.meta, args) and len(obj) == len(track) and all(obj.meta.get(k) == v for k, v in wanted.items()):
            print(f"Objektverfolgung aus Cache: {cache} ({obj.meta.get('method')})")
            return obj

    det = _make_detector(args)
    t_ref = args.object_time if args.object_time is not None else args.start
    found, method = None, None
    if args.object_box:
        found, method = (tuple(float(v) for v in args.object_box.split(",")), t_ref), "vorgegeben"
    elif args.object == "mark":
        found, method = select_object_interactive(video, t_ref), "markiert"
        if found is None:
            print("Keine Markierung – Objektverfolgung übersprungen.")
            return None

    if det is not None:
        dets = load_or_detect(video, det, out.with_name(f"{out.stem}_detections.npz"), args)
        width, height, fps, _ = video_info(video)
        res = track_object_states_shots(dets, track, (width, height), fps, ranges or [(0, len(track))],
                                        start_box=found[0] if found else None)  # fmt: skip
        if res is not None:
            refine_events(video, res, dets)
            obj = res.track
            obj.meta.update(wanted, method="Zustände" + (f", {method}" if method else ""))
            p0 = res.places[res.start_place]
            print(f"Objekt: Startort {[round(v) for v in p0.box]}, {len(res.places)} Orte erkannt")
            for kind, te, k in res.events:
                print(f"  {kind:9s} bei {te:5.2f} s  (Ort {[round(v) for v in res.places[k].center]})")
            obj.save(cache)
            return obj
        print("  Kein greifbares Objekt in Handnähe erkannt – Rückfall auf Veränderungserkennung.")

    if found is None and args.object in ("auto", "change"):
        print("Suche das bewegte Objekt über Veränderungserkennung ...")
        res = find_moved_object(video, track)
        if res is not None:
            found, method = res[:2], "change"
    if found is None:
        print("Kein Objekt gefunden – mit --object mark von Hand markieren oder --object-prompt anpassen.")
        return None
    box, t_init = found
    print(f"Objekt ({method}): Box {[round(v) for v in box]} bei t = {t_init:.2f} s")
    obj = track_object(video, box, t_init, start=args.start, end=args.end, stride=args.stride)
    obj.meta.update(wanted, method=method)
    obj.save(cache)
    return obj


def load_or_estimate_cameras(video: Path, track: HandTrack, obj, out: Path, args, ranges) -> list[CameraEstimate | None]:
    """Kamerageometrie (Neigung, Rollen, Bildwinkel) je Einstellung automatisch schätzen; Cache <name>_camera.json."""
    cache = out.with_name(f"{out.stem}_camera.json")
    key = {"object_cache": obj_signature(obj), "shots": [list(r) for r in ranges]}
    if cache.exists() and not args.redetect:
        data = json.loads(cache.read_text(encoding="utf-8"))
        if all(data.get(k) == v for k, v in key.items()):
            print(f"Kamerageometrie aus Cache: {cache}")
            return [CameraEstimate(**c) if c else None for c in data["cameras"]]
    if not geometry_available():
        print("WARNUNG: Kamerageometrie-Schätzung nicht installiert (MoGe) – Neigung 30° angenommen, mit --pitch angeben.")
        return [None] * len(ranges)
    print(f"Schätze Kamerageometrie (MoGe-2) für {len(ranges)} Einstellung(en) ...")
    est = GeometryEstimator()
    cams = []
    for i, r in enumerate(ranges):
        if track.valid[r[0] : r[1]].sum() < 3:  # z. B. schwarzer Vorspann, Zwischenschnitt ohne Hand
            print(f"  Einstellung {i + 1} ({track.t[r[0]]:.1f}–{track.t[r[1] - 1]:.1f} s): keine Hand – übersprungen")
            cams.append(None)
            continue
        cam = estimate_camera(video, track, obj, est, frame_range=r)
        if cam is None:
            print(f"  Einstellung {i + 1}: keine geeigneten Bilder – Neigung 30° angenommen (mit --pitch angeben).")
        else:
            print(f"  Einstellung {i + 1} ({track.t[r[0]]:.1f}–{track.t[r[1] - 1]:.1f} s): Neigung {cam.pitch_deg:.1f}°, "
                  f"Rollen {cam.roll_deg:.1f}°, Bildwinkel {cam.fov_deg:.1f}° ({cam.inlier_ratio * 100:.0f} % Ebenenpunkte)")  # fmt: skip
        cams.append(cam)
    cache.write_text(json.dumps({**key, "cameras": [c.to_dict() if c else None for c in cams]}, indent=1), encoding="utf-8")
    return cams


def obj_signature(obj) -> list | None:
    """Kennung der Objektverfolgung, von der die Kameraschätzung abhängt (Ruhezeiten/Boxen)."""
    if obj is None:
        return None
    return [len(obj), round(float(obj.t[0]), 3), round(float(obj.t[-1]), 3), str(obj.meta.get("method")),
            [round(float(v), 1) for v in obj.boxes[0]]]  # fmt: skip


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path, nargs="?", help="Videodatei (mp4, mov, ...)")
    ap.add_argument("--synthetic", action="store_true", help="synthetische Handbewegung statt Video")
    ap.add_argument("--out", type=Path, help="Ausgabedatei (.npz)")
    g = ap.add_argument_group("Handerkennung")
    g.add_argument("--hand", default="auto", choices=["auto", "left", "right"], help="auto = Hand mit der meisten Bewegung")
    g.add_argument("--start", type=float, default=0.0, help="Startzeit im Video [s]")
    g.add_argument("--end", type=float, help="Endzeit im Video [s]")
    g.add_argument("--stride", type=int, default=1, help="nur jeden n-ten Frame analysieren")
    g.add_argument("--redetect", action="store_true", help="Cache ignorieren")
    g = ap.add_argument_group("Objekt & Greiferkennung")
    g.add_argument("--object", default="auto", choices=["auto", "prompt", "change", "mark", "none"], help="siehe oben")
    g.add_argument("--object-prompt", default=DEFAULT_PROMPT, help=f"Objektbegriff(e), englisch, kommagetrennt (Standard: {DEFAULT_PROMPT})")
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
    pitch = None if str(args.pitch).lower() == "auto" else float(args.pitch)
    fov = None if str(args.fov).lower() == "auto" else float(args.fov)
    camera = None

    obj = None
    ranges = None
    if args.synthetic:
        name = "synthetic"
        video = None
        track, truth = make_synthetic_track(pitch_deg=pitch or 30.0, fov_deg=fov or 66.0, noise_px=2.0, noise_m=0.003, drop_rate=0.1)
        if args.object != "none":
            obj = truth["object_track"]
        print("Synthetische Handbewegung erzeugt (Greifen bei A, Ablegen bei B, mit Rauschen und Aussetzern).")
    else:
        if not args.video.exists():
            ap.error(f"Video nicht gefunden: {args.video}")
        name = args.video.stem
        video = args.video
    out = args.out or VIDEO_OUT_DIR / f"{name}.npz"
    if video is not None:
        track = load_or_extract(video, out.with_name(f"{out.stem}_hands.npz"), args)
        shots = detect_shots(video, args.start, args.end)
        ranges = shot_ranges(shots, track.t)
        if len(ranges) > 1:
            print(f"{len(ranges)} Einstellungen (Schnitte bei " + ", ".join(f"{track.t[a]:.1f} s" for a, _ in ranges[1:]) + ")")
        if args.object != "none" or args.object_box:
            obj = load_or_track_object(video, track, out, args, ranges)

    cameras = None
    if video is not None and pitch is None:
        cameras = load_or_estimate_cameras(video, track, obj, out, args, ranges)
        camera = next((c for c in cameras if c is not None), None)

    closed, source = None, "Daumen-Zeigefinger-Abstand"
    if obj is not None:
        grip = grip_from_states(obj) if obj.state is not None else grip_from_object(track, obj)
        if grip.segments:
            closed, source = grip.closed, f"Objektbewegung ({obj.meta.get('method', '?')})"
            phases = ", ".join(f"{a:.1f}-{b:.1f} s" for a, b, _ in grip.segments)
            print(f"Objekt getragen: {phases}")
        else:
            print("Objekt verfolgt, aber keine Tragebewegung erkannt – Greifen über Daumen-Zeigefinger-Abstand.")

    cfg = RetargetConfig(
        task=args.task, fov_deg=fov or (camera.fov_deg if camera else 66.0),
        pitch_deg=pitch if pitch is not None else (camera.pitch_deg if camera else 30.0),
        mirror=args.mirror, orientation=args.orientation,
        scale=args.scale, fit_workspace=not args.no_fit, time_scale=args.time_scale,
        grip_threshold=args.grip_threshold / 100 if args.grip_threshold else None, grip_pause=args.grip_pause,
        contact_fix=not args.no_contact_fix,
    )  # fmt: skip
    try:
        res = retarget(track, cfg, closed_override=closed, grip_source=source, camera=camera,
                       shots=ranges if video is not None else None, cameras=cameras)  # fmt: skip
    except ValueError as e:
        print(f"FEHLER: {e}")
        return 1
    print("\nRetargeting:")
    print(res.format_report())
    traj = res.trajectory
    print(f"\nTrajektorie gespeichert: {traj.save(out)}")

    # --- Bewertung in der Simulation (headless)
    env = TabletopEnv(task=cfg.task, render_mode=None, max_steps=None)
    env.reset(seed=0, options=traj.meta.get("scene"))
    frames: list | None = [] if args.compare else None
    sim_cam = args.camera if args.camera != "auto" else ("overhead" if cfg.pitch_deg >= 60 else "front")
    result = run_trajectory(env, traj, hold_s=1.0, record=frames, record_camera=sim_cam)
    print(f"Simulation: {result.summary()}")
    env.close()

    if args.preview:
        print(f"Vorschau: {write_preview(track, res, out.with_name(f'{out.stem}_preview.mp4'), video, obj)}")
    if frames:
        cmp = write_comparison(track, res, frames, out.with_name(f"{out.stem}_compare.mp4"), video, fps=1 / traj.dt, obj=obj)
        print(f"Vergleich: {cmp}")

    if args.play:
        env = TabletopEnv(task=cfg.task, render_mode="human", max_steps=None)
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
