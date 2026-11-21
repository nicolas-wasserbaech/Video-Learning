"""Video → Handbahn → Roboter-Trajektorie (Phase 2).

Erkennt die Hand im Video, rekonstruiert ihre 3D-Bahn, überträgt sie auf den Panda-Greifer,
stellt die Szene nach (Würfel am Greifpunkt, Ziel am Ablegepunkt) und bewertet das Ergebnis in der Simulation.

Beispiele:
  python scripts/video_to_trajectory.py --synthetic --play                  # Vorführung ohne Video
  python scripts/video_to_trajectory.py meinvideo.mp4 --preview --compare   # Kontrollvideos erzeugen
  python scripts/video_to_trajectory.py meinvideo.mp4 --start 2 --end 12 --pitch 35 --play

Tipps für eigene Aufnahmen: Kamera fest (Stativ/angelehnt), gegenüber der Person, schräg von oben auf den Tisch;
Hand gut sichtbar; vor dem Greifen Daumen und Zeigefinger deutlich öffnen; Objekt mit Daumen und Zeigefinger greifen.

Ausgaben (Standard: data/from_video/<name>...):
  <name>.npz            Trajektorie (abspielbar mit scripts/play_trajectory.py)
  <name>_hands.npz      Zwischenergebnis der Handerkennung (Cache; mit --redetect neu berechnen)
  <name>_preview.mp4    Video mit eingezeichneter Hand und Greifzustand (--preview)
  <name>_compare.mp4    Video und Simulation nebeneinander (--compare)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vidlearn.paths import VIDEO_OUT_DIR
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.rollout import run_trajectory, save_video
from vidlearn.video.hands import HandTrack, extract_hand_track
from vidlearn.video.preview import write_comparison, write_preview
from vidlearn.video.retarget import RetargetConfig, retarget
from vidlearn.video.synthetic import make_synthetic_track


def load_or_extract(video: Path, cache: Path, args) -> HandTrack:
    wanted = {"source": str(video), "hand": args.hand, "start": args.start, "end": args.end, "stride": args.stride}
    if cache.exists() and not args.redetect:
        track = HandTrack.load(cache)
        m = track.meta
        same = all(m.get(k) == v for k, v in wanted.items() if k != "hand") and args.hand in ("auto", m.get("hand"))
        if same:
            print(f"Handerkennung aus Cache: {cache}")
            return track
    print(f"Handerkennung in {video} ...")
    track = extract_hand_track(video, hand=args.hand, start=args.start, end=args.end, stride=args.stride)
    track.save(cache)
    return track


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
    g = ap.add_argument_group("Kamera & Retargeting")
    g.add_argument("--task", default="pick_place", choices=["pick_place", "stack"])
    g.add_argument("--pitch", type=float, default=30.0, help="Kameraneigung nach unten [Grad]")
    g.add_argument("--fov", type=float, default=66.0, help="Bildwinkel entlang der längeren Bildseite [Grad]")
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
    g.add_argument("--camera", default="front", help="Sim-Kamera für --compare")
    g.add_argument("--play", action="store_true", help="Ergebnis im Viewer abspielen")
    g.add_argument("--speed", type=float, default=1.0, help="Abspielgeschwindigkeit im Viewer")
    args = ap.parse_args()

    if args.synthetic == (args.video is not None):
        ap.error("Entweder eine Videodatei oder --synthetic angeben.")

    if args.synthetic:
        name = "synthetic"
        video = None
        track, _ = make_synthetic_track(pitch_deg=args.pitch, fov_deg=args.fov, noise_px=2.0, noise_m=0.003, drop_rate=0.1)
        print("Synthetische Handbewegung erzeugt (Greifen bei A, Ablegen bei B, mit Rauschen und Aussetzern).")
    else:
        if not args.video.exists():
            ap.error(f"Video nicht gefunden: {args.video}")
        name = args.video.stem
        video = args.video
    out = args.out or VIDEO_OUT_DIR / f"{name}.npz"
    if video is not None:
        track = load_or_extract(video, out.with_name(f"{out.stem}_hands.npz"), args)

    cfg = RetargetConfig(
        task=args.task, fov_deg=args.fov, pitch_deg=args.pitch, mirror=args.mirror, orientation=args.orientation,
        scale=args.scale, fit_workspace=not args.no_fit, time_scale=args.time_scale,
        grip_threshold=args.grip_threshold / 100 if args.grip_threshold else None, grip_pause=args.grip_pause,
        contact_fix=not args.no_contact_fix,
    )  # fmt: skip
    try:
        res = retarget(track, cfg)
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
    result = run_trajectory(env, traj, hold_s=1.0, record=frames, record_camera=args.camera)
    print(f"Simulation: {result.summary()}")
    env.close()

    if args.preview:
        print(f"Vorschau: {write_preview(track, res, out.with_name(f'{out.stem}_preview.mp4'), video)}")
    if frames:
        cmp = write_comparison(track, res, frames, out.with_name(f"{out.stem}_compare.mp4"), video, fps=1 / traj.dt)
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
