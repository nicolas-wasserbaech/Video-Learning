"""Trajektorie (.npz) in der Simulation abspielen und bewerten.

Grün = Soll-Bahn des TCP, Orange = tatsächlich gefahrene Bahn. Ausgabe: Erfolg, Tracking-Fehler, Dauer.

Beispiele:
  python scripts/play_trajectory.py data/demos/pick_place_000.npz
  python scripts/play_trajectory.py data/demos/pick_place_000.npz --speed 0.5
  python scripts/play_trajectory.py data/demos/pick_place_000.npz --seed 7          # andere Szene → Gegenprobe
  python scripts/play_trajectory.py data/demos/pick_place_000.npz --headless --episodes 20
  python scripts/play_trajectory.py data/demos/pick_place_000.npz --headless --record out.mp4

Aufgabe und Szene (Seed bzw. meta["scene"] bei Trajektorien aus Videos) werden aus den Metadaten übernommen.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.rollout import run_trajectory, save_video
from vidlearn.sim.tasks import TASKS
from vidlearn.sim.trajectory import Trajectory


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--task", choices=list(TASKS), help="Standard: aus Metadaten")
    ap.add_argument("--seed", type=int, help="Szenen-Seed (Standard: aus Metadaten)")
    ap.add_argument("--episodes", type=int, default=1, help="mehrere Seeds ab --seed durchspielen")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--hold", type=float, default=1.0, help="Sekunden nach Trajektorienende weitersimulieren")
    ap.add_argument("--record", type=Path, help="MP4 aufnehmen")
    ap.add_argument("--camera", default="front", help="Kamera für --record (front, side, top, wrist)")
    ap.add_argument("--close", action="store_true", help="Viewer nach dem Abspielen sofort schließen")
    ap.add_argument("--random-scene", action="store_true", help="gespeicherte Szene (meta['scene']) ignorieren")
    args = ap.parse_args()

    traj = Trajectory.load(args.path)
    task = args.task or traj.meta.get("task", "pick_place")
    seed0 = args.seed if args.seed is not None else int(traj.meta.get("seed", 0))
    sys.stdout.reconfigure(errors="replace")
    short_meta = {k: traj.meta[k] for k in ("task", "source", "seed", "success") if k in traj.meta}
    print(f"Trajektorie: {args.path} | Modus {traj.control_mode} | {len(traj)} Schritte à {traj.dt:.3f} s | {short_meta}")

    env = TabletopEnv(task=task, control_mode=traj.control_mode, render_mode=None if args.headless else "human", max_steps=None)
    env.speed = args.speed
    frames: list | None = [] if args.record else None
    results = []
    scene = None if args.random_scene else traj.meta.get("scene")
    if scene:
        print("Szene aus der Datei (z. B. aus dem Video nachgestellt) wird verwendet.")
    for i in range(args.episodes):
        seed = seed0 + i
        env.status_text = f"Datei={args.path.name}\nSeed={seed}"
        env.reset(seed=seed, options=scene)
        r = run_trajectory(env, traj, hold_s=args.hold, record=frames, record_camera=args.camera)
        results.append(r)
        print(f"[{task} seed {seed}] {r.summary()}")
        if r.aborted:
            break

    if len(results) > 1:
        rate = np.mean([r.success for r in results])
        print(f"\nErfolgsquote über {len(results)} Szenen: {rate * 100:.0f} %")
    if frames:
        print(f"Video: {save_video(frames, args.record, fps=env.metadata['render_fps'])}")

    if not args.headless and not args.close and env.viewer_running:
        print("Abspielen beendet – Viewer bleibt offen (Fenster schließen zum Beenden).")
        hold = traj.actions[-1] if traj.control_mode != "ee_delta" else np.r_[np.zeros(6), traj.actions[-1, -1]]
        while env.viewer_running:
            env.step(hold)
    env.close()


if __name__ == "__main__":
    main()
