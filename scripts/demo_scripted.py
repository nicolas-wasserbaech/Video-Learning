"""Scripted Expert ausführen: zeigt, dass die Simulation funktioniert, und erzeugt Referenz-Trajektorien.

Beispiele:
  python scripts/demo_scripted.py --task pick_place --episodes 3 --save
  python scripts/demo_scripted.py --task stack --headless --episodes 50
  python scripts/demo_scripted.py --task pick_place --episodes 20 --headless --save --with-images

Gespeichert wird je Episode data/demos/<task>_<seed>.npz (Format siehe vidlearn/sim/trajectory.py).
Mit --with-images enthält die Datei zusätzlich Kamerabilder und Zustände je Schritt
(Trainingsdaten für spätere Inverse-Dynamics-/Latent-Action-Decoder).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from vidlearn.paths import DEMO_DIR
from vidlearn.sim import scripted
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.rollout import run_trajectory, save_video
from vidlearn.sim.tasks import TASKS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="pick_place", choices=list(TASKS))
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0, help="Seed der ersten Episode (danach +1)")
    ap.add_argument("--headless", action="store_true", help="ohne Viewer (schnell)")
    ap.add_argument("--speed", type=float, default=1.0, help="Abspielgeschwindigkeit im Viewer")
    ap.add_argument("--save", action="store_true", help="Trajektorien speichern")
    ap.add_argument("--out", type=Path, default=DEMO_DIR)
    ap.add_argument("--with-images", action="store_true", help="Kamerabilder + Zustände mitspeichern")
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--record", type=Path, help="alle Episoden als MP4 aufnehmen")
    ap.add_argument("--camera", default="front", help="Kamera für --record (front, side, top, wrist)")
    args = ap.parse_args()

    env = TabletopEnv(
        task=args.task,
        render_mode=None if args.headless else "human",
        max_steps=None,
        image_obs=args.with_images,
        image_size=(args.image_size, args.image_size),
    )
    env.speed = args.speed
    frames: list | None = [] if args.record else None
    successes = []
    for i in range(args.episodes):
        seed = args.seed + i
        env.status_text = f"Episode={i + 1}/{args.episodes}\nSeed={seed}"
        env.reset(seed=seed)
        traj = scripted.plan(env, {"seed": seed})
        obs_log: list | None = [] if args.with_images else None
        result = run_trajectory(env, traj, hold_s=1.0, record=frames, record_camera=args.camera, collect_obs=obs_log)
        successes.append(result.success)
        print(f"[{args.task} seed {seed}] {result.summary()}")
        if result.aborted:
            break
        if args.save:
            if obs_log:
                traj.extras = {f"obs_{k}": np.stack([o[k] for o in obs_log]) for k in obs_log[0]}
            traj.meta["success"] = result.success
            path = traj.save(args.out / f"{args.task}_{seed:03d}.npz")
            print(f"    gespeichert: {path}")

    if successes:
        print(f"\nErfolgsquote: {np.mean(successes) * 100:.0f} % ({sum(successes)}/{len(successes)})")
    if frames:
        print(f"Video: {save_video(frames, args.record, fps=env.metadata['render_fps'])}")
    env.close()


if __name__ == "__main__":
    main()
