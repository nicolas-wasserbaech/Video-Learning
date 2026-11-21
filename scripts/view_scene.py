"""Szene interaktiv im MuJoCo-Viewer öffnen. Der Roboter hält die Home-Pose.

Aufruf:  python scripts/view_scene.py --task pick_place

Bedienung im Viewer:
  Maus links ziehen      Kamera drehen        Maus rechts ziehen   Kamera verschieben
  Mausrad                Zoom                 Doppelklick          Objekt auswählen
  Strg + rechts ziehen   ausgewähltes Objekt schieben (Kraft anwenden)
  Leertaste              Pause                N                    neue zufällige Szene
  Tab / Shift+Tab        Bedienfelder links/rechts ein-/ausblenden
"""

from __future__ import annotations

import argparse
import queue

import numpy as np

from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.scene import HOME_QPOS
from vidlearn.sim.tasks import TASKS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="pick_place", choices=list(TASKS))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    env = TabletopEnv(task=args.task, control_mode="joint_pos", render_mode="human", max_steps=None)
    seed = args.seed
    env.status_text = f"Seed={seed}"
    env.reset(seed=seed)
    print("Viewer geöffnet – Fenster schließen zum Beenden. Leertaste = Pause, N = neue Szene.")
    hold = np.append(HOME_QPOS, 0.0)
    while env.viewer_running:
        try:
            key = env.key_queue.get_nowait()
        except queue.Empty:
            key = None
        if key == ord("N"):
            seed += 1
            env.status_text = f"Seed={seed}"
            env.reset(seed=seed)
        env.step(hold)
    env.close()


if __name__ == "__main__":
    main()
