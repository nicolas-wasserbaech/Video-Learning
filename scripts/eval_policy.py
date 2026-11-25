"""Policy (oder Vergleichs-Agent) im geschlossenen Regelkreis auf ungesehenen Szenen auswerten.

Beispiele:
  python scripts/eval_policy.py --policy data/policies/pick_place_video.pt
  python scripts/eval_policy.py --policy data/policies/pick_place_video.pt --perturb push --perturb obs_noise
  python scripts/eval_policy.py --policy data/policies/pick_place_video.pt --render human --n 5   # zuschauen
  python scripts/eval_policy.py --policy data/policies/pick_place_video.pt --record data/policy.mp4 --n 3
  python scripts/eval_policy.py --agent transfer:Video_1 --perturb push    # umgerechnete Videobahn, offen
  python scripts/eval_policy.py --agent scripted --task stack              # programmierter Experte

Störungen: none | obs_noise (Objektposen ±5 mm) | push (Objekt vor dem Greifen 3–5 cm versetzt) |
start_noise (Gelenkstartpose verrauscht). Test-Seeds ab 10000 (getrennt von den Seeds der Datenerzeugung).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vidlearn.learn.datagen import find_video_sources
from vidlearn.learn.evaluate import MAX_STEPS, PERTURBATIONS, TEST_SEED0, evaluate, make_agent, run_episode
from vidlearn.paths import VIDEO_OUT_DIR
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.rollout import save_video
from vidlearn.task.grounding import ground


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path, help="trainierte Policy (.pt)")
    ap.add_argument("--agent", help="statt Policy: transfer:<Video> | replay:<Video> | scripted")
    ap.add_argument("--task", help="Aufgabe (Standard: aus der Policy bzw. pick_place)")
    ap.add_argument("--n", type=int, default=100, help="Anzahl Szenen")
    ap.add_argument("--seed0", type=int, default=TEST_SEED0)
    ap.add_argument("--perturb", action="append", choices=PERTURBATIONS, help="Störung(en), Standard: none")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--render", choices=["human"], help="im MuJoCo-Viewer zuschauen (nacheinander)")
    ap.add_argument("--record", type=Path, help="Episoden nacheinander als Video speichern (.mp4)")
    ap.add_argument("--camera", default="front", help="Kamera für --record")
    ap.add_argument("--temp", type=float, help="Rausch-Temperatur des flow-Kopfs (Standard: aus der Policy)")
    args = ap.parse_args()

    if args.policy:
        from vidlearn.learn.policy import Policy

        pol = Policy.load(args.policy)
        spec, grounding, name = {"kind": "bc", "path": str(args.policy), "flow_temp": args.temp}, pol.grounding, args.policy.stem
        task = args.task or pol.grounding.task
    elif args.agent:
        kind, _, video = args.agent.partition(":")
        task = args.task or "pick_place"
        grounding = ground(None, task)
        spec, name = {"kind": kind}, args.agent
        if kind in ("transfer", "replay"):
            found = find_video_sources(VIDEO_OUT_DIR, [video])
            if not found:
                ap.error(f"Videobahn '{video}' nicht gefunden in {VIDEO_OUT_DIR}")
            spec["source"] = [found[0][0], str(found[0][1])]
    else:
        ap.error("--policy oder --agent angeben")
    perturbs = args.perturb or ["none"]

    if args.render or args.record:
        env = TabletopEnv(task=task, control_mode="ee_abs", render_mode=args.render, max_steps=None)
        agent = make_agent(spec, grounding, env.task.scene.cubes)
        frames: list | None = [] if args.record else None
        for p in perturbs:
            for i in range(args.n):
                env.status_text = f"Agent={name}\nStoerung={p}\nSeed={args.seed0 + i}"
                r = run_episode(env, agent, grounding, args.seed0 + i, p, args.max_steps, frames, args.camera)
                print(f"  Seed {r['seed']} ({p}): {'Erfolg' if r['success'] else 'gescheitert'} nach {r['steps']} Schritten")
                if args.render and not env.viewer_running:
                    break
        if frames:
            print(f"Video: {save_video(frames, args.record, fps=1 / env.dt)}")
        env.close()
        return 0

    print(f"Auswertung '{name}' auf Aufgabe {task}, {args.n} ungesehene Szenen ab Seed {args.seed0}:")
    for p in perturbs:
        r = evaluate(name, spec, task, grounding, args.n, p, args.seed0, args.workers, args.max_steps)
        print("  " + r.line())
    return 0


if __name__ == "__main__":
    sys.exit(main())
