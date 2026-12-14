"""Zielkonditionierte Policy auf einem Demo-Datensatz trainieren (Behavior Cloning mit Aktions-Chunks).

Beispiele:
  python scripts/train_policy.py --data data/datasets/pick_place_video
  python scripts/train_policy.py --data data/datasets/pick_place_video --sources Video_1 --sources Video_2
  python scripts/train_policy.py --data data/datasets/pick_place_scripted --steps 20000 --out data/policies/experte.pt
  python scripts/train_policy.py --data data/datasets/pick_place_video --head l1      # Regression statt Flow Matching

Policy-Köpfe: flow (Standard) = Flow Matching – erzeugt einen der gezeigten Bewegungsstile, stabil auch bei vielen
verschiedenen Videos und beim präzisen Stapeln; l1 = Regression – mittelt verschiedene Stile.

Danach auswerten mit scripts/eval_policy.py --policy <datei>.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vidlearn.learn.dataset import load_dataset
from vidlearn.learn.policy import HEADS, PolicyConfig, train_policy
from vidlearn.paths import DATA_DIR


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="Datensatz-Ordner (scripts/build_dataset.py)")
    ap.add_argument("--out", type=Path, help="Ausgabedatei (Standard: data/policies/<datensatz>.pt)")
    ap.add_argument("--sources", action="append", default=[], help="nur Episoden dieser Quellen")
    ap.add_argument("--max-episodes", type=int, help="höchstens so viele Episoden (zufällig gewählt)")
    d = PolicyConfig()
    ap.add_argument("--head", choices=HEADS, default=d.head, help="Policy-Kopf (Standard: flow)")
    ap.add_argument("--flow-steps", type=int, default=d.flow_steps, help="Integrationsschritte beim Erzeugen (flow)")
    ap.add_argument("--temp", type=float, default=d.flow_temp,
                    help="Rausch-Temperatur beim Erzeugen (flow; 1 = volle Streuung, 0 = deterministisch)")
    ap.add_argument("--steps", type=int, default=d.steps, help="Gradientenschritte")
    ap.add_argument("--batch", type=int, default=d.batch)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--horizon", type=int, default=d.horizon, help="vorhergesagte Schritte je Chunk")
    ap.add_argument("--exec", dest="exec_steps", type=int, default=d.exec_steps, help="davon ausgeführte Schritte")
    ap.add_argument("--hidden", type=int, default=d.hidden)
    ap.add_argument("--layers", type=int, default=d.layers)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--features", type=int, choices=(1, 2), default=d.features,
                    help="Merkmalsversion (1 = Objekte als Mittelpunkte, 2 = nächste Oberfläche + Ausdehnung)")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    args = ap.parse_args()

    data = load_dataset(args.data)
    if args.sources or args.max_episodes:
        data = data.subset(args.sources or None, args.max_episodes, args.seed)
    print(f"Datensatz {args.data.name}: {len(data.episodes)} Episoden, {len(data)} Schritte, Quellen: {', '.join(data.sources)}")
    cfg = PolicyConfig(horizon=args.horizon, exec_steps=args.exec_steps, head=args.head, hidden=args.hidden,
                       layers=args.layers, steps=args.steps, batch=args.batch, lr=args.lr, flow_steps=args.flow_steps,
                       flow_temp=args.temp, seed=args.seed, features=args.features)  # fmt: skip
    pol, _ = train_policy(data, cfg, args.device)
    out = args.out or DATA_DIR / "policies" / f"{args.data.name}.pt"
    print(f"Policy gespeichert: {pol.save(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
