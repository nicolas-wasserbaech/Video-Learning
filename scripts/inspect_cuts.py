"""Kontrollbilder für Schnitte: je Schnitt die letzten Bilder davor und die ersten danach (Zeitstempel, Kameragruppe),
dazu die Tragephasen um den Schnitt – um zeitverzögerte Schnitte (die neue Einstellung wiederholt ein Stück der
Handlung aus einer anderen Perspektive) von zeitlich durchgehenden zu unterscheiden.

    python scripts/inspect_cuts.py --dir data/from_video_setb --videos Test_Videos_2 [--only TT2 --only T22_cutted]

Liest die Zwischenergebnisse eines Auswertelaufs (<name>_camera.json, <name>_hands.npz, <name>_carries.pkl) und
schreibt data/eval/cuts_<stamp>/<name>_<Schnittzeit>.jpg und eine Übersicht cuts.md.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_videos import find_video  # noqa: E402

from vidlearn.paths import DATA_DIR  # noqa: E402

OFFSETS = (-4.0, -3.0, -2.0, -1.0, -0.1, 0.05, 1.0, 2.0, 3.0, 4.0)  # Bildzeiten relativ zum Schnitt [s]


def sheet(video: Path, t_cut: float, groups: tuple[int, int], title: str, width: int = 320) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tiles = []
    for off in OFFSETS:
        t = t_cut + off
        f = int(round(t * fps))
        img = None
        if 0 <= f < n:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            img = img if ok else None
        if img is None:
            img = np.zeros((int(width * 9 / 16), width, 3), np.uint8)
        img = cv2.resize(img, (width, int(width * img.shape[0] / img.shape[1])))
        g = groups[0] if off < 0 else groups[1]
        col = (80, 80, 255) if off < 0 else (80, 255, 80)
        cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(img, f"{t:5.2f}s ({off:+.1f}) K{g + 1}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        tiles.append(img)
    cap.release()
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    half = len(tiles) // 2
    grid = np.vstack([np.hstack(tiles[:half]), np.hstack(tiles[half:])])
    head = np.zeros((28, grid.shape[1], 3), np.uint8)
    cv2.putText(head, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return np.vstack([head, grid])


def carries_text(folder: Path, name: str, k: int) -> str:
    """Tragephasen der Einstellungen vor und nach Schnitt k (Greifen → Ablegen, ? = am Schnitt offen)."""
    f = folder / f"{name}_carries.pkl"
    if not f.exists():
        return ""
    cs = pickle.load(open(f, "rb"))["carries"]  # eigene Zwischenergebnisse dieses Projekts
    out = []
    for c in cs:
        if c.shot in (k - 1, k):
            g = "?" if c.t_grasp is None else f"{c.t_grasp:.2f}"
            r = "?" if c.t_release is None else f"{c.t_release:.2f}"
            out.append(f"E{c.shot + 1} {g}→{r}")
    return ", ".join(out)


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True, help="Ausgabeordner eines Auswertelaufs (Zwischenergebnisse)")
    ap.add_argument("--videos", type=Path, required=True, help="Ordner mit den Videos")
    ap.add_argument("--only", action="append", default=[], metavar="VIDEO")
    ap.add_argument("--out", type=Path, default=None, help="Zielordner (Standard: data/eval/cuts_<Zeitstempel>)")
    args = ap.parse_args()

    out = args.out or DATA_DIR / "eval" / f"cuts_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Schnitte – Kontrollbilder", "", "| Video | Schnitt | Kameras | Tragephasen | Bild |", "|---|---|---|---|---|"]
    for cam_file in sorted(args.dir.glob("*_camera.json")):
        name = cam_file.name[: -len("_camera.json")]
        if args.only and name not in args.only:
            continue
        cam = json.loads(cam_file.read_text(encoding="utf-8"))
        shots, groups = cam.get("shots") or [], cam.get("groups") or []
        hands = args.dir / f"{name}_hands.npz"
        video = find_video(args.videos, name)
        if len(shots) < 2 or not hands.exists() or video is None:
            continue
        t = np.load(hands)["t"]
        for k in range(1, len(shots)):
            t_cut = float(t[shots[k][0]])
            g = (int(groups[k - 1]), int(groups[k])) if len(groups) == len(shots) else (k - 1, k)
            title = f"{name}  Schnitt bei {t_cut:.2f} s  Kamera {g[0] + 1} -> {g[1] + 1}"
            img = sheet(video, t_cut, g, title)
            if img is None:
                continue
            fn = f"{name}_{t_cut:05.2f}.jpg".replace(".", "_", 1)
            cv2.imwrite(str(out / fn), img)
            lines.append(f"| {name} | {t_cut:.2f} s | {g[0] + 1} → {g[1] + 1} | {carries_text(args.dir, name, k)} | {fn} |")
            print(f"  {name:28s} {t_cut:6.2f} s  Kamera {g[0] + 1} -> {g[1] + 1}  -> {fn}")
    (out / "cuts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Übersicht: {out / 'cuts.md'}")


if __name__ == "__main__":
    main()
