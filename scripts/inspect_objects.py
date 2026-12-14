"""Tragephasen einer Auswertung gegen die Annotation prüfen: Wurde jedes annotierte Greifen von einer erkannten
Tragephase getroffen, und gibt es erkannte Tragephasen, die keiner Annotation entsprechen?

Liest die TaskSpecs (<name>_task.json) eines Ausgabeordners – also das, was die Pipeline tatsächlich weitergibt – und
vergleicht ihre Schritte mit der Annotation. Rechnet nichts neu (vorher evaluate_videos.py laufen lassen).

Beispiele:
  python scripts/inspect_objects.py                                                     # Trainingsclips, data/from_video
  python scripts/inspect_objects.py --annotations Test_Videos\\Test_Annotations.xml --dir data\\from_video_test
  python scripts/inspect_objects.py --annotations Test_Videos_2\\Test_Annotations_2.xml --dir data\\from_video_setb --png
  python scripts/inspect_objects.py --carries --dir data\\from_video     # Tragephasen neu bestimmen (greifzentriert, SAM 2)

Mit --carries werden die Tragephasen direkt mit vidlearn.video.carries bestimmt (aus den Zwischenergebnissen
<name>_hands.npz, _detections.npz, _camera.json im Ordner; braucht SAM 2) und als <name>_carries.json gespeichert –
für den Vergleich mit dem bisherigen Tracker, ohne die Pipeline umzustellen.

Kennzahlen:
  Greif-Recall    Anteil annotierter Schritte, deren Greifen ±tol s von einer erkannten Tragephase getroffen wird
  Trage-Recall    ebenso, zusätzlich Ablegen ±tol s
  Präzision       Anteil erkannter Tragephasen, die einem annotierten Schritt zugeordnet werden (Greifen ±tol s)
Ergebnis: data/eval/carries_<Name>_<Zeit>.md / .json (mit --png auch eine Zeitleiste je Clip).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # evaluate_videos.find_video

from vidlearn.paths import DATA_DIR, ROOT, VIDEO_OUT_DIR  # noqa: E402
from vidlearn.video.evaluation import load_annotations  # noqa: E402


def carries_steps(name: str, folder: Path, video: Path | None, seg, redo: bool = False) -> list[dict] | None:
    """Tragephasen mit dem greifzentrierten Verfahren (zwischengespeichert als <name>_carries.json)."""
    cache = folder / f"{name}_carries.json"
    if cache.exists() and not redo:
        return json.loads(cache.read_text(encoding="utf-8"))["steps"]
    if video is None or not (folder / f"{name}_hands.npz").exists():
        return None
    from vidlearn.video.carries import find_carries, steps_of
    from vidlearn.video.hands import HandTrack
    from vidlearn.video.object_states import FrameDetections, choose_interacting_hand

    track = HandTrack.load(folder / f"{name}_hands.npz")
    cam = folder / f"{name}_camera.json"
    ranges = [tuple(r) for r in json.loads(cam.read_text(encoding="utf-8"))["shots"]] if cam.exists() else [(0, len(track))]
    det_path = folder / f"{name}_detections.npz"
    dets = FrameDetections.load(det_path) if det_path.exists() else None
    hand = choose_interacting_hand(track, dets, ranges)[0] if dets is not None else track
    t0 = time.time()
    cs = find_carries(video, hand, ranges, seg=seg, dets=dets, verbose=False)
    steps = [{"t_grasp": tg, "t_release": tr, "name": "Objekt (E" + "+".join(str(cs[i].shot + 1) for i in ii) + ")",
              "shots": [cs[i].shot for i in ii], "evidence": round(min(cs[i].evidence for i in ii), 2),
              "displacement": round(max(cs[i].displacement for i in ii), 2)}
             for tg, tr, ii in steps_of(cs)]  # fmt: skip
    cache.write_text(json.dumps({"steps": steps, "seconds": round(time.time() - t0, 1)}, indent=1), encoding="utf-8")
    print(f"  {name}: {len(steps)} Tragephasen ({time.time() - t0:.0f} s)")
    return steps


def detected_steps(task_path: Path) -> list[dict] | None:
    """Erkannte Tragephasen aus der TaskSpec: [{t_grasp, t_release, name}]."""
    if not task_path.exists():
        return None
    spec = json.loads(task_path.read_text(encoding="utf-8"))
    objs = spec.get("objects", [])
    out = []
    for st in spec.get("steps", []):
        i = st.get("obj")
        name = objs[i]["name"] if i is not None and 0 <= i < len(objs) else "?"
        out.append({"t_grasp": st.get("t_grasp"), "t_release": st.get("t_release"), "name": name})
    return out


def match_steps(ann: list[tuple[float | None, float | None]], det: list[dict], tol: float) -> list[int | None]:
    """Je annotiertem Schritt der Index der zugeordneten erkannten Tragephase (oder None). Eins-zu-eins, gierig nach
    kleinstem Greif-Abstand."""
    pairs = []
    for a, (tg, _) in enumerate(ann):
        if tg is None:
            continue
        for d, st in enumerate(det):
            if st["t_grasp"] is not None and abs(st["t_grasp"] - tg) <= tol:
                pairs.append((abs(st["t_grasp"] - tg), a, d))
    out: list[int | None] = [None] * len(ann)
    used: set[int] = set()
    for _, a, d in sorted(pairs):
        if out[a] is None and d not in used:
            out[a] = d
            used.add(d)
    return out


def evaluate_folder(annotations: dict, folder: Path, tol: float, carries: bool = False, videos: Path | None = None,
                    redo: bool = False) -> list[dict]:  # fmt: skip
    rows = []
    seg = None
    if carries:
        from vidlearn.video.segment import VideoSegmenter

        seg = VideoSegmenter()
    for name, an in annotations.items():
        if carries:
            from evaluate_videos import find_video

            det = carries_steps(name, folder, find_video(videos, name) if videos else None, seg, redo)
        else:
            det = detected_steps(folder / f"{name}_task.json")
        ann = [(s.grasp, s.release) for s in an.steps]
        row = {"name": name, "annotated": [{"t_grasp": g, "t_release": r, "label": s.label} for (g, r), s in zip(ann, an.steps)],
               "detected": det, "cuts": an.cuts}  # fmt: skip
        if det is None:
            row.update(match=None, grasp_hits=0, carry_hits=0, n_det=0)
            rows.append(row)
            continue
        m = match_steps(ann, det, tol)
        carry = [d is not None and ann[a][1] is not None and det[d]["t_release"] is not None
                 and abs(det[d]["t_release"] - ann[a][1]) <= tol for a, d in enumerate(m)]  # fmt: skip
        row.update(match=m, grasp_hits=sum(d is not None for d in m), carry_hits=int(sum(carry)), n_det=len(det))
        rows.append(row)
    return rows


def summary(rows: list[dict]) -> dict:
    n_ann = sum(len(r["annotated"]) for r in rows)
    n_det = sum(r["n_det"] for r in rows)
    g = sum(r["grasp_hits"] for r in rows)
    c = sum(r["carry_hits"] for r in rows)
    return {"clips": len(rows), "missing_output": sum(r["detected"] is None for r in rows), "annotated": n_ann,
            "detected": n_det, "grasp_recall": g / n_ann if n_ann else None, "carry_recall": c / n_ann if n_ann else None,
            "precision": g / n_det if n_det else None,
            "clips_all_carries": sum(r["carry_hits"] == len(r["annotated"]) and r["n_det"] == len(r["annotated"]) for r in rows)}  # fmt: skip


def _t(x) -> str:
    return "–" if x is None else f"{x:5.2f}"


def format_markdown(rows: list[dict], s: dict, label: str, folder: Path, tol: float) -> str:
    pct = lambda x: "–" if x is None else f"{100 * x:.0f} %"  # noqa: E731
    lines = [f"# Tragephasen: {label}", "", f"Ordner `{folder}`, Toleranz ±{tol:.1f} s.", "",
             f"- Greif-Recall: **{pct(s['grasp_recall'])}** ({s['annotated']} annotierte Schritte)",
             f"- Trage-Recall (Greifen und Ablegen): **{pct(s['carry_recall'])}**",
             f"- Präzision: **{pct(s['precision'])}** ({s['detected']} erkannte Tragephasen)",
             f"- Clips mit genau den richtigen Tragephasen: {s['clips_all_carries']} von {s['clips']}"
             + (f" (ohne Ergebnis: {s['missing_output']})" if s["missing_output"] else ""), "",
             "| Clip | Schnitte | annotiert (greifen–ablegen) | erkannt (greifen–ablegen, Objekt) | Greifen | Tragen |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        ann = "<br>".join(f"{_t(a['t_grasp'])}–{_t(a['t_release'])} {a['label'] or ''}" for a in r["annotated"])
        if r["detected"] is None:
            det = "*kein Ergebnis*"
        else:
            used = set(d for d in (r["match"] or []) if d is not None)
            det = "<br>".join(("" if i in used else "✗ ") + f"{_t(d['t_grasp'])}–{_t(d['t_release'])} {d['name']}"
                              for i, d in enumerate(r["detected"])) or "–"  # fmt: skip
        lines.append(f"| {r['name']} | {r['cuts'] if r['cuts'] is not None else '–'} | {ann} | {det} | "
                     f"{r['grasp_hits']}/{len(r['annotated'])} | {r['carry_hits']}/{len(r['annotated'])} |")  # fmt: skip
    lines += ["", "✗ = erkannte Tragephase ohne passende Annotation."]
    return "\n".join(lines) + "\n"


def timeline_png(rows: list[dict], path: Path, label: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 0.45 * len(rows) + 1.2))
    for y, r in enumerate(rows):
        for a in r["annotated"]:
            if a["t_grasp"] is not None and a["t_release"] is not None:
                ax.barh(y + 0.18, a["t_release"] - a["t_grasp"], left=a["t_grasp"], height=0.32, color="#4a7bd0")
        for d in r["detected"] or []:
            if d["t_grasp"] is not None and d["t_release"] is not None:
                ax.barh(y - 0.18, d["t_release"] - d["t_grasp"], left=d["t_grasp"], height=0.32, color="#e0883a")
    ax.set_yticks(range(len(rows)), [r["name"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Zeit [s]")
    ax.set_title(f"{label}: annotiert (blau) / erkannt (orange)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, default=ROOT / "Trainings_Videos" / "Annotations.xml")
    ap.add_argument("--dir", type=Path, default=VIDEO_OUT_DIR, help="Ausgabeordner mit <name>_task.json")
    ap.add_argument("--only", action="append", default=[], metavar="VIDEO")
    ap.add_argument("--tol", type=float, default=1.0, help="Toleranz für Greifen/Ablegen [s]")
    ap.add_argument("--label", help="Name im Bericht (Standard: Ordnername)")
    ap.add_argument("--png", action="store_true", help="Zeitleiste als Bild speichern")
    ap.add_argument("--carries", action="store_true", help="Tragephasen greifzentriert neu bestimmen (SAM 2)")
    ap.add_argument("--redo", action="store_true", help="mit --carries: zwischengespeicherte Tragephasen neu berechnen")
    ap.add_argument("--videos", type=Path, help="Ordner mit den Videos (Standard: Ordner der Annotationsdatei)")
    args = ap.parse_args()
    annotations = load_annotations(args.annotations)
    if args.only:
        annotations = {k: v for k, v in annotations.items() if k in args.only}
    rows = evaluate_folder(annotations, args.dir, args.tol, args.carries, args.videos or args.annotations.parent, args.redo)
    s = summary(rows)
    label = args.label or (args.dir.name + ("_carries" if args.carries else ""))
    out_dir = DATA_DIR / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"carries_{label}_{time.strftime('%Y%m%d_%H%M%S')}"
    md = format_markdown(rows, s, label, args.dir, args.tol)
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps({"summary": s, "rows": rows}, indent=1), encoding="utf-8")
    pct = lambda x: "-" if x is None else f"{100 * x:.0f} %"  # noqa: E731
    print(f"{label}: Greif-Recall {pct(s['grasp_recall'])}, Trage-Recall {pct(s['carry_recall'])}, "
          f"Praezision {pct(s['precision'])}, Clips genau richtig {s['clips_all_carries']}/{s['clips']}")  # fmt: skip
    if args.png:
        print(f"Zeitleiste: {timeline_png(rows, stem.with_suffix('.png'), label)}")
    print(f"Bericht: {stem.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
