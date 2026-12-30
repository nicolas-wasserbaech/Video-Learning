"""Lokale Modelle schauen die Clips an: Bild-Sprach-Modelle beantworten je Zeitpunkt eine Frage (understand/watch.py), das
Video-Modell erkennt Handlungen (understand/action.py).

  python scripts/watch_videos.py                       # erster Durchgang (ganz, nah) für eigene Clips und YouTube-Entwicklung
  python scripts/watch_videos.py --blicke fein       # Zurückspulen: feiner abgetastet, vergrößert
  python scripts/watch_videos.py --sets reserve --blicke ganz,nah,fein      # unannotierte YouTube-Clips
  python scripts/watch_videos.py --zuschauer intern --blicke ganz,nah,fein     # zweites Bild-Sprach-Modell (InternVL3.5)
  python scripts/watch_videos.py --zuschauer handlung                      # Video-Modell V-JEPA 2 (Blicke lang, kurz, fein)
  python scripts/watch_videos.py --zuschauer bewegung --blicke lang,kurz    # zweites Video-Modell InternVideo2
  python scripts/watch_videos.py --zuschauer handlung --blicke lang,kurz --zeitlupe 2    # halb so schnell, eigener Ordner …_blick_z2

Zwischenspeicher: data/understand/{qwen,intern,handlung,bewegung}_blick/<set>_<clip>.pkl (fertige Blicke werden übersprungen). Läuft nur lokal.
Die YouTube-Testhälfte wird nie gelesen (Namen aus teilung.json)."""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(errors="replace")

from train_understanding import SETS, YOUTUBE, stem_for, video_for, youtube_clips  # noqa: E402

FEATURES = {"train": "data/understand/ohne/train", "test": "data/understand/ohne/test", "setb": "data/understand/ohne/setb",
            "yt": "data/understand/youtube", "reserve": "data/understand/youtube"}  # fmt: skip


def clips(sets: list[str]) -> list[tuple[str, str, Path]]:
    """(Set, Clipname, Video) in fester Reihenfolge."""
    from vidlearn.video.evaluation import load_annotations

    out = []
    for s in sets:
        if s in SETS:
            for name in load_annotations(SETS[s][0]):
                v = video_for(SETS[s][1], name)
                stem = stem_for(f"data/eval_ow_ohne/{s}", name)
                if v is not None and stem is not None:
                    out.append((s, stem, v))
        else:
            d = YOUTUBE["dev" if s == "yt" else "reserve"][1]
            out += [(s, v.stem, v) for v, folder in youtube_clips() if folder == d]
    return out


def main() -> None:
    from vidlearn.understand import action
    from vidlearn.understand.agents import ACTION_DIRS, WATCH_DIRS
    from vidlearn.understand.watch import LOOKS, QwenWatcher, load_watch, look, save_look, slow_dir

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="yt,train,test,setb", help="train, test, setb, yt (Entwicklung), reserve")
    ap.add_argument("--zuschauer", default="qwen", choices=["qwen", "intern", "handlung", "bewegung"], help="welches Modell zuschaut")
    ap.add_argument("--blicke", default="", help=", ".join(LOOKS) + "; handlung, bewegung: " + ", ".join(action.ACTION_LOOKS))
    ap.add_argument("--nur", default="", help="nur diese Clips (Namen, mit Komma)")
    ap.add_argument("--zeitlupe", type=float, default=1.0, help="Video so viel langsamer zeigen (2 = halb so schnell); eigener Ordner")
    args = ap.parse_args()
    who, only = args.zuschauer, set(filter(None, args.nur.split(",")))
    moving = who in ACTION_DIRS
    looks = args.blicke.split(",") if args.blicke else list(action.ACTION_LOOKS) if moving else ["ganz", "nah"]
    folder = ACTION_DIRS[who] if moving else WATCH_DIRS[who]
    folder = slow_dir(folder, args.zeitlupe)
    watcher = None

    def make():
        if who == "bewegung":
            from vidlearn.understand.internvideo2 import MotionWatcher

            return MotionWatcher()
        if moving:
            return action.ActionWatcher()
        if who == "intern":
            from vidlearn.video.vlm import SECOND_VLM, LocalVLM

            return QwenWatcher(LocalVLM(SECOND_VLM))
        return QwenWatcher()

    for s, stem, video in clips(args.sets.split(",")):
        if only and stem not in only:
            continue
        have = (action.load_looks(s, stem, folder) if moving else load_watch(s, stem, folder)) or {}
        todo = [n for n in looks if n not in have]
        if not todo:
            continue
        t = pickle.load(open(Path(FEATURES[s]) / f"{stem}_netz.pkl", "rb"))["feat"]["t"]  # gleiche Zeitachse wie die Merkmale
        watcher = watcher or make()
        start, n = time.time(), 0
        for name in todo:
            r = (action.look if moving else look)(video, name, t[0], t[-1], watcher, slow=args.zeitlupe)
            save_look(s, stem, name, r, folder)
            n += len(r["t"])
        print(f"  {s} {stem}: {', '.join(todo)} – {n} Fragen, {time.time() - start:.0f} s", flush=True)
    print("Blicke fertig")


if __name__ == "__main__":
    main()
