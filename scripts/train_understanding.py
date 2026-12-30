"""Gelerntes Verstehen (Plan 21.12., Hebel A+B): Merkmale füllen, Netz in Faltungen trainieren, ungesehen bewerten.

  python scripts/train_understanding.py merkmale [--modus mit|ohne]
  python scripts/train_understanding.py lernen [--modus mit] [--faltungen 5] [--seeds 3] [--epochen 150] [--selbst]
  python scripts/train_understanding.py erstblick [--wiederholungen 0,1,2]     # erster Durchgang, zwischengespeichert
  python scripts/train_understanding.py zweitblick [--wiederholungen 0,1,2]    # Unsicherheitsprüfung + zweite Netzstufe
  python scripts/train_understanding.py fremd --modus ohne [--groessen standard,gross] [--pruefungen eigene,fremd,gemischt]
                                       # Netz (verschieden groß) und Regeln auf den annotierten YouTube-Entwicklungsclips
  python scripts/train_understanding.py fremd --modus ohne --eingaben hand,plus,nur,plus_dicht,nur_dicht,plus_gezielt,plus_zufall --nur-rechnen
                                       # mehrere Beobachter: der Zuschauer (scripts/watch_videos.py) als Eingabe, Zurückspulen
  python scripts/train_understanding.py lehrer --modus ohne       # Einigkeit der Beobachter als Lehrer für unannotierte Clips
  python scripts/train_understanding.py beobachter --modus ohne   # Bericht dazu
  python scripts/train_understanding.py sicherheit --modus ohne   # je Schritt sicher/unsicher, Urteil je Clip
  python scripts/train_understanding.py agenten --modus ohne      # Gremium: vier Agenten sehen das Video, stimmen ab, spulen zurück
  python scripts/train_understanding.py modell    # Netze für die Pipeline (--verstehen netz) → data/models/verstehen_<Stempel>/
  python scripts/train_understanding.py modell --korrekturen   # auch aus den geprüften Videos (scripts/bewerten.py) → data/models/kandidat_<Stempel>/
  python scripts/train_understanding.py modell --nur-dekodierung   # gleiche Netze, nur die Dekodier-Werte neu (Minuten, ohne GPU)
  python scripts/train_understanding.py modell --nur-relation   # nur "auf oder nicht auf" neu lernen (Sekunden, ohne GPU)
  python scripts/train_understanding.py merkmale --youtube     # unannotierte YouTube-Clips (Entwicklung + Reserve)

Merkmale kommen aus den vorhandenen Zwischenspeichern (Handspur, Erkennungen, Einstellungen) der Standardordner
(mit Labels) bzw. data/eval_ow_ohne (ohne Labels) und werden je Clip unter data/understand/<modus>/<set>/
zwischengespeichert (nie in data/from_video – Quelle der Fähigkeitsdaten). Bewertet wird jeder Clip nur von Modellen,
die ihn nicht gesehen haben (Faltungen nach Clip, je Set gleich verteilt; zusätzlich Training + T1–T23 → Set B)."""
from __future__ import annotations

import argparse
import glob
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(errors="replace")

SETS = {
    "train": ("Trainings_Videos/Annotations.xml", "Trainings_Videos"),
    "test": ("Test_Videos/Test_Annotations.xml", "Test_Videos"),
    "setb": ("Test_Videos_2/Test_Annotations_2.xml", "Test_Videos_2"),
}
CACHE = {"mit": {"train": "data/from_video", "test": "data/from_video_test", "setb": "data/from_video_setb"},
         "ohne": {s: f"data/eval_ow_ohne/{s}" for s in SETS}}  # fmt: skip
OUT = Path("data/understand")
# Unannotierte Clips für die Selbstüberwachung (C1): Videos → Ausgaben der Läufe ohne Labels. Nie die YouTube-Testhälfte.
YOUTUBE = {"dev": ("YouTube_Videos", "data/from_video_youtube_dev"),
           "reserve": ("YouTube_Videos/reserve", "data/from_video_youtube_reserve")}  # fmt: skip


def youtube_clips() -> list[tuple[Path, str]]:
    """(Video, Ausgabeordner) der Entwicklungshälfte (teilung.json) und der Reserve."""
    import json

    teil = json.load(open("YouTube_Videos/teilung.json", encoding="utf-8"))
    test = set(teil["test"])
    out = [(Path(YOUTUBE["dev"][0]) / n, YOUTUBE["dev"][1]) for n in teil["entwicklung"] if n not in test]
    out += [(v, YOUTUBE["reserve"][1]) for v in sorted(Path(YOUTUBE["reserve"][0]).glob("*.mp4"))]
    return out


def stem_for(d: str, name: str) -> str | None:
    for cand in [name] + [Path(x).name[: -len("_hands.npz")] for x in sorted(glob.glob(f"{d}/{name}_*_hands.npz"))]:
        if (Path(d) / f"{cand}_hands.npz").exists() and (Path(d) / f"{cand}_detections.npz").exists():
            return cand
    return None


def video_for(vdir: str, name: str) -> Path | None:
    p = Path(vdir) / f"{name}.mp4"
    if p.exists():
        return p
    c = sorted(Path(vdir).glob(f"{name}_*.mp4"))
    return c[0] if c else None


def build(modus: str, emb: bool = True) -> None:
    from vidlearn.understand.features import FEATURE_VERSION, clip_features, load_features, save_features, tracklet_embeddings
    from vidlearn.video.evaluation import load_annotations
    from vidlearn.video.hands import HandTrack
    from vidlearn.video.object_states import FrameDetections, choose_interacting_hand

    for sname, (apath, vdir) in SETS.items():
        d = CACHE[modus][sname]
        out = OUT / modus / sname
        out.mkdir(parents=True, exist_ok=True)
        for name in load_annotations(apath):
            stem = stem_for(d, name)
            video = video_for(vdir, name)
            if stem is None or video is None:
                print(f"  fehlt: {sname} {name}")
                continue
            ck = Path(d) / f"{stem}_carries.pkl"
            ranges = [tuple(r) for r in pickle.load(open(ck, "rb"))["key"]["shots"]] if ck.exists() else None
            meta = {"stem": stem, "set": sname, "ranges": ranges}
            f = out / f"{stem}_netz.pkl"
            if load_features(f, meta) is not None:
                continue
            t0 = time.time()
            track = HandTrack.load(Path(d) / f"{stem}_hands.npz")
            dets = FrameDetections.load(Path(d) / f"{stem}_detections.npz")
            rr = ranges or [(0, len(track.t))]
            hand, _ = choose_interacting_hand(track, dets, rr)
            feat = clip_features(hand, dets, rr)
            E = tracklet_embeddings(video, feat["tracks"], hand.t) if emb else None
            save_features(f, feat, E, meta)
            print(f"  {sname} {name}: {len(feat['t'])} Bilder, {len(feat['tracks'])} Spuren, {time.time() - t0:.0f} s",
                  flush=True)  # fmt: skip
    print(f"Merkmale fertig (Version {FEATURE_VERSION})")


def build_youtube(emb: bool = True) -> None:
    from vidlearn.understand.features import clip_features, load_features, save_features, tracklet_embeddings
    from vidlearn.video.hands import HandTrack
    from vidlearn.video.object_states import FrameDetections, choose_interacting_hand

    out = OUT / "youtube"
    out.mkdir(parents=True, exist_ok=True)
    for video, d in youtube_clips():
        stem = video.stem
        if not ((Path(d) / f"{stem}_hands.npz").exists() and (Path(d) / f"{stem}_detections.npz").exists()):
            print(f"  fehlt (erst video_to_trajectory.py --object-prompt auto --out {d}/{stem}.npz): {stem}")
            continue
        ck = Path(d) / f"{stem}_carries.pkl"
        ranges = [tuple(r) for r in pickle.load(open(ck, "rb"))["key"]["shots"]] if ck.exists() else None
        meta = {"stem": stem, "set": "youtube", "ranges": ranges}
        f = out / f"{stem}_netz.pkl"
        if load_features(f, meta) is not None:
            continue
        t0 = time.time()
        track = HandTrack.load(Path(d) / f"{stem}_hands.npz")
        dets = FrameDetections.load(Path(d) / f"{stem}_detections.npz")
        rr = ranges or [(0, len(track.t))]
        hand, _ = choose_interacting_hand(track, dets, rr)
        feat = clip_features(hand, dets, rr)
        E = tracklet_embeddings(video, feat["tracks"], hand.t) if emb else None
        save_features(f, feat, E, meta)
        print(f"  youtube {stem}: {len(feat['t'])} Bilder, {len(feat['tracks'])} Spuren, {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("schritt", choices=["merkmale", "lernen", "erstblick", "zweitblick", "fremd", "lehrer", "beobachter", "sicherheit", "agenten", "modell"])
    ap.add_argument("--modus", default="mit", choices=["mit", "ohne"], help="mit/ohne Labels (Erkennungen der Läufe)")
    ap.add_argument("--ohne-aussehen", action="store_true", help="keine DINOv2-Einbettungen je Spur")
    ap.add_argument("--faltungen", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochen", type=int, default=150)
    ap.add_argument("--youtube", action="store_true", help="merkmale: unannotierte YouTube-Clips statt der annotierten Sets")
    ap.add_argument("--selbst", action="store_true",
                    help="lernen: zusätzlich Schüler mit Pseudo-Labels der unannotierten Clips (C1), gepaart bewertet")
    ap.add_argument("--wiederholungen", default="0,1,2",
                    help="erstblick/zweitblick: Nummern der Wiederholungen (andere Faltungen und Seeds)")
    ap.add_argument("--epochen2", type=int, default=80, help="zweitblick: Epochen der zweiten Netzstufe")
    ap.add_argument("--groessen", default="klein,standard,gross,sehr_gross,tief,transformer",
                    help="fremd: Netzgrößen (vidlearn/understand/model.py, SIZES)")
    ap.add_argument("--eingaben", default="hand",
                    help="fremd/beobachter: Eingabe-Fassungen (vidlearn/understand/inputs.py, VARIANTS)")
    ap.add_argument("--schueler", default="plus_dicht", help="lehrer/beobachter: Eingabe-Fassung des Schülers")
    ap.add_argument("--zuschauer", default="nur_dicht", help="lehrer/sicherheit: Fassung des Zuschauer-Netzes")
    ap.add_argument("--strenge", default="mehrheit,alle", help="lehrer/beobachter: wie viele Beobachter zustimmen müssen")
    ap.add_argument("--regel", default="Zuschauer", help="sicherheit: welche Bestätigung ein Schritt braucht")
    ap.add_argument("--pruefungen", default="eigene,fremd,gemischt", help="fremd: welche Prüfungen rechnen")
    ap.add_argument("--nur-bericht", action="store_true", help="fremd: nichts trainieren, nur aus dem Speicher berichten")
    ap.add_argument("--nur-rechnen", action="store_true", help="fremd: nur trainieren (mehrere Prozesse nebeneinander)")
    ap.add_argument("--agenten", default="hand,qwen,intern,handlung", help="agenten: Mitglieder des Gremiums")
    ap.add_argument("--gemeinsam", default="hand+qwen+intern+handlung",
                    help="agenten: zum Vergleich ein Netz mit den Eindrücken mehrerer Agenten auf einmal (mit Komma mehrere, leer = keins)")
    ap.add_argument("--dauern", default="5,15", help="agenten: Trainingsdauern, aus denen je Agent auf den eigenen Clips gewählt wird")
    ap.add_argument("--nur-dekodierung", action="store_true",
                    help="modell: Netze des neuesten Modells behalten, nur die Dekodier-Werte neu bestimmen")
    ap.add_argument("--nur-relation", action="store_true",
                    help="modell: nur die Beispiele für 'auf oder nicht auf' (understand/relation.py) im neuesten Modell erneuern (Sekunden)")
    ap.add_argument("--korrekturen", action="store_true",
                    help="modell: auch aus den in scripts/bewerten.py geprüften Videos lernen; das Ergebnis muss dort erst übernommen werden")
    args = ap.parse_args()
    if args.schritt == "merkmale":
        if args.youtube:
            build_youtube(emb=not args.ohne_aussehen)
        else:
            build(args.modus, emb=not args.ohne_aussehen)
    elif args.schritt in ("erstblick", "zweitblick"):
        from vidlearn.understand import second_look

        reps = [int(x) for x in args.wiederholungen.split(",")]
        if args.schritt == "erstblick":
            second_look.first_pass(args.modus, args.faltungen, args.seeds, args.epochen, reps)
        else:
            second_look.evaluate(args.modus, args.faltungen, args.seeds, args.epochen, reps, args.epochen2)
    elif args.schritt == "fremd":
        from vidlearn.understand import unseen

        reps, sizes = [int(x) for x in args.wiederholungen.split(",")], args.groessen.split(",")
        if not args.nur_bericht:
            for v in args.eingaben.split(","):
                unseen.run(args.modus, sizes, reps, args.pruefungen.split(","), args.faltungen, args.seeds, args.epochen, v)
        if not args.nur_rechnen:
            unseen.report(args.modus, sizes, reps)
    elif args.schritt == "agenten":
        from vidlearn.understand import agents
        from vidlearn.understand.train import _load
        from vidlearn.understand.unseen import load_youtube

        who, joint = args.agenten.split(","), list(filter(None, args.gemeinsam.split(",")))
        reps, spans = [int(x) for x in args.wiederholungen.split(",")], [int(x) for x in args.dauern.split(",")]
        if not args.nur_bericht:
            own, yt = _load("ohne"), load_youtube()
            for a in [*who, *joint]:
                for close in (False, True) if a in who and a != "hand" else (False,):
                    for e in spans:
                        agents.learn(own, yt, a, close, agents.CHECKS, reps, e, args.seeds)
        if not args.nur_rechnen:
            agents.report(who, reps, spans, joint)
    elif args.schritt == "modell":
        from vidlearn.understand import apply

        if args.nur_relation:
            apply.renew_relation()
        else:
            apply.renew_decoding() if args.nur_dekodierung else apply.train_final(rated=args.korrekturen)
    elif args.schritt in ("lehrer", "beobachter", "sicherheit"):
        from vidlearn.understand import inputs, observers

        reps, levels = [int(x) for x in args.wiederholungen.split(",")], args.strenge.split(",")
        if args.schritt == "lehrer":
            observers.teach(args.modus, reps, args.faltungen, args.seeds, args.epochen, args.schueler, args.zuschauer, levels)
        elif args.schritt == "beobachter":
            variants = list(inputs.VARIANTS) if args.eingaben == "hand" else args.eingaben.split(",")
            observers.report_inputs(args.modus, variants, reps, args.schueler, levels)
        else:
            observers.certainty(args.modus, reps, args.zuschauer, args.regel)
    else:
        from vidlearn.understand.train import cross_validate

        cross_validate(args.modus, args.faltungen, args.seeds, args.epochen, selbst=args.selbst)


if __name__ == "__main__":
    main()
