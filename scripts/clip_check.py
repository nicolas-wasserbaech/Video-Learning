"""Vorprüfung von Clips (z. B. YouTube-Pilot): Taugt ein Video für die Pipeline?

Je Clip werden geprüft: Dauer und Auflösung, Schnitte (PySceneDetect), ob in jeder Einstellung eine Hand zu sehen ist
(MediaPipe, jedes 5. Bild) und ob die Kamera innerhalb einer Einstellung steht: ORB-Merkmale an fünf Stellen der
Einstellung gegen die erste, robust geschätzte Bildbewegung (RANSAC) – bewegt sich die Kamera, wandern alle Punkte mit;
Hand, Arm, verschobene Objekte und Belichtungssprünge betreffen nur wenige bzw. keine Punkte. Fünf Stellen statt Anfang
und Ende, damit ein Schwenk, der zum Ausgangsbild zurückkehrt, nicht durchrutscht. Bewegte Kamera, Egoperspektive ohne
Tisch oder Clips ganz ohne Hand fallen so vorab auf.

Nur zur Information (die Pipeline verarbeitet das, es kann aber Fehler erklären): schwarze Balken (eingeblendete
Hochkant- bzw. Breitbild-Aufnahme), Hochformat, Anteil der Bilder mit zwei Händen, Länge über `MAX_DURATION`.

Mit `--teilung SEED` werden die Clips einmalig per Zufall in eine Entwicklungs- und eine Testhälfte geteilt
(`<Ordner>/teilung.json`, wird nie überschrieben): so steht die Teilung fest, bevor jemand die Clips ansieht oder
annotiert. Der Bericht zeigt die Hälfte je Clip.

    python scripts/clip_check.py YouTube_Videos                 # alle Videos im Ordner → data/eval/clip_check_<zeit>.md
    python scripts/clip_check.py YouTube_Videos --teilung 0     # dazu Teilung entwicklung/test festlegen
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from vidlearn.paths import DATA_DIR
from vidlearn.video.hands import extract_hand_track, video_info
from vidlearn.video.shots import detect_shots, shots_available

VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm", ".avi")
MIN_HAND = 0.3  # Anteil der Bilder einer Einstellung mit Hand
MAX_SHIFT = 0.03  # größte geschätzte Bildbewegung (Anteil der Bildbreite) für eine feste Kamera
SHIFT_POINTS = (0.1, 0.3, 0.5, 0.7, 0.9)  # Stellen je Einstellung (Anteil der Dauer), verglichen mit der ersten
MAX_DURATION = 60.0  # länger: auf den relevanten Teil zuschneiden (Hinweis, kein Ausschluss) [s]
SPLIT_FILE = "teilung.json"


def _frame(video: Path, t: float):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def _gray(img, width: int = 640):
    s = width / img.shape[1]
    return cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY)


def camera_shift(a, b) -> float | None:
    """Robust geschätzte Bildbewegung zwischen zwei Bildern (Anteil der Bildbreite): ORB + RANSAC-Ähnlichkeit;
    gemessen wird, wie weit sich die Bildmitte und die Ecken verschieben. None, wenn zu wenige Merkmale."""
    orb = cv2.ORB_create(1500)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(matches) < 15:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in matches])
    pb = np.float32([kb[m.trainIdx].pt for m in matches])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or inl is None or inl.sum() < 10:
        return None
    h, w = a.shape
    corners = np.float32([[0, 0], [w, 0], [0, h], [w, h], [w / 2, h / 2]])
    moved = corners @ M[:, :2].T + M[:, 2]
    return float(np.linalg.norm(moved - corners, axis=1).max() / w)


def shot_shift(video: Path, a: float, b: float) -> float | None:
    """Größte Bildbewegung einer Einstellung gegenüber ihrem ersten Prüfbild (None: nirgends messbar)."""
    imgs = [_frame(video, a + f * (b - a)) for f in SHIFT_POINTS]
    imgs = [_gray(i) for i in imgs if i is not None]
    if len(imgs) < 2:
        return None
    shifts = [s for s in (camera_shift(imgs[0], g) for g in imgs[1:]) if s is not None]
    return max(shifts) if shifts else None


def bars(video: Path, dur: float) -> str | None:
    """Schwarze Balken (eingeblendete Aufnahme)? Beschreibung oder None."""
    from vidlearn.video.camera import content_box

    frames = [_frame(video, f * dur) for f in (0.2, 0.4, 0.6, 0.8)]
    frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames if f is not None]
    if not frames:
        return None
    H, W = frames[0].shape[:2]
    x0, y0, x1, y1 = content_box(frames)
    parts = []
    if x0 > 0 or x1 < W:
        parts.append(f"seitlich ({x1 - x0} von {W} px Inhalt)")
    if y0 > 0 or y1 < H:
        parts.append(f"oben/unten ({y1 - y0} von {H} px Inhalt)")
    return ", ".join(parts) or None


def check_clip(video: Path) -> dict:
    w, h, fps, n = video_info(video)
    dur = n / fps
    shots = detect_shots(video) if shots_available() else [(0.0, dur)]
    track = extract_hand_track(video, stride=5, progress=False, cuts=[s for s, _ in shots[1:]])
    two = track.valid & track.alt_valid if track.alt_valid is not None else np.zeros_like(track.valid)
    rows = []
    for a, b in shots:
        m = (track.t >= a) & (track.t < b)
        hand = float(track.valid[m].mean()) if m.any() else 0.0
        rows.append({"from": a, "to": b, "hand": hand, "shift": shot_shift(video, a, b)})
    problems = []
    if not any(r["hand"] >= MIN_HAND for r in rows):
        problems.append("keine Einstellung mit Hand")
    moving = [i + 1 for i, r in enumerate(rows) if r["shift"] is not None and r["shift"] > MAX_SHIFT and r["to"] - r["from"] > 1.0]
    if moving:
        problems.append(f"Kamera bewegt sich (Einstellung {', '.join(map(str, moving))})")
    if min(w, h) < 360:
        problems.append(f"geringe Auflösung ({w}×{h})")
    notes = []
    no_hand = [i + 1 for i, r in enumerate(rows) if r["hand"] < MIN_HAND]
    if no_hand and len(no_hand) < len(rows):
        notes.append(f"Einstellung {', '.join(map(str, no_hand))} kaum mit Hand")
    if dur > MAX_DURATION:
        notes.append(f"länger als {MAX_DURATION:.0f} s – zuschneiden")
    if h > w:
        notes.append("Hochformat")
    b = bars(video, dur)
    if b:
        notes.append(f"Balken {b}")
    p2 = float(two.mean()) if len(two) else 0.0
    if p2 >= 0.2:
        notes.append(f"zwei Hände in {100 * p2:.0f} % der Bilder")
    return {"video": video.name, "size": f"{w}×{h}", "duration": dur, "shots": rows, "problems": problems, "notes": notes}


def split_clips(folder: Path, videos: list[Path], seed: int) -> dict[str, str]:
    """Teilung entwicklung/test einmalig festlegen bzw. die bestehende lesen (nie überschreiben). Neue Clips, die
    nach der Teilung dazukommen, bleiben ungeteilt (im Bericht „–“), damit die Teilung nicht nachträglich wandert."""
    path = folder / SPLIT_FILE
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"Teilung besteht schon ({path}, Seed {data.get('seed')}) – unverändert.")
    else:
        names = sorted(v.name for v in videos)
        random.Random(seed).shuffle(names)
        half = (len(names) + 1) // 2
        data = {"seed": seed, "erstellt": time.strftime("%Y-%m-%d %H:%M"),
                "entwicklung": sorted(names[:half]), "test": sorted(names[half:])}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Teilung festgelegt: {len(data['entwicklung'])} Entwicklung, {len(data['test'])} Test -> {path}")
    return {**{n: "Entwicklung" for n in data.get("entwicklung", [])}, **{n: "Test" for n in data.get("test", [])}}


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--teilung", type=int, metavar="SEED",
                    help="Clips einmalig per Zufall in Entwicklung/Test teilen (teilung.json im Ordner, nie überschrieben)")
    args = ap.parse_args()
    videos = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
    half = split_clips(args.folder, videos, args.teilung) if args.teilung is not None or (args.folder / SPLIT_FILE).exists() else {}
    lines = [f"# Clip-Prüfung {args.folder}", "", "| Clip | Hälfte | Größe | Dauer | Einstellungen | Hand je Einstellung | "
             "Kamerabewegung (Bildbreite) | brauchbar | Hinweise |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    ok = 0
    for v in videos:
        r = check_clip(v)
        good = not r["problems"]
        ok += good
        hands = ", ".join(f"{s['hand'] * 100:.0f} %" for s in r["shots"])
        stat = ", ".join("?" if s["shift"] is None else f"{s['shift'] * 100:.1f} %" for s in r["shots"])
        verdict = "ja" if good else "nein: " + "; ".join(r["problems"])
        notes = "; ".join(r["notes"]) or "–"
        lines.append(f"| {r['video']} | {half.get(r['video'], '–')} | {r['size']} | {r['duration']:.0f} s | {len(r['shots'])} | "
                     f"{hands} | {stat} | {verdict} | {notes} |")
        print(f"  {r['video']}: {verdict}" + (f" ({notes})" if r["notes"] else ""), flush=True)
    lines += ["", f"Brauchbar: {ok} von {len(videos)}.",
              f"Kriterien: Hand in mindestens einer Einstellung in ≥ {MIN_HAND * 100:.0f} % der Bilder, Kamera je Einstellung "
              f"≤ {MAX_SHIFT * 100:.0f} % der Bildbreite bewegt (an {len(SHIFT_POINTS)} Stellen), Auflösung ≥ 360 px. "
              "Hinweise schließen nicht aus.", ""]
    out = DATA_DIR / "eval" / f"clip_check_{time.strftime('%Y%m%d_%H%M%S')}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Bericht: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
