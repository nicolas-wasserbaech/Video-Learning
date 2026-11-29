"""Vorprüfung von Clips (z. B. YouTube-Pilot): Taugt ein Video für die Pipeline?

Je Clip werden geprüft: Dauer und Auflösung, Schnitte (PySceneDetect), ob in jeder Einstellung eine Hand zu sehen ist
(MediaPipe, jedes 5. Bild) und ob die Kamera innerhalb einer Einstellung steht: ORB-Merkmale am Anfang und Ende der
Einstellung, robust geschätzte Bildbewegung (RANSAC) – bewegt sich die Kamera, wandern alle Punkte mit; Hand, Arm,
verschobene Objekte und Belichtungssprünge betreffen nur wenige bzw. keine Punkte. Bewegte Kamera, Egoperspektive ohne Tisch oder Clips ganz ohne Hand fallen so vorab auf.

    python scripts/clip_check.py YouTube_Videos            # alle Videos im Ordner → data/eval/clip_check_<zeit>.md
"""

from __future__ import annotations

import argparse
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


def _gray(video: Path, t: float, width: int = 640):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None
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


def check_clip(video: Path) -> dict:
    w, h, fps, n = video_info(video)
    dur = n / fps
    shots = detect_shots(video) if shots_available() else [(0.0, dur)]
    track = extract_hand_track(video, stride=5, progress=False, cuts=[s for s, _ in shots[1:]])
    rows = []
    for a, b in shots:
        m = (track.t >= a) & (track.t < b)
        hand = float(track.valid[m].mean()) if m.any() else 0.0
        g0, g1 = _gray(video, a + 0.1 * (b - a)), _gray(video, a + 0.9 * (b - a))
        shift = camera_shift(g0, g1) if g0 is not None and g1 is not None else None
        rows.append({"from": a, "to": b, "hand": hand, "shift": shift})
    problems = []
    if not any(r["hand"] >= MIN_HAND for r in rows):
        problems.append("keine Einstellung mit Hand")
    moving = [i + 1 for i, r in enumerate(rows) if r["shift"] is not None and r["shift"] > MAX_SHIFT and r["to"] - r["from"] > 1.0]
    if moving:
        problems.append(f"Kamera bewegt sich (Einstellung {', '.join(map(str, moving))})")
    if min(w, h) < 360:
        problems.append(f"geringe Auflösung ({w}×{h})")
    return {"video": video.name, "size": f"{w}×{h}", "duration": dur, "shots": rows, "problems": problems}


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    videos = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
    lines = [f"# Clip-Prüfung {args.folder}", "", "| Clip | Größe | Dauer | Einstellungen | Hand je Einstellung | "
             "Kamerabewegung (Bildbreite) | brauchbar |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    ok = 0
    for v in videos:
        r = check_clip(v)
        good = not r["problems"]
        ok += good
        hands = ", ".join(f"{s['hand'] * 100:.0f} %" for s in r["shots"])
        stat = ", ".join("?" if s["shift"] is None else f"{s['shift'] * 100:.1f} %" for s in r["shots"])
        verdict = "ja" if good else "nein: " + "; ".join(r["problems"])
        lines.append(f"| {r['video']} | {r['size']} | {r['duration']:.0f} s | {len(r['shots'])} | {hands} | {stat} | {verdict} |")
        print(f"  {r['video']}: {verdict}", flush=True)
    lines += ["", f"Brauchbar: {ok} von {len(videos)}.", ""]
    out = DATA_DIR / "eval" / f"clip_check_{time.strftime('%Y%m%d_%H%M%S')}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Bericht: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
