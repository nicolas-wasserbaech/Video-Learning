"""Schnitte (Einstellungswechsel) im Video erkennen.

YouTube-Videos wechseln oft zwischen Perspektiven (Draufsicht, schräg, Nahaufnahme). Jede Einstellung braucht ihre
eigene Kamerageometrie; Hand- und Objektverfolgung dürfen nicht über einen Schnitt hinweg "verbunden" werden.
Erkennung mit PySceneDetect (AdaptiveDetector: schnelle Schnitte über gleitende HSL-Bilddifferenzen, BSD-3).
"""

from __future__ import annotations

import numpy as np

from vidlearn.video.hands import video_info


def shots_available() -> bool:
    try:
        import scenedetect  # noqa: F401

        return True
    except ImportError:
        return False


def detect_shots(video, start: float = 0.0, end: float | None = None, min_len: float = 0.5) -> list[tuple[float, float]]:
    """Einstellungen als (Beginn, Ende) in Sekunden. Ohne PySceneDetect: eine Einstellung für den ganzen Ausschnitt."""
    _, _, fps, n = video_info(video)
    duration = n / fps
    stop = min(end, duration) if end is not None else duration
    if not shots_available():
        return [(start, stop)]
    from scenedetect import AdaptiveDetector, detect

    scenes = detect(str(video), AdaptiveDetector(min_scene_len=max(1, int(round(min_len * fps)))), start_time=start, end_time=stop)
    if not scenes:
        return [(start, stop)]
    return [(float(s.seconds), float(e.seconds)) for s, e in scenes]


def shot_ranges(shots: list[tuple[float, float]], t: np.ndarray) -> list[tuple[int, int]]:
    """Einstellungen als Indexbereiche [a, b) auf einer Zeitachse (z. B. HandTrack.t); leere Einstellungen entfallen."""
    ranges = []
    for i, (s, e) in enumerate(shots):
        last = i == len(shots) - 1
        idx = np.flatnonzero((t >= s - 1e-6) & ((t <= e + 1e-6) if last else (t < e - 1e-6)))
        if len(idx):
            ranges.append((int(idx[0]), int(idx[-1]) + 1))
    return ranges or [(0, len(t))]


def merge_same_camera(shots: list[tuple[float, float]], groups: list[int]) -> tuple[list, list[int], int]:
    """Direkt aufeinanderfolgende Einstellungen derselben Kamera zu einer zusammenfassen: Dort war kein Schnitt, sondern
    ein Belichtungssprung oder ein großer Armschatten (Set B TT14: 9 erkannte Schnitte, 4 echte). Gibt (Einstellungen,
    Gruppen in Reihenfolge des ersten Auftretens, Anzahl zusammengefasster Schnitte) zurück."""
    out, gout = [], []
    for (a, b), g in zip(shots, groups):
        if out and gout[-1] == g:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
            gout.append(g)
    order = {g: i for i, g in enumerate(dict.fromkeys(gout))}
    return out, [order[g] for g in gout], len(shots) - len(out)


def camera_groups(video, ranges: list[tuple[int, int]], hand=None, similarity: float = 0.7) -> list[int]:
    """Einstellungen derselben Kamera gruppieren (z. B. Hauptkamera → Nahaufnahme → zurück zur Hauptkamera).

    Vergleicht den Bildhintergrund (verkleinert, Graustufen, Hand und Arm ausgeblendet) per normierter
    Kreuzkorrelation. Gibt pro Einstellung eine Gruppennummer zurück; gleiche Nummer = gleiche Kameraposition –
    dann gelten dieselbe Kamerageometrie und dasselbe Koordinatensystem."""
    import cv2

    from vidlearn.video.objects import _read_frame, hand_arm_mask

    if len(ranges) <= 1:
        return [0] * len(ranges)
    descs = []
    for a, b in ranges:
        imgs, masks = [], []
        for f in (0.25, 0.5, 0.75):
            i = int(a + f * (b - a - 1))
            t = float(hand.t[i]) if hand is not None else None
            rgb = _read_frame(video, t) if t is not None else None
            if rgb is None:
                continue
            g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
            m = np.ones_like(g, bool)
            if hand is not None and hand.valid[i]:
                m &= cv2.resize(hand_arm_mask(hand.image_lm[i], rgb.shape[1], rgb.shape[0]), (160, 90)) == 0
            imgs.append(g)
            masks.append(m)
        if not imgs:
            descs.append(None)
            continue
        descs.append((np.median(imgs, axis=0), np.all(masks, axis=0)))

    def ncc(d1, d2) -> float:
        if d1 is None or d2 is None:
            return -1.0
        m = d1[1] & d2[1]
        if m.sum() < 500:
            return -1.0
        x, y = d1[0][m], d2[0][m]
        x, y = x - x.mean(), y - y.mean()
        return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-6))

    groups = [-1] * len(ranges)
    next_id = 0
    for i in range(len(ranges)):
        for j in range(i):
            if groups[j] >= 0 and ncc(descs[i], descs[j]) >= similarity:
                groups[i] = groups[j]
                break
        if groups[i] < 0:
            groups[i] = next_id
            next_id += 1
    return groups
