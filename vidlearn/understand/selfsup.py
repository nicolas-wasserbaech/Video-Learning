"""C1: Selbstüberwachung – Pseudo-Labels für unannotierte Clips aus den Vorhersagen eines Lehrer-Netzes.

Physik als Trainingssignal statt als Schwelle: Gegenstände bewegen sich nicht von selbst. Ein vom Lehrer dekodierter
Schritt wird nur als Pseudo-Label übernommen, wenn das Objekt danach *bleibend* woanders liegt – Ruhelage der
Ausgangsspur vor dem Greifen gegen Ruhelage der Zielspur nach dem Ablegen, in derselben Einstellung, mindestens
MIN_RELOC Objektgrößen auseinander, und der alte Platz ist danach frei oder der neue war vorher frei. Dazu Negative:
Bilder, in denen der Lehrer sicher "hält nichts" sagt und kein (auch verworfener) Schritt in der Nähe liegt. Alles
andere bleibt unbekannt (−1) und geht nicht in den Verlust ein."""
from __future__ import annotations

import numpy as np

REST_BEFORE = (-1.5, -0.2)  # Ruhelage der Ausgangsspur: Fenster vor dem Greifen [s]
REST_AFTER = (0.3, 2.0)  # Ruhelage der Zielspur: Fenster nach dem Ablegen [s]
REST_REACH = 3.0  # ohne Erkennung im Fenster: nächste Box höchstens so weit davor/danach [s]
MIN_RELOC = 0.5  # bleibende Verschiebung mindestens [Objektgrößen]
FREE_IOU = 0.5  # Platz gilt als belegt ab dieser Überlappung mit einer anderen Spur
EDGE = 0.3  # um Greifen/Ablegen eines übernommenen Schritts unbekannt (Zeit unsicher) [s]
NEG_PAD = 1.0  # um jeden dekodierten Schritt keine Negative [s]
NEG_MAX = 0.2  # Negative nur, wo der Lehrer p(hält) darunter sieht


def _frame_times(feat: dict, frames: np.ndarray) -> np.ndarray:
    """Zeit je Videobild (Spuren zählen Videobilder, die Merkmale liegen auf einem 10-Hz-Raster)."""
    return np.interp(frames, feat["frames"], feat["t"])


def rest_box(feat: dict, track_id: int, a: float, b: float, side: str) -> np.ndarray | None:
    """Mittlere Box (x, y, w, h) der Spur im Zeitfenster [a, b]; sonst die nächste Box davor (side="before") bzw.
    danach ("after") innerhalb REST_REACH."""
    if track_id < 0:
        return None
    tr = feat["tracks"][track_id]
    tt = _frame_times(feat, tr.frames)
    m = (tt >= a) & (tt <= b)
    if m.any():
        return np.median(tr.boxes[m], 0)
    if side == "before":
        m = (tt < a) & (tt >= a - REST_REACH)
        return tr.boxes[np.flatnonzero(m)[-1]] if m.any() else None
    m = (tt > b) & (tt <= b + REST_REACH)
    return tr.boxes[np.flatnonzero(m)[0]] if m.any() else None


def _occupied(feat: dict, box: np.ndarray, a: float, b: float, skip: set[int]) -> bool:
    """Liegt im Fenster [a, b] eine andere Spur (nicht in skip) auf box?"""
    from vidlearn.understand.tracklets import _iou

    for i, tr in enumerate(feat["tracks"]):
        if i in skip:
            continue
        tt = _frame_times(feat, tr.frames)
        m = (tt >= a) & (tt <= b)
        if m.any() and float(_iou(box[None], tr.boxes[m]).max()) >= FREE_IOU:
            return True
    return False


def _shot_at(feat: dict, tq: float) -> int:
    return int(feat["shot"][int(np.argmin(np.abs(feat["t"] - tq)))])


def relocation(feat: dict, step: dict) -> tuple[bool, str]:
    """Prüft einen dekodierten Schritt {t_grasp, t_release, src, dst} auf eine bleibende Ortsänderung."""
    g, r, src, dst = step["t_grasp"], step["t_release"], step["src"], step["dst"]
    if src < 0 or dst < 0:
        return False, "keine Spur"
    if _shot_at(feat, g) != _shot_at(feat, r):
        return False, "Schnitt im Schritt"
    b0 = rest_box(feat, src, g + REST_BEFORE[0], g + REST_BEFORE[1], "before")
    b1 = rest_box(feat, dst, r + REST_AFTER[0], r + REST_AFTER[1], "after")
    if b0 is None or b1 is None:
        return False, "keine Ruhelage"
    size = 0.5 * (np.sqrt(b0[2] * b0[3]) + np.sqrt(b1[2] * b1[3]))
    c0, c1 = b0[:2] + b0[2:] / 2, b1[:2] + b1[2:] / 2
    if np.linalg.norm(c1 - c0) / max(size, 1.0) < MIN_RELOC:
        return False, "nicht verschoben"
    vacated = not _occupied(feat, b0, r + REST_AFTER[0], r + REST_AFTER[1], {dst})
    was_free = not _occupied(feat, b1, g + REST_BEFORE[0], g + REST_BEFORE[1], {src})
    if not (vacated or was_free):
        return False, "Plätze belegt"
    return True, "ok"


def pseudo_labels(feat: dict, steps: list[dict], p_hold: np.ndarray) -> tuple[dict, list[str]]:
    """Pseudo-Labels im Format von features.labels (y_hold, y_obj, steps) aus den dekodierten Lehrer-Schritten;
    dazu der Prüfbefund je Schritt."""
    from vidlearn.understand.features import DST_WINDOW, SRC_WINDOW

    t, ids = feat["t"], feat["ids"]
    y_hold = np.full(len(t), -1, np.float32)
    y_obj = np.full(ids.shape, -1, np.float32)
    near = np.zeros(len(t), bool)
    for s in steps:
        near |= (t >= s["t_grasp"] - NEG_PAD) & (t <= s["t_release"] + NEG_PAD)
    neg = (~near) & (p_hold < NEG_MAX)
    y_hold[neg] = 0
    y_obj[neg] = np.where(ids[neg] >= 0, 0, -1)
    verdicts, kept = [], []
    for s in steps:
        ok, why = relocation(feat, s)
        verdicts.append(why)
        if not ok:
            continue
        g, r = s["t_grasp"], s["t_release"]
        kept.append((g, r, s["src"], s["dst"]))
        y_hold[(t >= g + EDGE) & (t < r - EDGE)] = 1
        for n in np.flatnonzero((t >= g + SRC_WINDOW[0]) & (t <= r + DST_WINDOW[1])):
            in_src = g + SRC_WINDOW[0] <= t[n] <= g + SRC_WINDOW[1]
            in_dst = r + DST_WINDOW[0] <= t[n] <= r + DST_WINDOW[1]
            if not (in_src or in_dst):
                continue
            for k in range(ids.shape[1]):
                i = ids[n, k]
                if i < 0:
                    continue
                y_obj[n, k] = 1.0 if (in_src and i == s["src"]) or (in_dst and i == s["dst"]) else 0.0
    return dict(y_hold=y_hold, y_obj=y_obj, steps=kept), verdicts
