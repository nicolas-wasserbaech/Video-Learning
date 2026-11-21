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
