"""Greifen am Objekt erkennen: gegriffen ist, solange sich das Objekt bewegt und die Hand dabei am Objekt ist.

Unabhängig von der Griffart (Pinzettengriff, ganze Hand, ...) – im Gegensatz zur Erkennung über den
Daumen-Zeigefinger-Abstand (retarget.detect_grip).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vidlearn.video.hands import HandTrack
from vidlearn.video.objects import ObjectTrack


@dataclass
class ObjectGrip:
    closed: np.ndarray  # (N,) True = Objekt gegriffen (Zeitachse des HandTrack)
    segments: list[tuple[float, float, float]]  # (start_s, ende_s, versatz in Objektgrößen)
    speed: np.ndarray  # (N,) Objektgeschwindigkeit [Objektgrößen/s]
    near: np.ndarray  # (N,) Hand am Objekt
    rejected: int  # verworfene Bewegungsabschnitte (Hand nicht dran / zu kleiner Versatz)


def _smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    from vidlearn.video.retarget import gaussian_smooth

    return gaussian_smooth(x, sigma)


def _runs(mask):
    from vidlearn.video.retarget import _runs

    return _runs(mask)


def object_speed(t: np.ndarray, centers: np.ndarray, size: float, valid: np.ndarray | None = None) -> np.ndarray:
    """Geglättete Objektgeschwindigkeit [Objektgrößen/s] aus Boxmittelpunkten."""
    n = len(t)
    dt = float(np.median(np.diff(t))) if n > 1 else 1 / 30
    c = np.asarray(centers, float).copy()
    if valid is not None and not valid.all() and valid.any():
        for j in range(2):
            c[:, j] = np.interp(t, t[valid], c[valid, j])
    c = _smooth(c, 0.05 / dt)
    speed = np.r_[0.0, np.linalg.norm(np.diff(c, axis=0), axis=1) / dt] / size
    return _smooth(speed, 0.04 / dt)


def motion_onset(
    t: np.ndarray, speed: np.ndarray, move_speed: float = 0.6, rest_speed: float = 0.15, min_rest: float = 0.4
) -> float | None:
    """Beginn der ersten deutlichen Bewegung: erster Frame über `move_speed`, zurückverfolgt bis zum Anlaufen.
    Das Anlaufen ist erreicht, wenn das Objekt davor mindestens `min_rest` Sekunden unter `rest_speed` lag – kürzere
    Einbrüche (z. B. langsames, stockendes Absetzen) gehören noch zur Bewegung. None, wenn sich nichts deutlich bewegt."""
    above = np.flatnonzero(speed > move_speed)
    if len(above) == 0:
        return None
    i = above[0]
    start = i
    while i > 0:
        if speed[i - 1] > rest_speed:
            i -= 1
            start = i
            continue
        j = i - 1  # Ruhephase: wie lange?
        while j > 0 and speed[j - 1] <= rest_speed:
            j -= 1
        if t[i - 1] - t[j] + (t[1] - t[0] if len(t) > 1 else 0) >= min_rest or j == 0:
            break
        i = j  # kurzer Einbruch → weiter zurück
    return float(t[start])


def grip_from_object(
    hand: HandTrack,
    obj: ObjectTrack,
    move_speed: float = 0.6,  # Auslöser: so schnell [Objektgrößen/s] bewegt sich ein getragenes Objekt sicher
    rest_speed: float = 0.15,  # darunter ruht das Objekt; der Tragevorgang reicht vom Anlaufen bis zur Ruhe
    min_rest: float = 0.4,  # so lange muss es ruhen, damit der Tragevorgang endet [s] (langsames Absetzen zählt noch)
    min_duration: float = 0.3,  # [s]
    min_displacement: float = 0.6,  # Mindestversatz eines Tragevorgangs [Objektgrößen]
    near_dist: float = 1.0,  # Hand gilt als am Objekt, wenn ein Landmark ≤ near_dist Objektgrößen vom Objektrand entfernt ist
    lead: float = 0.1,  # Greifer etwas vor Bewegungsbeginn schließen [s]
    merge_gap: float = 1.0,  # Tragevorgänge mit kürzerer Pause (Hand bleibt am Objekt) zusammenfassen [s]
) -> ObjectGrip:
    if len(hand) != len(obj) or not np.allclose(hand.t, obj.t, atol=1e-3):
        raise ValueError("Hand- und Objektverfolgung haben unterschiedliche Zeitachsen (gleiche start/end/stride verwenden).")
    n = len(obj)
    dt = float(np.median(np.diff(obj.t))) if n > 1 else 1 / 30
    size = obj.size
    speed = object_speed(obj.t, obj.centers, size, obj.valid)
    c = obj.centers.astype(float)
    if not obj.valid.all() and obj.valid.any():
        for j in range(2):
            c[:, j] = np.interp(obj.t, obj.t[obj.valid], c[obj.valid, j])
    c = _smooth(c, 0.05 / dt)

    # Hand am Objekt: Abstand des nächsten Landmarks zur (vergrößerten) Objektbox
    near = np.zeros(n, bool)
    pts = hand.image_lm[:, :, :2] * [hand.width, hand.height]
    for i in np.flatnonzero(hand.valid):
        x, y, w, h = obj.boxes[i]
        dx = np.maximum(0, np.maximum(x - pts[i, :, 0], pts[i, :, 0] - (x + w)))
        dy = np.maximum(0, np.maximum(y - pts[i, :, 1], pts[i, :, 1] - (y + h)))
        near[i] = np.min(np.hypot(dx, dy)) <= near_dist * size
    # Hand kurz nicht erkannt (verdeckt/Bildrand) → Zustand der Nachbarn übernehmen
    for s, e in _runs(~hand.valid):
        if s > 0 and e < n and near[s - 1] and near[e]:
            near[s:e] = True

    # Doppelschwelle: "aktiv" = nicht in Ruhe (kurze Ruhephasen < min_rest zählen mit, z. B. langsames Absetzen);
    # ein aktiver Abschnitt zählt nur, wenn er eine schnelle Bewegung (Auslöser) enthält.
    active = speed > rest_speed
    for s, e in _runs(~active):
        if 0 < s and e < n and (e - s) * dt < min_rest:
            active[s:e] = True
    moving = np.zeros(n, bool)
    for s, e in _runs(active):
        if (speed[s:e] > move_speed).any():
            moving[s:e] = True

    # Kurze Pausen zwischen Tragevorgängen, in denen die Hand am Objekt bleibt, gehören zum selben Griff
    for s, e in _runs(~moving):
        if 0 < s and e < n and (e - s) * dt < merge_gap and near[s:e].all():
            moving[s:e] = True

    closed = np.zeros(n, bool)
    segments, rejected = [], 0
    lead_n = int(round(lead / dt))
    for s, e in _runs(moving):
        disp = np.linalg.norm(c[e - 1] - c[s]) / size
        path = np.sum(np.linalg.norm(np.diff(c[s:e], axis=0), axis=1)) / size if e - s > 1 else 0.0
        if (e - s) * dt < min_duration or max(disp, 0.5 * path) < min_displacement or near[s:e].mean() < 0.6:
            rejected += 1
            continue
        closed[max(0, s - lead_n) : e] = True
        segments.append((float(obj.t[max(0, s - lead_n)]), float(obj.t[e - 1]), float(disp)))
    return ObjectGrip(closed, segments, speed, near, rejected)


def grip_from_states(obj: ObjectTrack) -> ObjectGrip:
    """Greifphasen aus einer Zustandsfolge (object_states): "in der Hand" (state == -1) = gegriffen."""
    if obj.state is None:
        raise ValueError("ObjectTrack ohne Zustandsfolge – grip_from_object verwenden.")
    closed = obj.state == -1
    c = obj.centers
    size = obj.size
    segments = []
    for s, e in _runs(closed):
        segments.append((float(obj.t[s]), float(obj.t[e - 1]), float(np.linalg.norm(c[min(e, len(c) - 1)] - c[max(s - 1, 0)]) / size)))
    n = len(obj)
    return ObjectGrip(closed, segments, np.zeros(n), np.zeros(n, bool), 0)
