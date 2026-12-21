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
    t: np.ndarray,
    speed: np.ndarray,
    move_speed: float = 0.6,
    rest_speed: float = 0.15,
    min_rest: float = 0.4,
    centers: np.ndarray | None = None,
    size: float | None = None,
    min_disp: float = 0.5,
) -> float | None:
    """Beginn der ersten deutlichen Bewegung: erster Frame über `move_speed`, zurückverfolgt bis zum Anlaufen.
    Das Anlaufen ist erreicht, wenn das Objekt davor mindestens `min_rest` Sekunden unter `rest_speed` lag – kürzere
    Einbrüche (z. B. langsames, stockendes Absetzen) gehören noch zur Bewegung. Mit centers/size zählt nur eine
    Bewegung, die das Objekt um mindestens `min_disp` Objektgrößen verschiebt – ein kurzer Stups mit dem Finger
    nicht. None, wenn sich nichts deutlich bewegt."""
    above = np.flatnonzero(speed > move_speed)
    if len(above) == 0:
        return None
    if centers is not None and size:
        k = 0
        while k < len(above):
            i = above[k]
            onset = _walk_back(t, speed, i, rest_speed, min_rest)
            end = i
            while end + 1 < len(speed) and speed[end + 1] > rest_speed:
                end += 1
            j0 = int(np.searchsorted(t, onset))
            later = centers[min(len(centers) - 1, end + max(1, int(0.3 / max(t[1] - t[0], 1e-3)))) ]
            if np.linalg.norm(later - centers[j0]) / size >= min_disp:
                return onset
            k = int(np.searchsorted(above, end + 1))
        return None
    return _walk_back(t, speed, above[0], rest_speed, min_rest)


def _walk_back(t: np.ndarray, speed: np.ndarray, i: int, rest_speed: float, min_rest: float) -> float:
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


PALM = (0, 5, 9, 13, 17)  # Handgelenk + Fingergrundgelenke: starrer Teil der Hand (Fingerbewegung stört nicht)


def palm_speed(hand: HandTrack, size: float) -> np.ndarray:
    """Geschwindigkeit des Handtellers im Bild [Objektgrößen/s] (Lücken interpoliert, leicht geglättet)."""
    p = hand.image_lm[:, list(PALM), :2].mean(1) * [hand.width, hand.height]
    if hand.valid.sum() >= 2:
        for j in range(2):
            p[:, j] = np.interp(hand.t, hand.t[hand.valid], p[hand.valid, j])
    dt = float(np.median(np.diff(hand.t))) if len(hand) > 1 else 1 / 30
    return _smooth(np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1) / dt] / size, 0.05 / dt)


DWELL_SPEED = 0.5  # darunter ruht der Handteller [Objektgrößen/s]
LEAVE_SPEED = 0.6  # darüber bewegt er sich vom Objekt weg (Mindestwert)
HOLD_FACTOR = 2.0  # … bzw. so viel schneller als beim Halten
HOLD_WINDOW = 0.4  # Zeitfenster [s] für die Unruhe beim Halten


def contact_grasp_time(t: np.ndarray, palm_v: np.ndarray, onset: float, lo: float, dwell_speed: float = DWELL_SPEED,
                       max_back: float = 2.0, lift_window: float = 1.0) -> float:
    """Aufnahme = Mitte der Ruhephase der Hand am Objekt vor dem Bewegungsbeginn (Hand kommt an, Finger schließen,
    dann geht es los). Die Hand ruckt oft schon kurz vor dem eigentlichen Anheben – daher wird das Ende der
    Ruhephase bis `lift_window` s vor dem Bewegungsbeginn gesucht. Ohne erkennbare Ruhephase: Bewegungsbeginn."""
    i0 = min(int(np.searchsorted(t, onset)), len(t) - 1)
    j = i0
    while j > 0 and t[j] > onset - lift_window and palm_v[j] >= dwell_speed:
        j -= 1
    if palm_v[j] >= dwell_speed:
        return onset
    k = j
    while k > 0 and t[k - 1] >= max(lo, onset - max_back) and palm_v[k - 1] < dwell_speed:
        k -= 1
    return float(0.5 * (t[k] + onset))


def contact_release_time(t: np.ndarray, palm_v: np.ndarray, rest: float, hi: float, dwell_speed: float = DWELL_SPEED,
                         leave_speed: float = LEAVE_SPEED, max_fwd: float = 3.0, min_frames: int = 3,
                         fallback: float | None | str = "rest") -> float | None:  # fmt: skip
    """Ablage = Moment, in dem sich die Hand vom abgestellten Objekt wegbewegt (Hand lässt los). Beim Abstellen ist
    die Hand selbst oft noch in Bewegung – erst muss sie am Objekt zur Ruhe kommen, dann zählt das Wegbewegen.
    "Wegbewegen" ist relativ zur Unruhe der Hand beim Halten: schneller als HOLD_FACTOR × ihr Median beim Halten,
    mindestens `leave_speed` (manche Hände zucken beim Halten, andere lösen sich sehr langsam).
    Ohne erkennbares Wegbewegen: `fallback` (Standard: Zeitpunkt, an dem das Objekt zur Ruhe kam; None = nicht
    gefunden)."""
    none = rest if fallback == "rest" else fallback
    i = int(np.searchsorted(t, rest))
    stop = min(hi, rest + max_fwd)
    while i < len(t) and t[i] <= stop and palm_v[i] >= dwell_speed:
        i += 1
    if i >= len(t):
        return none
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30
    hold = palm_v[i : i + max(3, int(round(HOLD_WINDOW / dt)))]
    thr = max(leave_speed, HOLD_FACTOR * float(np.median(hold)))
    while i + min_frames <= len(t) and t[i] <= stop:
        if (palm_v[i : i + min_frames] > thr).all():
            return float(t[i])
        i += 1
    return none


OPEN_DELTA = 0.02  # Hand öffnet sich: Daumen–Zeigefinger um so viel weiter als beim Halten [m, Welt-Landmarks]
OPEN_FRAMES = 3  # … so viele Bilder in Folge
OPEN_REF = 0.3  # Halteöffnung = Median im Zeitfenster [s] ab dem Zur-Ruhe-Kommen
OPEN_NEAR = 0.5  # … und dabei noch eine Landmarke höchstens so viele Objektgrößen vom abgestellten Objekt


def hand_opening_time(hand: HandTrack, rest: float, hi: float, box: np.ndarray, size: float,
                      delta: float = OPEN_DELTA, max_fwd: float = 3.0, min_frames: int = OPEN_FRAMES) -> float | None:  # fmt: skip
    """Ablage = die Hand öffnet sich am abgestellten Objekt (Finger lassen los). Langsames Loslassen bewegt den
    Handteller kaum – das Wegbewegen (contact_release_time) findet es nicht, die Öffnung der Finger schon (TT16, T21:
    Daumen–Zeigefinger 4 → 6–10 cm zum annotierten Loslassen). Gemessen in den metrischen Welt-Landmarks, also
    unabhängig von Objektgröße und Kamera. Zeitpunkt = Beginn des Öffnens; nur wenn dabei noch eine Landmarke am
    Objekt (`box` = x, y, w, h im Bild) ist – eine Hand, die sich fern vom Objekt öffnet, greift schon nach dem
    nächsten (Video_20). Ohne solches Öffnen: None."""
    t = hand.t
    if hand.world_lm is None or box is None or not np.isfinite(box).all():
        return None
    pinch = np.linalg.norm(hand.world_lm[:, 4] - hand.world_lm[:, 8], axis=1)
    ok = hand.valid & np.isfinite(pinch)
    ref = ok & (t >= rest) & (t <= rest + OPEN_REF)
    if ref.sum() < 2:
        return None
    base = float(np.median(pinch[ref]))
    up = ok & (pinch > base + delta)
    stop = min(hi, rest + max_fwd)
    x0, y0, w, h = box
    for i in np.flatnonzero((t > rest) & (t <= stop)):
        if i + min_frames > len(t) or not up[i : i + min_frames].all():
            continue
        j = i  # Beginn des Öffnens
        while j > 0 and t[j - 1] > rest and ok[j - 1] and pinch[j - 1] > base + delta / 3:
            j -= 1
        p = hand.image_lm[j, :, :2] * [hand.width, hand.height]
        dx = np.maximum(0.0, np.maximum(x0 - p[:, 0], p[:, 0] - (x0 + w)))
        dy = np.maximum(0.0, np.maximum(y0 - p[:, 1], p[:, 1] - (y0 + h)))
        if float(np.hypot(dx, dy).min()) <= OPEN_NEAR * size:
            return float(t[j])
        return None  # (erstes Öffnen fern vom Objekt: die Hand hat es schon verlassen)
    return None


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
