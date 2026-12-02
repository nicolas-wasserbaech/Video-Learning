"""Zeitverzögerte Schnitte: Die neue Einstellung wiederholt ein Stück der Handlung aus einer anderen Perspektive.

Beispiel TT2: Kamera 2 zeigt, wie das Messer neben die Tasse gelegt wird (Ruhe bei 9,6 s); der Schnitt (12,7 s) geht
zurück in Kamera 1, die das Tragen und Ablegen noch einmal zeigt (Ruhe bei 15,4 s). Ohne Erkennung entsteht ein
zweiter Schritt, und der Roboter wiederholt die Bewegung.

Erkannt wird eine Wiederholung nur mit zwei Belegen:
- **doppeltes Ereignis:** Ein Objekt wird vor dem Schnitt abgelegt (die Hand löst sich) und kommt zur Ruhe; gleich
  nach dem Schnitt ist dasselbe Objekt (gemeinsame Zuordnung der Tragephasen) wieder in der Hand und kommt erneut
  zur Ruhe. In einer durchgehenden Szene ist das kaum möglich. Der Abstand der beiden Ruhezeitpunkte ist die Länge
  der Wiederholung d.
- **gleiche Bewegung:** Das Tempo der Hand in 3D (unabhängig von der Kamerarichtung) und ihre metrische Öffnung
  stimmen über [Schnitt − d, Schnitt] und [Schnitt, Schnitt + d] überein (normierte Kreuzkorrelation).

Bewegung allein trennt nicht: Bei kurzen Fenstern erreichen auch durchgehende Schnitte hohe Werte (Video_8, TT14).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REPLAY_MAX = 8.0  # längste Wiederholung [s]
REPLAY_MIN = 0.5  # kürzeste [s]
MOTION_MIN = 0.5  # Mindest-Übereinstimmung der Bewegung (TT2: 0,67; TT6 mit Finger-Maske 0,40 – Länge falsch geschätzt)
DELAY_SEARCH = 1.5  # Verzögerung im Umkreis des Startwerts aus den Ereignissen suchen [s]


@dataclass
class Replay:
    shot: int  # Index der Einstellung (in den ursprünglichen Einstellungen), die mit der Wiederholung beginnt
    t_cut: float  # Schnittzeitpunkt [s]
    delay: float  # Länge der Wiederholung [s]
    motion: float  # Übereinstimmung der Bewegung
    note: str = ""


def _profile(hand, a: int, b: int):
    """(Zeiten, 3D-Tempo, Handöffnung, gültig) der Hand in [a, b). Tempo aus der Handbahn im Kameraraum (Tiefe aus der
    Handgröße, Bildwinkel geschätzt – der Betrag ist von der Kamerarichtung unabhängig, ein Maßstabsfehler stört die
    Korrelation nicht)."""
    from scipy.ndimage import gaussian_filter1d

    from vidlearn.video.geometry import Intrinsics, lift_track
    from vidlearn.video.hands import INDEX_TIP, THUMB_TIP

    t = hand.t[a:b]
    if b - a < 5:
        return None
    lifted = lift_track(hand, Intrinsics.from_fov(hand.width, hand.height, 65.0))
    p = lifted.grasp_cam[a:b]
    v = hand.valid[a:b] & np.isfinite(p).all(1)
    if v.sum() < 5:
        return None
    dt = float(np.median(np.diff(hand.t))) if len(hand.t) > 1 else 1 / 30
    pos = gaussian_filter1d(np.stack([np.interp(t, t[v], p[v, j]) for j in range(3)], 1), 0.1 / dt, axis=0)
    speed = np.r_[0.0, np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt]
    ap = np.linalg.norm(hand.world_lm[a:b, THUMB_TIP] - hand.world_lm[a:b, INDEX_TIP], axis=1)
    ap = gaussian_filter1d(np.interp(t, t[v], ap[v]), 0.05 / dt)
    return t, speed, ap, v


def _ncc(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 1e-9 else 0.0


def motion_match(hand, ranges, k: int, d: float) -> float | None:
    """Übereinstimmung der Handbewegung über die letzten d s vor dem Schnitt k und die ersten d s danach."""
    (a0, b0), (a1, b1) = ranges[k - 1], ranges[k]
    p0, p1 = _profile(hand, a0, b0), _profile(hand, a1, b1)
    if p0 is None or p1 is None:
        return None
    t0, s0, ap0, v0 = p0
    t1, s1, ap1, v1 = p1
    c = float(hand.t[a1])
    m0, m1 = t0 >= c - d, t1 < c + d
    n = int(min(m0.sum(), m1.sum()))
    if n < 6:
        return None
    w = v0[m0][-n:] & v1[m1][:n]
    if w.mean() < 0.5:  # zu wenig Hand in beiden Fenstern
        return None
    return 0.5 * _ncc(s0[m0][-n:], s1[m1][:n]) + 0.5 * _ncc(ap0[m0][-n:], ap1[m1][:n])


def detect_replays(hand, ranges: list[tuple[int, int]], carries: list, assign: list[int]) -> list[Replay]:
    """Wiederholungen an den Schnitten (siehe Moduldoku). carries: Tragephasen (carries.Carry) zu den Einstellungen
    `ranges`, assign: Objekt je Tragephase (carries.link_carries)."""
    out = []
    t = hand.t
    for k in range(1, len(ranges)):
        c = float(t[ranges[k][0]])
        best = None
        for i, ck in enumerate(carries):
            # vor dem Schnitt abgelegt (Hand gelöst) und zur Ruhe gekommen, nicht länger als REPLAY_MAX zuvor
            if ck.shot != k - 1 or ck.t_release is None or ck.t_release > c - 0.05 or ck.t_stop is None:
                continue
            if ck.t_stop < c - REPLAY_MAX:
                continue
            for j, cn in enumerate(carries):
                # nach dem Schnitt: dasselbe Objekt wieder in der Hand (gehalten, am Schnitt oder in der Wiederholung
                # gegriffen – TT2: das Verweilen der Hand beim Absenken zählt als Greifen) und erneut zur Ruhe gekommen
                if cn.shot != k or assign[j] != assign[i] or cn.t_stop is None or cn.t_stop < c - 0.05:
                    continue
                d_ev = float(cn.t_stop - ck.t_stop)  # Startwert aus den Ereignissen (Ruhezeitpunkte ungenau, TT2 ±1 s)
                if not REPLAY_MIN - DELAY_SEARCH <= d_ev <= REPLAY_MAX + DELAY_SEARCH:
                    continue
                # die Bewegung legt die Verzögerung fest: beste Übereinstimmung im Umkreis des Startwerts
                found = []
                for d in np.arange(max(REPLAY_MIN, d_ev - DELAY_SEARCH), min(REPLAY_MAX, d_ev + DELAY_SEARCH) + 1e-6, 0.25):
                    if cn.t_grasp is not None and cn.t_grasp > c + d - 0.3:
                        continue  # gegriffen erst nach dem Ende der vermuteten Wiederholung
                    m = motion_match(hand, ranges, k, float(d))
                    if m is not None:
                        found.append((m, float(d)))
                if not found:
                    continue
                m, d = max(found)
                if m < MOTION_MIN:
                    continue
                if best is None or m > best.motion:
                    best = Replay(k, c, d, m, f"Objekt {assign[i]}: Ruhe {ck.t_stop:.2f} s vor, {cn.t_stop:.2f} s nach dem "
                                              f"Schnitt, Bewegung {m:.2f}")  # fmt: skip
        if best is not None:
            out.append(best)
    return out


def split_for_replays(ranges: list[tuple[int, int]], groups: list[int] | None, t: np.ndarray,
                      replays: list[Replay]) -> tuple[list[tuple[int, int]], list[int], set[int]]:  # fmt: skip
    """Einstellungen mit Wiederholung teilen: [Schnitt, Schnitt + d) = Wiederholung (übersprungen), danach die
    Fortsetzung (gleiche Kamera). Gibt (Einstellungen, Kameragruppen, Indizes der Wiederholungsteile) zurück."""
    groups = list(groups) if groups is not None else list(range(len(ranges)))
    by_shot = {r.shot: r for r in replays}
    new_r, new_g, skip = [], [], set()
    for si, (a, b) in enumerate(ranges):
        r = by_shot.get(si)
        if r is None:
            new_r.append((a, b))
            new_g.append(groups[si])
            continue
        j = int(np.searchsorted(t, r.t_cut + r.delay))
        j = min(max(j, a + 1), b)
        skip.add(len(new_r))
        new_r.append((a, j))
        new_g.append(groups[si])
        if j < b:
            new_r.append((j, b))
            new_g.append(groups[si])
    return new_r, new_g, skip
