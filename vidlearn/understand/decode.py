"""B1: physikalisch beschränkte Dekodierung – aus den Netz-Ausgaben je Bild ganze Schritte machen.

Zwei Zustände (Hand frei / hält ein Objekt), Viterbi über den Clip: Wechsel kosten SWITCH (gelernt auf den
Trainingsclips, nicht von Hand gesetzt; `choose_by_steps`), Tragephasen kürzer als MIN_CARRY und Pausen kürzer als MIN_GAP gibt es nicht.
Je Schritt dann das Objekt: Ausgangsspur = Spur mit der größten Summe p(Objekt der Handlung) kurz vor/nach dem Greifen,
Zielspur entsprechend um das Ablegen."""
from __future__ import annotations

import numpy as np

SRC_WINDOW = (-2.0, 1.0)
DST_WINDOW = (-1.0, 2.0)


def viterbi_hold(p: np.ndarray, switch: float, eps: float = 1e-4) -> np.ndarray:
    """Beste Zustandsfolge (0 frei, 1 hält) für Wahrscheinlichkeiten p je Bild; Wechselkosten switch [nats]."""
    p = np.clip(p, eps, 1 - eps)
    e = np.stack([np.log(1 - p), np.log(p)], 1)
    T = len(p)
    score = e[0].copy()
    back = np.zeros((T, 2), int)
    for i in range(1, T):
        stay = score
        cross = score[::-1] - switch
        back[i] = np.where(stay >= cross, [0, 1], [1, 0])
        score = np.maximum(stay, cross) + e[i]
    s = np.zeros(T, int)
    s[-1] = int(np.argmax(score))
    for i in range(T - 1, 0, -1):
        s[i - 1] = back[i, s[i]]
    return s


def viterbi_grid(p: np.ndarray, switches, eps: float = 1e-4) -> np.ndarray:
    """viterbi_hold für viele Wechselkosten auf einmal, Ergebnis (len(switches), T) – für die Wahl der Dekodier-Werte."""
    p = np.clip(p, eps, 1 - eps)
    x, sw = np.log(p) - np.log(1 - p), np.asarray(switches, float)  # nur der Unterschied hält − frei zählt
    T, n = len(p), len(sw)
    free, hold = np.zeros(n), np.full(n, x[0])
    keep = np.ones((T, 2, n), bool)  # Zustand kommt aus demselben Zustand
    for i in range(1, T):
        a, b = hold - sw, free - sw
        keep[i] = free >= a, hold >= b
        free, hold = np.maximum(free, a), np.maximum(hold, b) + x[i]
    s = np.zeros((n, T), int)
    s[:, -1] = hold > free
    for i in range(T - 1, 0, -1):
        s[:, i - 1] = np.where(keep[i, s[:, i], np.arange(n)], s[:, i], 1 - s[:, i])
    return s


def segments(t: np.ndarray, state: np.ndarray, min_carry: float, min_gap: float) -> list[list[float]]:
    segs, i = [], 0
    while i < len(state):
        if state[i]:
            j = i
            while j < len(state) and state[j]:
                j += 1
            segs.append([float(t[i]), float(t[j - 1])])
            i = j
        else:
            i += 1
    merged: list[list[float]] = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= min_gap + 1e-6:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [s for s in merged if s[1] - s[0] >= min_carry]


def decode_steps(t: np.ndarray, p_hold: np.ndarray, p_obj: np.ndarray, ids: np.ndarray, params: dict) -> list[dict]:
    """Schritte {t_grasp, t_release, src, dst} aus den Netz-Ausgaben eines Clips."""
    st = viterbi_hold(p_hold, params["switch"])
    out = []
    for g, r in segments(t, st, params["min_carry"], params["min_gap"]):
        out.append({"t_grasp": g, "t_release": r, "src": _pick(t, p_obj, ids, g + SRC_WINDOW[0], g + SRC_WINDOW[1]),
                    "dst": _pick(t, p_obj, ids, r + DST_WINDOW[0], r + DST_WINDOW[1])})  # fmt: skip
    return out


def _pick(t, p_obj, ids, a, b) -> int:
    m = (t >= a) & (t <= b)
    acc: dict[int, float] = {}
    for n in np.flatnonzero(m):
        for s in range(ids.shape[1]):
            if ids[n, s] >= 0:
                acc[int(ids[n, s])] = acc.get(int(ids[n, s]), 0.0) + float(p_obj[n, s])
    return max(acc, key=acc.get) if acc else -1
