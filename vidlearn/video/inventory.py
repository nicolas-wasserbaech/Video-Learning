"""Laufende Bestandsaufnahme: Welche Plätze sind in jedem Bild belegt, und wann kommt oder geht dort ein Gegenstand?

Die Objekterkennung sieht viele Gegenstände in jedem Bild, auch gleich aussehende nebeneinander. Verfolgt man ihre *Plätze* (ohne den Schwenk
der Kamera, camera_motion.py), bleiben gleiche Exemplare auseinanderzuhalten: Jedes liegt an seinem Platz, bis es jemand wegnimmt.
Zwei Anwendungen:

- `split_steps`: Liegen nach einem gelernten Schritt zwei gleich große Gegenstände neu und dauerhaft da, die vorher beide fehlten, waren es
  zwei Schritte – eine Hand hat sie nacheinander gebracht (YT23: fünf Dosen in zwei "Schritten").
- `in_sight`: Die Vorschau zeichnet nur Kästen, an denen wirklich etwas erkannt wird.

Als alleinige Quelle für Schritte taugt die Bestandsaufnahme nicht (Verdeckung, Aussetzer der Erkennung: rund die Hälfte der Ankünfte und
Abgänge ist keine annotierte) – das bleibt Sache des Gremiums (understand/apply.py)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WINDOW = 1.0  # Belegung vor und nach einem Zeitpunkt über so lange vergleichen [s]
SMALL = 0.35  # größere Erkennungen (Anteil der Bildbreite) sind Möbel oder Personen
SURE, WEAK = 0.2, 0.1  # Sicherheit, ab der eine Erkennung einen Platz begründet bzw. noch als belegt zählt
MIN_SEEN = 1.0  # ein Platz muss mindestens so lange belegt gesehen werden [s]
EMPTY, FULL = 0.15, 0.5  # Ankunft: vorher höchstens, nachher mindestens so oft belegt (Anteil der Bilder)
STAYS, WAS_EMPTY = 0.8, 0.05  # Teilen: beide Gegenstände bleiben so oft sichtbar, beide Plätze waren vorher so leer
CHECK = 3.0  # … geprüft über höchstens so lange vor bzw. nach dem Schritt [s]
SAME_SIZE = 1.4  # … und sind höchstens um diesen Faktor verschieden groß
LET_GO = 0.7  # losgelassen wird meist so lange nach dem Erscheinen am neuen Platz [s]
NEXT_GRASP = 0.5  # nächster Griff frühestens so lange nach dem Loslassen [s]
SIGHT, SIGHT_IOU = 1.0, 0.4  # Anzeige: so nah an einer Erkennung (Zeit [s], Überdeckung) gilt ein Gegenstand als im Blick


def ious(boxes: np.ndarray, box) -> np.ndarray:
    lo = np.maximum(boxes[:, :2], box[:2])
    hi = np.minimum(boxes[:, :2] + boxes[:, 2:], np.asarray(box[:2]) + box[2:])
    inter = np.prod(np.clip(hi - lo, 0, None), axis=1)
    return inter / np.maximum(np.prod(boxes[:, 2:], axis=1) + box[2] * box[3] - inter, 1e-9)


def calm_boxes(dets) -> np.ndarray:
    """Boxen aller Erkennungen ohne den Schwenk der Kamera."""
    return dets.box if dets.cam is None or not len(dets.box) else dets.cam.boxes(dets.box, dets.frame)


@dataclass
class Spot:
    """Platz, an dem ein Gegenstand liegt oder lag (Box ohne den Schwenk der Kamera, d. h. wie im ersten Bild der Einstellung)."""

    box: np.ndarray
    shot: int
    seen: np.ndarray  # je Bild der Einstellung: sicher belegt
    maybe: np.ndarray  # … möglicherweise belegt (schwache oder verschobene Erkennung)
    rows: np.ndarray  # zugehörige Erkennungen


def spots(dets, ranges, width: int, rows: np.ndarray | None = None) -> list[Spot]:
    """Alle Plätze je Einstellung, sicherste Erkennung zuerst. rows: nur diese Erkennungen begründen Plätze (z. B. eine Begriffsgruppe)."""
    boxes, out = calm_boxes(dets), []
    dt = float(np.median(np.diff(dets.t))) if len(dets.t) > 1 else 1 / 30
    for si, (a, b) in enumerate(ranges):
        here = (dets.frame >= a) & (dets.frame < b)
        any_ = np.flatnonzero(here & (dets.score >= WEAK))
        ok = here & (dets.score >= SURE) & (np.sqrt(np.prod(dets.box[:, 2:], axis=1)) < SMALL * width)
        if rows is not None:
            ok &= np.isin(np.arange(len(ok)), rows)
        m = np.flatnonzero(ok)
        m = m[np.argsort(-dets.score[m], kind="stable")]
        free = np.ones(len(m), bool)
        for k, i in enumerate(m):
            if not free[k]:
                continue
            v = ious(boxes[m], boxes[i])
            same = m[free & (v > 0.5)]
            free &= v <= 0.4
            if len(np.unique(dets.frame[same])) * dt < MIN_SEEN:
                continue
            p = np.median(boxes[same], axis=0)
            v = ious(boxes[any_], p)
            seen, maybe = np.zeros(b - a, bool), np.zeros(b - a, bool)
            seen[dets.frame[any_[v > 0.45]] - a] = True
            maybe[dets.frame[any_[v > 0.25]] - a] = True
            out.append(Spot(p, si, seen, maybe, same))
    return out


def arrivals(spot: Spot, t: np.ndarray) -> list[float]:
    """Zeitpunkte, ab denen der Platz belegt ist, nachdem er leer war (t: Zeitachse der Einstellung)."""
    n = len(t)
    if n < 6:
        return []
    dt = float(np.median(np.diff(t)))
    w, edge = max(int(WINDOW / dt), 3), int(0.5 / dt)
    full, some = np.r_[0, np.cumsum(spot.seen)], np.r_[0, np.cumsum(spot.maybe)]
    j = np.arange(max(edge, 1), n - max(edge, 1))
    if not len(j):
        return []
    lo, hi = np.maximum(j - w, 0), np.minimum(j + w, n)
    before, after = (some[j] - some[lo]) / (j - lo), (full[hi] - full[j]) / (hi - j)
    gain = np.where((before <= EMPTY) & (after >= FULL), after - before, 0.0)
    hit = np.flatnonzero(gain > 0)
    runs = np.split(hit, np.flatnonzero(np.diff(hit) > max(edge, 1)) + 1) if len(hit) else []
    return [float(t[j[r[np.argmax(gain[r])]]]) for r in runs]


def _share(flags: np.ndarray, t: np.ndarray, lo: float, hi: float) -> float | None:
    m = (t >= lo) & (t <= hi)
    return float(flags[m].mean()) if m.sum() >= 5 else None


def split_steps(steps: list[dict], dets, ranges, width: int) -> tuple[list[dict], list[int]]:
    """Schritte teilen, in denen nacheinander mehrere gleich große Gegenstände dazukommen und liegen bleiben. Gibt (Schritte, Nummer des
    ursprünglichen Schritts je Schritt) zurück; geteilte tragen "geteilt": True."""
    if dets is None or not len(dets.box):
        return steps, list(range(len(steps)))
    all_ = [(sp, dets.t[a:b], arrivals(sp, dets.t[a:b])) for sp in spots(dets, ranges, width) for a, b in [ranges[sp.shot]]]
    out, owner = [], []
    for k, st in enumerate(steps):
        if "umzug" in st:  # schon einzeln verfolgt (movers.py)
            out.append(st)
            owner.append(k)
            continue
        g, r = st["t_grasp"], st["t_release"]
        si = next((i for i, (a, b) in enumerate(ranges) if dets.t[a] <= g and r <= dets.t[b - 1]), None)
        after = min(steps[k + 1]["t_grasp"] if k + 1 < len(steps) else np.inf, r + CHECK)
        new = []
        for sp, t, times in all_ if si is not None else []:
            if sp.shot != si:
                continue
            for ta in times:
                if not g + 0.2 < ta < r + LET_GO:
                    continue
                here = _share(sp.seen, t, max(ta + 0.3, min(r, after - 1.0)), max(after, r + 0.6))
                was = _share(sp.maybe, t, g - CHECK, g + 0.2)
                if here is not None and was is not None and here >= STAYS and was <= WAS_EMPTY:
                    new.append((ta, sp.box))
        kept: list = []
        for ta, box in sorted(new, key=lambda x: x[0]):
            ratio = np.sqrt(np.prod(box[2:]) / np.prod(kept[-1][1][2:])) if kept else 1.0
            if kept and (ta - kept[-1][0] < 1.0 or ious(kept[-1][1][None], box)[0] > 0.05 or not 1 / SAME_SIZE < ratio < SAME_SIZE):
                continue
            kept.append((ta, box))
        start, parts = g, []
        for (ta, _), (tb, _) in zip(kept, kept[1:]):
            end = min(ta + LET_GO, tb - 0.6)
            if end - start < 0.3:
                continue
            parts.append((start, end))
            start = min(end + NEXT_GRASP, tb - 0.3)
        parts.append((start, r))
        for lo, hi in parts:
            out.append({**st, "t_grasp": round(float(lo), 3), "t_release": round(float(hi), 3)} | ({"geteilt": True} if len(parts) > 1 else {}))
            owner.append(k)
    return out, owner


def in_sight(dets, obj) -> np.ndarray:
    """Je Bild und Gegenstand: Liegt an seiner Box (±SIGHT s) irgendeine Erkennung? Für die Anzeige – ein Gegenstand, der erst später ins Bild
    kommt oder dessen Platz geraten ist, bekommt vorher keinen Kasten."""
    tracks = obj.obj_boxes if obj.obj_state is not None else obj.boxes[:, None]
    n, m = tracks.shape[:2]
    hit = np.zeros((n, m), bool)
    for f in range(n):
        rows = np.flatnonzero(dets.frame == f)
        if len(rows):
            hit[f] = [bool((ious(dets.box[rows], tracks[f, i]) >= SIGHT_IOU).any()) for i in range(m)]
    dt = float(np.median(np.diff(dets.t))) if len(dets.t) > 1 else 1 / 30
    w = np.ones(2 * int(round(SIGHT / dt)) + 1)
    return np.stack([np.convolve(hit[:, i].astype(float), w)[len(w) // 2 :][:n] > 0 for i in range(m)], axis=1)
