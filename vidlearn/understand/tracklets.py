"""A1: Objekt-Kandidaten ohne Regeln – Erkennungen (YOLOE, alle Bilder) je Einstellung zu Spuren verketten.

Bewusst einfach und ohne Physik: gleiche Stelle bzw. überlappende Box in aufeinanderfolgenden Bildern = dieselbe Spur
(Zuordnung je Bild über die Ungarische Methode, Lücken bis GAP_MAX). Ob und wann eine Spur getragen wird, entscheidet
später das Netz; ein getragenes Objekt wird in der Hand oft nicht erkannt und taucht am Ablageort als neue Spur auf –
das ist gewollt (Ansicht vorher / nachher wie bei den Tragephasen)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GAP_MAX = 1.0  # so lange darf eine Spur unerkannt sein [s]
IOU_MIN = 0.2  # Mindestüberlappung für die Fortsetzung …
CENTER_MAX = 0.5  # … oder Mittelpunktabstand höchstens so viele Boxgrößen
SIZE_RATIO = 2.0  # Größenänderung je Schritt höchstens so viel
LABEL_COST = 0.2  # Aufschlag, wenn die Begriffsgruppe wechselt (Gruppen flackern bei ähnlichen Objekten)
MIN_SEEN = 0.3  # kürzere Spuren verwerfen [s erkannt]
MAX_HANDS = 4.0  # größere Boxen (Person, Tisch, Arm) sind keine Kandidaten [Handgrößen, altes Maß]
MIN_SCORE = 0.03


@dataclass
class Tracklet:
    shot: int
    frames: np.ndarray  # (n,) Bildindizes (Zeitachse der Handspur), aufsteigend
    boxes: np.ndarray  # (n, 4) x, y, w, h [px]
    scores: np.ndarray  # (n,)
    labels: np.ndarray  # (n,) Begriffsgruppe

    @property
    def label(self) -> int:
        """Häufigste Begriffsgruppe (score-gewichtet)."""
        if not len(self.labels):
            return -1
        u = np.unique(self.labels)
        w = [float(self.scores[self.labels == x].sum()) for x in u]
        return int(u[int(np.argmax(w))])

    @property
    def size(self) -> float:
        return float(np.median(np.sqrt(self.boxes[:, 2] * self.boxes[:, 3])))

    def box_at(self, f: int, max_gap: int) -> np.ndarray | None:
        """Box in Bild f (linear interpoliert in Lücken ≤ max_gap, sonst None)."""
        i = int(np.searchsorted(self.frames, f))
        if i < len(self.frames) and self.frames[i] == f:
            return self.boxes[i]
        if i == 0 or i == len(self.frames):
            return None
        f0, f1 = self.frames[i - 1], self.frames[i]
        if f1 - f0 > max_gap:
            return None
        w = (f - f0) / (f1 - f0)
        return (1 - w) * self.boxes[i - 1] + w * self.boxes[i]


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU zwischen Boxen a (n,4) und b (m,4) im Format x, y, w, h."""
    ax0, ay0, ax1, ay1 = a[:, 0, None], a[:, 1, None], (a[:, 0] + a[:, 2])[:, None], (a[:, 1] + a[:, 3])[:, None]
    bx0, by0, bx1, by1 = b[None, :, 0], b[None, :, 1], (b[:, 0] + b[:, 2])[None], (b[:, 1] + b[:, 3])[None]
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    inter = iw * ih
    union = a[:, 2, None] * a[:, 3, None] + b[None, :, 2] * b[None, :, 3] - inter
    return inter / np.maximum(union, 1e-6)


def _assign(cost: np.ndarray) -> list[tuple[int, int]]:
    try:
        from scipy.optimize import linear_sum_assignment

        big = 1e6  # unzulässige Paare: großer, endlicher Wert (sonst "infeasible"), danach verworfen
        r, c = linear_sum_assignment(np.where(np.isfinite(cost), cost, big))
        return [(int(i), int(j)) for i, j in zip(r, c) if np.isfinite(cost[i, j])]
    except ImportError:  # gierig
        out, used_r, used_c = [], set(), set()
        for k in np.argsort(cost, axis=None):
            i, j = np.unravel_index(k, cost.shape)
            if np.isfinite(cost[i, j]) and i not in used_r and j not in used_c:
                out.append((int(i), int(j))); used_r.add(i); used_c.add(j)  # fmt: skip
        return out


def frame_index(t: np.ndarray, dets) -> np.ndarray:
    """Bildindex (Zeitachse t der Handspur) je Erkennung; −1, wenn kein Bild auf ±20 ms passt."""
    td = dets.t[dets.frame]
    f = np.clip(np.searchsorted(t, td - 0.01), 0, len(t) - 1)
    return np.where(np.abs(t[f] - td) < 0.02, f, -1)


def build_tracklets(t: np.ndarray, dets, ranges: list[tuple[int, int]], hand_size: float) -> list[Tracklet]:
    """Spuren je Einstellung. t = Zeitachse der Handspur, ranges = Einstellungen als Bildbereiche,
    hand_size = Handgröße [px] (Größenschranke)."""
    f_of = frame_index(t, dets)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30
    gap = max(1, int(round(GAP_MAX / dt)))
    size = np.sqrt(dets.box[:, 2] * dets.box[:, 3])
    keep = (f_of >= 0) & (size <= MAX_HANDS * hand_size) & (dets.score >= MIN_SCORE)
    by_frame: dict[int, list[int]] = {}
    for j in np.flatnonzero(keep):
        by_frame.setdefault(int(f_of[j]), []).append(int(j))
    out: list[Tracklet] = []
    for si, (a, b) in enumerate(ranges):
        tracks: list[dict] = []  # offene Spuren: frames, idx
        done: list[dict] = []
        for f in range(a, b):
            js = by_frame.get(f, [])
            live = [tr for tr in tracks if f - tr["frames"][-1] <= gap]
            done += [tr for tr in tracks if f - tr["frames"][-1] > gap]
            tracks = live
            if not js:
                continue
            D = dets.box[js]
            if tracks:
                L = np.array([dets.box[tr["idx"][-1]] for tr in tracks])
                iou = _iou(L, D)
                sl = np.sqrt(L[:, 2] * L[:, 3])[:, None]
                sd = np.sqrt(D[:, 2] * D[:, 3])[None]
                cl = L[:, :2] + L[:, 2:] / 2
                cd = D[:, :2] + D[:, 2:] / 2
                cdist = np.linalg.norm(cl[:, None] - cd[None], axis=2) / np.maximum(sl, sd)
                ratio = np.maximum(sl, sd) / np.maximum(np.minimum(sl, sd), 1e-6)
                ok = ((iou >= IOU_MIN) | (cdist <= CENTER_MAX)) & (ratio <= SIZE_RATIO)
                lab_l = np.array([dets.label[tr["idx"][-1]] for tr in tracks])[:, None]
                cost = (1 - iou) + 0.5 * cdist + LABEL_COST * (lab_l != dets.label[js][None])
                cost = np.where(ok, cost, np.inf)
                pairs = _assign(cost)
            else:
                pairs = []
            taken = set()
            for i, k in pairs:
                tracks[i]["frames"].append(f); tracks[i]["idx"].append(js[k]); taken.add(k)  # fmt: skip
            for k, j in enumerate(js):
                if k not in taken:
                    tracks.append({"frames": [f], "idx": [j]})
        for tr in done + tracks:
            if len(tr["frames"]) * dt < MIN_SEEN:
                continue
            idx = np.array(tr["idx"])
            out.append(Tracklet(si, np.array(tr["frames"]), dets.box[idx].astype(float), dets.score[idx].astype(float),
                                dets.label[idx].astype(int)))  # fmt: skip
    out.sort(key=lambda x: (x.shot, int(x.frames[0])))
    return out
