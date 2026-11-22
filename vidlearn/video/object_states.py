"""Objektverfolgung mit physikalischen Regeln, offline über den ganzen Clip.

Statt Frame für Frame einem Tracker zu folgen (der beim Tragen mit der Hand driftet), wird die plausibelste
Zustandsfolge für das ganze Video gesucht. Pro Frame ist das Objekt entweder
    "ruht an Ort k"  (k = Gruppe von Erkennungen, die über die Zeit an derselben Stelle liegen) oder
    "in der Hand".
Regeln:
- Ein Objekt bewegt sich nur mit der Hand: Ruhe → Hand und Hand → Ruhe nur, wenn die Hand am jeweiligen Ort ist.
- Kein Sprung zwischen zwei Ruheorten.
- Das Erscheinungsbild (Farbprofil) muss zum Startobjekt passen – schützt vor Verwechslungen (Maus, Person, …).
Gelöst per Viterbi (dynamische Programmierung) über Kosten ≈ negative Log-Wahrscheinlichkeiten.

In der Hand (meist verdeckt) folgt die Objektposition der Hand mit dem Versatz beim Aufnehmen.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vidlearn.video.hands import INDEX_TIP, MIDDLE_MCP, THUMB_TIP, WRIST, HandTrack, iter_frames
from vidlearn.video.objects import Candidate, ObjectTrack, select_candidate

# Farbton × Sättigung × grobe Helligkeit. Ohne Helligkeit wären Schwarz, Weiß und Grau ununterscheidbar
# (alle "ungesättigt") – eine dunkle Figur ähnelte dann einer weißen Maus.
HIST_BINS = (12, 4, 4)
N_HIST = HIST_BINS[0] * HIST_BINS[1] * HIST_BINS[2]

# Kosten (≈ -log Wahrscheinlichkeit). Pro Frame:
C_OCCLUDED = 0.5  # ruht, nicht erkannt, aber Hand darüber (verdeckt)
C_MISSED = 1.5  # ruht, nicht erkannt, nichts verdeckt es (Detektor-Aussetzer)
C_HAND_SEEN = 0.2  # in der Hand, passende Erkennung an der Hand sichtbar
C_HAND_HIDDEN = 1.0  # in der Hand, nicht sichtbar (verdeckt)
# Einmalig je Zustandswechsel (Greifen / Loslassen):
C_SWITCH = 6.0
W_APPEARANCE = 20.0  # × Farbabstand (Bhattacharyya 0…1) des Ablageorts zum Startobjekt
APPEARANCE_MAX = 0.55  # Orte mit größerem Farbabstand kommen als Ablageort nicht in Frage (Person, Arm, …)
MAX_SIZE_HANDS = 2.5  # greifbare Objekte: höchstens 2,5 × (Handgelenk–Mittelfinger-Grundgelenk) ≈ 1 Handlänge
OCCLUSION_WINDOW = 1.0  # verdeckt ruhen nur, wenn das Objekt dort ±1 s gesehen wurde [s]
OCCUPANCY_WINDOW = 2.0  # Ort muss nach dem Greifen / vor dem Ablegen so lange leer sein [s]
W_OCCUPIED = 15.0  # × Anteil der Frames, in denen der Ort im Fenster trotzdem belegt ist
MIN_FREE_VIEW = 0.3  # Ruheort nur, wenn das Objekt dort so lange ohne Hand daran gesehen wurde [s]
#                      (nur zusammen mit der Hand gesehen = gehalten, nicht abgelegt)


# ---------------------------------------------------------------------------------------------- Erkennungen
@dataclass
class FrameDetections:
    """Alle Erkennungen eines Clips (flach gespeichert, Zuordnung über `frame`)."""

    t: np.ndarray  # (N,) Zeit je Frame
    frame: np.ndarray  # (M,) Frame-Index (0..N-1) je Erkennung
    box: np.ndarray  # (M, 4) x, y, w, h
    center: np.ndarray  # (M, 2) Maskenschwerpunkt (sonst Boxmitte)
    score: np.ndarray  # (M,)
    label: np.ndarray  # (M,) Index in meta["prompts"]
    hist: np.ndarray  # (M, H) normiertes Farbprofil (HSV, Maskenpixel)
    meta: dict

    @property
    def size(self) -> np.ndarray:
        return np.sqrt(self.box[:, 2] * self.box[:, 3])

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, t=self.t, frame=self.frame, box=self.box, center=self.center, score=self.score,
                            label=self.label, hist=self.hist, meta=np.array(json.dumps(self.meta)))  # fmt: skip
        return path

    @classmethod
    def load(cls, path) -> "FrameDetections":
        with np.load(path, allow_pickle=False) as f:
            return cls(f["t"], f["frame"], f["box"], f["center"], f["score"], f["label"], f["hist"],
                       json.loads(str(f["meta"])))  # fmt: skip


def color_hist(rgb: np.ndarray, box, polygon=None) -> np.ndarray:
    """Normiertes HSV-Histogramm innerhalb der Maske (bzw. Box)."""
    H, W = rgb.shape[:2]
    x, y, w, h = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.full(N_HIST, 1.0 / N_HIST, np.float32)
    crop = rgb[y0:y1, x0:x1]
    s = min(1.0, 96 / max(crop.shape[:2]))  # verkleinern – reicht für ein Farbprofil
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
    mask = None
    if polygon is not None and len(polygon) >= 3:
        mask = np.zeros(crop.shape[:2], np.uint8)
        pts = ((np.asarray(polygon) - [x0, y0]) * s).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
        if mask.sum() < 255 * 10:
            mask = None
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, list(HIST_BINS), [0, 180, 0, 256, 0, 256]).ravel().astype(np.float32)
    return hist / max(hist.sum(), 1e-6)


def hist_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


def detect_all(video, detector, start: float = 0.0, end: float | None = None, stride: int = 1, progress: bool = True):
    """Detektor auf jedem (stride-ten) Frame; Ergebnis inkl. Farbprofil je Erkennung."""
    ts, fr, boxes, centers, scores, labels, hists = [], [], [], [], [], [], []
    for i, (idx, t, rgb) in enumerate(iter_frames(video, start, end, stride)):
        ts.append(t)
        for d in detector.detect(rgb):
            fr.append(i)
            boxes.append(d.box)
            centers.append(d.center)
            scores.append(d.score)
            labels.append(detector.prompts.index(d.label) if d.label in detector.prompts else -1)
            hists.append(color_hist(rgb, d.box, d.polygon))
        if progress and i % 50 == 0:
            print(f"\r  Objekterkennung: Frame {idx}", end="", flush=True)
    if progress:
        print(f"\r  Objekterkennung: {len(ts)} Frames, {len(fr)} Erkennungen{' ' * 20}")
    nb = N_HIST
    meta = {"prompts": list(detector.prompts), "model": detector.model_name, "start": start, "end": end, "stride": stride}
    return FrameDetections(
        np.array(ts), np.array(fr, int), np.array(boxes, float).reshape(-1, 4), np.array(centers, float).reshape(-1, 2),
        np.array(scores, float), np.array(labels, int), np.array(hists, np.float32).reshape(-1, nb), meta,
    )  # fmt: skip


# ---------------------------------------------------------------------------------------------- Ruheorte
@dataclass
class Place:
    box: np.ndarray  # Median-Box
    center: np.ndarray
    size: float
    frames: np.ndarray  # (N,) bool: an diesem Ort in Frame t erkannt
    hist: np.ndarray  # mittleres Farbprofil
    strength: float  # Summe der Scores


def build_places(dets: FrameDetections, n_frames: int, max_size: float | None = None) -> list[Place]:
    """Erkennungen über die Zeit zu Orten gruppieren (gleiche Stelle, ähnliche Größe; Seitenverhältnis frei)."""
    order = np.argsort(-dets.score)
    sizes = dets.size
    groups: list[list[int]] = []
    centers: list[np.ndarray] = []
    gsize: list[float] = []
    for m in order:
        if max_size is not None and sizes[m] > max_size:
            continue
        for g, (c, s) in enumerate(zip(centers, gsize)):
            if np.linalg.norm(dets.center[m] - c) < 0.35 * s and 0.6 < sizes[m] / s < 1 / 0.6:
                groups[g].append(m)
                break
        else:
            groups.append([m])
            centers.append(dets.center[m].copy())
            gsize.append(float(sizes[m]))
    places = []
    for g in groups:
        g = np.array(g)
        frames = np.zeros(n_frames, bool)
        frames[dets.frame[g]] = True
        w = dets.score[g] / dets.score[g].sum()
        places.append(
            Place(np.median(dets.box[g], axis=0), np.median(dets.center[g], axis=0), float(np.median(sizes[g])), frames,
                  (dets.hist[g] * w[:, None]).sum(0), float(dets.score[g].sum()))  # fmt: skip
        )
    return places


# ---------------------------------------------------------------------------------------------- Hand
def _filled_hand(hand: HandTrack, max_gap: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Bildlandmarks [px] mit kurzen Lücken interpoliert; zweite Rückgabe: Frame hat (interpolierte) Hand."""
    n = len(hand)
    pts = hand.image_lm[:, :, :2] * [hand.width, hand.height]
    have = hand.valid.copy()
    if hand.valid.sum() >= 2:
        flat = pts.reshape(n, -1).astype(float)
        tv = hand.t[hand.valid]
        for j in range(flat.shape[1]):
            flat[:, j] = np.interp(hand.t, tv, flat[hand.valid, j])
        pts = flat.reshape(n, 21, 2)
        # nur kurze Lücken auffüllen
        from vidlearn.video.retarget import _runs

        for s, e in _runs(~hand.valid):
            if s > 0 and e < n and hand.t[e] - hand.t[s - 1] <= max_gap:
                have[s:e] = True
    return pts, have


def _box_distance(pts: np.ndarray, box) -> float:
    """Kleinster Abstand der Punkte (21, 2) zur Box (0, wenn ein Punkt in der Box liegt)."""
    x, y, w, h = box
    dx = np.maximum(0, np.maximum(x - pts[:, 0], pts[:, 0] - (x + w)))
    dy = np.maximum(0, np.maximum(y - pts[:, 1], pts[:, 1] - (y + h)))
    return float(np.min(np.hypot(dx, dy)))


def hand_size(hand: HandTrack) -> float:
    pts = hand.image_lm[hand.valid][:, :, :2] * [hand.width, hand.height]
    if len(pts) == 0:
        return 100.0
    return float(np.median(np.linalg.norm(pts[:, MIDDLE_MCP] - pts[:, WRIST], axis=1)))


# ---------------------------------------------------------------------------------------------- Zustände
@dataclass
class StateResult:
    track: ObjectTrack
    places: list[Place]
    start_place: int
    events: list[tuple[str, float, int]]  # ("greifen"/"loslassen", Zeit, Ort)
    free: np.ndarray  # (N, K) Ort k in Frame t erkannt und Hand nicht daran (Objekt frei sichtbar)
    ref_hist: np.ndarray | None = None  # Farbprofil des Objekts (für die Fortsetzung nach einem Schnitt)
    object_size: float | None = None  # Objektgröße [px] in dieser Einstellung
    shot_bounds: list | None = None  # Zeitgrenzen der Einstellungen (Ereignisse nicht darüber hinweg verfeinern)


def track_object_states(
    dets: FrameDetections,
    hand: HandTrack,
    video_size: tuple[int, int],
    fps: float,
    window: float = 0.3,
    near_factor: float = 0.3,
    start_box=None,
    start_mode: str = "select",
    ref_hist: np.ndarray | None = None,
    ref_size: float | None = None,
) -> StateResult | None:
    """Plausibelste Zustandsfolge (ruht an Ort k / in der Hand) und daraus die Objektbahn.

    start_box: von Hand markierte Box (x, y, w, h) – dann ist der Startort der Ort mit der größten Überlappung.
    start_mode (für Einstellungen nach einem Schnitt): "select" = Startort über die Hand wählen (Standard),
    "hand" = Objekt ist zu Beginn in der Hand, "appearance" = Startort ist der anfangs sichtbare Ort, dessen
    Farbprofil `ref_hist` am ähnlichsten ist (dasselbe Objekt aus anderer Perspektive)."""
    n = len(dets.t)
    if len(hand) != n:
        raise ValueError("Hand- und Objekterkennung haben unterschiedliche Zeitachsen (gleiche start/end/stride verwenden).")
    pts, have = _filled_hand(hand)
    hsz = hand_size(hand)
    places = build_places(dets, n, max_size=MAX_SIZE_HANDS * hsz)  # greifbare Objekte, keine Personen-/Armboxen
    if not places and start_mode != "hand":
        return None

    # --- Startort: anfangs vorhanden, Hand nähert sich (bestehende Auswahl wiederverwenden)
    t1 = dets.t[0] + window * max(dets.t[-1] - dets.t[0], 0.1)
    early = dets.t <= t1
    late = dets.t >= dets.t[-1] - window * max(dets.t[-1] - dets.t[0], 0.1)
    # Stärke nur aus den frühen Frames; Abzug, wenn der Ort am Ende noch belegt ist (bewegte Objekte verschwinden
    # von ihrem Startort, ruhende Störobjekte bleiben – auch wenn sie insgesamt öfter erkannt werden)
    cands = []
    for p in places:
        strength = float(p.frames[early].mean()) * (1.0 - 0.7 * float(p.frames[late].mean())) * p.size
        cands.append(Candidate(tuple(p.box), bool(p.frames[early].any()), strength, "prompt"))
    k0 = -1
    if start_mode == "hand":
        pass
    elif start_box is not None:
        from vidlearn.video.objects import _iou

        ious = [_iou(p.box, start_box) for p in places]
        if max(ious) < 0.1:
            return None
        k0 = int(np.argmax(ious))
    elif start_mode == "appearance" and ref_hist is not None:
        d = [hist_distance(p.hist, ref_hist) if p.frames[early].any() else np.inf for p in places]
        if min(d) <= APPEARANCE_MAX:
            k0 = int(np.argmin(d))
    if k0 < 0 and start_mode != "hand":
        best = select_candidate(cands, hand)
        if best is None:
            return None
        k0 = next(i for i, c in enumerate(cands) if c is best)
    if ref_hist is None:
        ref_hist = places[k0].hist
    o = places[k0].size if k0 >= 0 else (ref_size or 2.0 * hsz)

    # --- Vorberechnungen
    K = len(places)
    near = np.zeros((n, K), bool)  # Hand am Ort k (berührt/verdeckt)
    for t in np.flatnonzero(have):
        for k, p in enumerate(places):
            near[t, k] = _box_distance(pts[t], p.box) <= near_factor * o
    grasp_pt = 0.5 * (pts[:, THUMB_TIP] + pts[:, INDEX_TIP])
    app = np.array([hist_distance(p.hist, ref_hist) for p in places])
    det_dist = np.array([hist_distance(h, ref_hist) for h in dets.hist]) if len(dets.hist) else np.zeros(0)
    seen_in_hand = np.zeros(n, bool)  # passende Erkennung an der Hand sichtbar (Box oft mit Hautfarbe gemischt)
    for m in range(len(dets.frame)):
        t = dets.frame[m]
        if have[t] and det_dist[m] <= APPEARANCE_MAX and np.linalg.norm(dets.center[m] - grasp_pt[t]) <= 1.2 * o:
            seen_in_hand[t] = True
    dt = float(np.median(np.diff(dets.t))) if n > 1 else 1 / 30
    w_occ = max(1, int(round(OCCLUSION_WINDOW / dt)))
    w_free = max(1, int(round(OCCUPANCY_WINDOW / dt)))
    kernel = np.ones(2 * w_occ + 1)
    # Belegung je Ort: gesehen in ±1 s (verdeckt plausibel), Anteil belegt danach/davor (Ort muss frei sein)
    seen_near = np.zeros((n, K), bool)
    after = np.zeros((n, K))
    before = np.zeros((n, K))
    for k, p in enumerate(places):
        f = p.frames.astype(float)
        # ("full" + Ausschnitt statt "same": auch bei Einstellungen kürzer als das Fenster die richtige Länge)
        seen_near[:, k] = np.convolve(f, kernel, mode="full")[w_occ : w_occ + n] > 0
        c = np.concatenate([[0.0], np.cumsum(f)])
        idx = np.arange(n)
        after[:, k] = (c[np.minimum(idx + 1 + w_free, n)] - c[idx + 1]) / w_free
        before[:, k] = (c[idx] - c[np.maximum(idx - w_free, 0)]) / w_free

    # --- Kosten pro Frame: Spalten 0..K-1 = ruht an k, Spalte K = in der Hand
    E = np.zeros((n, K + 1))
    for k, p in enumerate(places):
        occluded_ok = near[:, k] & seen_near[:, k]
        E[:, k] = np.where(p.frames, 0.0, np.where(occluded_ok, C_OCCLUDED, C_MISSED))
        if k != k0 and (p.frames & ~near[:, k]).sum() * dt < MIN_FREE_VIEW:
            E[:, k] = np.inf  # nie frei sichtbar → kein Ruheort
    # Ablegen an Ort k: einmalige Kosten je nach Farbabstand; zu unähnliche Orte sind gesperrt
    enter = np.where(app <= APPEARANCE_MAX, C_SWITCH + W_APPEARANCE * app, np.inf)
    if k0 >= 0:
        enter[k0] = C_SWITCH
    E[:, K] = np.where(seen_in_hand, C_HAND_SEEN, C_HAND_HIDDEN)
    E[~have, K] = C_HAND_HIDDEN

    # --- Viterbi
    INF = 1e18
    D = np.full((n, K + 1), INF)
    B = np.zeros((n, K + 1), int)
    if k0 >= 0:
        D[0, k0] = E[0, k0]
        D[0, K] = 10.0 + E[0, K]  # Objekt schon zu Beginn in der Hand: unwahrscheinlich, aber möglich
    else:
        D[0, K] = E[0, K]  # nach einem Schnitt: Objekt ist in der Hand
    for t in range(1, n):
        prev = D[t - 1]
        # ruht an k: bleibt (0) oder wird abgelegt (Hand → k, nur wenn Hand dort)
        stay = prev[:K]
        put = np.where(near[t], prev[K] + enter + W_OCCUPIED * before[t], INF)
        D[t, :K] = np.minimum(stay, put) + E[t, :K]
        B[t, :K] = np.where(stay <= put, np.arange(K), K)
        # in der Hand: bleibt oder wird von einem Ort k aufgenommen (nur wenn Hand dort)
        take = np.where(near[t], prev[:K] + C_SWITCH + W_OCCUPIED * after[t], INF)
        j = int(np.argmin(take)) if K else 0
        if K and take[j] < prev[K]:
            D[t, K], B[t, K] = take[j] + E[t, K], j
        else:
            D[t, K], B[t, K] = prev[K] + E[t, K], K
    state = np.zeros(n, int)
    state[-1] = int(np.argmin(D[-1]))
    for t in range(n - 1, 0, -1):
        state[t - 1] = B[t, state[t]]
    state = np.where(state == K, -1, state)

    # --- Objektbahn: Ruhe = Ort, Hand = Greifpunkt + Versatz beim Aufnehmen (bzw. sichtbare Erkennung)
    boxes = np.zeros((n, 4))
    detected = np.zeros(n, bool)
    events: list[tuple[str, float, int]] = []
    offset = np.zeros(2)
    for t in range(n):
        s = state[t]
        if s >= 0:
            p = places[s]
            boxes[t] = p.box
            detected[t] = p.frames[t]
            if t > 0 and state[t - 1] == -1:
                events.append(("loslassen", float(dets.t[t]), int(s)))
        else:
            if t == 0 or state[t - 1] >= 0:
                k = state[t - 1] if t > 0 else k0
                offset = places[k].center - grasp_pt[t] if k >= 0 else np.zeros(2)
                if t > 0:
                    events.append(("greifen", float(dets.t[t]), int(k)))
            c = grasp_pt[t] + offset
            w, h = boxes[t - 1, 2:] if t > 0 else (places[k0].box[2:] if k0 >= 0 else (o, o))
            boxes[t] = [c[0] - w / 2, c[1] - h / 2, w, h]
            ms = np.flatnonzero((dets.frame == t) & (det_dist < 0.5))
            if len(ms) and have[t]:
                m = ms[np.argmin(np.linalg.norm(dets.center[ms] - c, axis=1))]
                if np.linalg.norm(dets.center[m] - c) <= 1.2 * o:
                    boxes[t], detected[t] = dets.box[m], True
    W_, H_ = video_size
    meta = {"method": "prompt", "places": K, "start_place": int(k0), "events": events,
            "start": dets.meta.get("start"), "end": dets.meta.get("end"), "stride": dets.meta.get("stride")}  # fmt: skip
    track = ObjectTrack(dets.t.copy(), hand.frame_idx.copy(), np.ones(n, bool), boxes, W_, H_, fps, meta, detected, state)
    free = (np.column_stack([p.frames for p in places]) & ~near) if places else np.zeros((n, 0), bool)
    return StateResult(track, places, k0, events, free, ref_hist, o)


# ---------------------------------------------------------------------------------------------- mehrere Einstellungen
def _slice_dets(dets: FrameDetections, a: int, b: int) -> FrameDetections:
    m = (dets.frame >= a) & (dets.frame < b)
    return FrameDetections(dets.t[a:b], dets.frame[m] - a, dets.box[m], dets.center[m], dets.score[m], dets.label[m],
                           dets.hist[m], dict(dets.meta))  # fmt: skip


def _slice_hand(hand: HandTrack, a: int, b: int) -> HandTrack:
    return HandTrack(hand.t[a:b], hand.frame_idx[a:b], hand.valid[a:b], hand.image_lm[a:b], hand.world_lm[a:b],
                     hand.score[a:b], hand.width, hand.height, hand.fps, dict(hand.meta))  # fmt: skip


def track_object_states_shots(
    dets: FrameDetections,
    hand: HandTrack,
    video_size: tuple[int, int],
    fps: float,
    ranges: list[tuple[int, int]],
    start_box=None,
) -> StateResult | None:
    """Zustandsfolge über mehrere Einstellungen (Schnitte). Pro Einstellung eigene Ruheorte (Bildkoordinaten sind nur
    innerhalb einer Einstellung vergleichbar). Fortsetzung über den Schnitt: endet eine Einstellung "in der Hand",
    beginnt die nächste so; sonst am Ort mit dem ähnlichsten Farbprofil (dasselbe Objekt aus anderer Perspektive)."""
    if len(ranges) <= 1:
        res = track_object_states(dets, hand, video_size, fps, start_box=start_box)
        if res is not None:
            res.shot_bounds = [(float(dets.t[0]), float(dets.t[-1]))]
        return res
    n = len(dets.t)
    parts: list[tuple[int, int, StateResult | None]] = []
    ref_hist, ref_size, last_state = None, None, None
    for a, b in ranges:
        sd, sh = _slice_dets(dets, a, b), _slice_hand(hand, a, b)
        if sh.valid.sum() < 3:
            parts.append((a, b, None))
            continue
        if ref_hist is None:  # erste Einstellung mit Objekt
            r = track_object_states(sd, sh, video_size, fps, start_box=start_box)
        elif last_state == -1:
            r = track_object_states(sd, sh, video_size, fps, start_mode="hand", ref_hist=ref_hist, ref_size=ref_size)
        else:
            r = track_object_states(sd, sh, video_size, fps, start_mode="appearance", ref_hist=ref_hist, ref_size=ref_size)
        if r is not None:
            ref_hist = ref_hist if ref_hist is not None else r.ref_hist
            ref_size = r.object_size
            last_state = int(r.track.state[-1])
        parts.append((a, b, r))
    good = [(a, b, r) for a, b, r in parts if r is not None]
    if not good:
        return None
    # Zusammensetzen (Ortsindizes pro Einstellung verschieben)
    W, H = video_size
    state = np.full(n, -2)  # -2 = Einstellung ohne Auswertung
    boxes = np.zeros((n, 4))
    detected = np.zeros(n, bool)
    places: list[Place] = []
    free_cols, events, bounds = [], [], []
    for a, b, r in good:
        off = len(places)
        for pl in r.places:
            frames = np.zeros(n, bool)
            frames[a:b] = pl.frames
            places.append(Place(pl.box, pl.center, pl.size, frames, pl.hist, pl.strength))
        st = r.track.state
        state[a:b] = np.where(st >= 0, st + off, -1)
        boxes[a:b] = r.track.boxes
        detected[a:b] = r.track.detected
        f = np.zeros((n, r.free.shape[1]), bool)
        f[a:b] = r.free
        free_cols.append(f)
        events += [(kind, te, k + off if k >= 0 else k) for kind, te, k in r.events]
        bounds.append((float(dets.t[a]), float(dets.t[b - 1])))
    # Frames ohne Auswertung: Zustand/Box der Nachbarn übernehmen
    for i in range(n):
        if state[i] == -2:
            j = i - 1 if i > 0 and state[i - 1] != -2 else next((k for k in range(i + 1, n) if state[k] != -2), None)
            if j is not None and j >= 0:
                state[i], boxes[i] = state[j], boxes[j]
            else:
                state[i] = -1
    first = good[0][2]
    meta = {"method": "prompt", "places": len(places), "start_place": int(first.start_place), "events": events,
            "shots": [[a, b] for a, b, _ in parts], "start": dets.meta.get("start"), "end": dets.meta.get("end"),
            "stride": dets.meta.get("stride")}  # fmt: skip
    track = ObjectTrack(dets.t.copy(), hand.frame_idx.copy(), np.ones(n, bool), boxes, W, H, fps, meta, detected, state)
    free = np.hstack(free_cols) if free_cols else np.zeros((n, 0), bool)
    return StateResult(track, places, first.start_place, events, free, first.ref_hist, first.object_size, bounds)


# ---------------------------------------------------------------------------------------------- Zeitpunkte verfeinern
def _track_local(video, box, t_first: float, t_last: float, stride: int, backward: bool):
    """CSRT von `box` aus über [t_first, t_last], vorwärts oder rückwärts. Gibt (Zeiten in Laufrichtung, Mittelpunkte)."""
    from vidlearn.video.objects import WORK_WIDTH

    frames = list(iter_frames(video, t_first, t_last, stride))
    if len(frames) < 3:
        return None
    if backward:
        frames = frames[::-1]
    scale = min(1.0, WORK_WIDTH / frames[0][2].shape[1])
    small = [cv2.resize(f[2], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for f in frames]
    tracker = cv2.TrackerCSRT.create()
    tracker.init(small[0], tuple(int(round(v * scale)) for v in box))
    b = np.asarray(box, float)
    centers = [b[:2] + b[2:] / 2]
    for img in small[1:]:
        ok, bb = tracker.update(img)
        if ok:
            b = np.asarray(bb, float) / scale
        centers.append(b[:2] + b[2:] / 2)
    return np.array([f[1] for f in frames]), np.array(centers)


def refine_events(
    video, res: StateResult, dets: FrameDetections, search: float = 6.0, lead: float = 0.1, hand: HandTrack | None = None
) -> list[tuple]:
    """Ereigniszeiten aus der Viterbi-Folge an der tatsächlichen Objektbewegung ausrichten.

    Viterbi erkennt das Greifen erst, wenn die Hand den Startort verlässt, und das Ablegen schon, sobald der Zielort
    sichtbar wird. Lokal ist das Objekt aber gut zu verfolgen: Fürs Greifen läuft CSRT vorwärts ab dem letzten
    *freien* Blick auf den Startort (erkannt, Hand noch nicht dran), fürs Ablegen rückwärts ab dem ersten freien
    Blick auf den Zielort (Hand schon weg). Der Bewegungsbeginn (rückwärts: das Bewegungsende) ist der verfeinerte
    Zeitpunkt. "Erkannt" allein reicht nicht: In der Draufsicht bleibt ein angehobenes Objekt an derselben
    Bildstelle und wird dort weiter erkannt. Ändert die Zustandsfolge in res.track.state.

    Mit `hand` werden die Zeitpunkte zusätzlich auf den Kontakt bezogen (wie von Hand annotiert): Aufnahme = Mitte
    der Ruhephase der Hand am Objekt vor dem Anheben, Ablage = Moment, in dem sich die Hand vom abgestellten
    Objekt wegbewegt (das Objekt kommt meist früher zur Ruhe, die Hand hält es dann noch)."""
    from vidlearn.video.interaction import contact_grasp_time, contact_release_time, motion_onset, object_speed, palm_speed

    stride = int(dets.meta.get("stride") or 1)
    t = dets.t
    state = res.track.state
    events = list(res.events)
    refined = []
    bounds = res.shot_bounds or [(float(t[0]), float(t[-1]))]
    for i, (kind, te, k) in enumerate(events):
        if k < 0:  # Ereignis ohne Ruheort (z. B. Einstellung beginnt mit Objekt in der Hand)
            refined.append((kind, float(te), int(k)))
            continue
        lo = events[i - 1][1] if i > 0 else t[0]
        hi = events[i + 1][1] if i + 1 < len(events) else t[-1]
        b0, b1 = next(((x, y) for x, y in bounds if x - 1e-6 <= te <= y + 1e-6), (t[0], t[-1]))
        lo, hi = max(lo, b0), min(hi, b1)
        p = res.places[k]
        size = p.size
        new = te
        if kind == "greifen":
            seen = np.flatnonzero(res.free[:, k] & (t <= te) & (t >= max(lo, te - search)))
            t_a = float(t[seen[-1]]) if len(seen) else max(lo, te - search)
            # bis 3 s nach der Viterbi-Zeit suchen: ein kurzer Stups davor (verworfen) lässt Viterbi zu früh umschalten
            r = _track_local(video, p.box, t_a, min(hi, te + 3.0), stride, backward=False)
            if r is not None:
                onset = motion_onset(r[0], object_speed(r[0], r[1], size), centers=r[1], size=size)
                if onset is not None:
                    new = max(lo, onset - lead)
                    if hand is not None:
                        new = max(lo, contact_grasp_time(t, palm_speed(hand, size), onset, lo))
        else:
            seen = np.flatnonzero(res.free[:, k] & (t >= te) & (t <= min(hi, te + search)))
            t_b = float(t[seen[0]]) if len(seen) else te
            r = _track_local(video, p.box, max(lo, te - search), t_b, stride, backward=True)
            if r is not None:
                tp = t_b - r[0]  # Laufzeit rückwärts (aufsteigend)
                onset = motion_onset(tp, object_speed(tp, r[1], size))
                if onset is not None:
                    new = min(hi, t_b - onset)
            if hand is not None:
                new = min(hi, contact_release_time(t, palm_speed(hand, size), new, hi))
        # Zustandsfolge anpassen
        if kind == "greifen":
            if new < te:
                state[(t >= new) & (t < te)] = -1
            else:
                state[(t >= te) & (t < new)] = k
        else:
            if new > te:
                state[(t >= te) & (t < new)] = -1
            else:
                state[(t >= new) & (t < te)] = k
        refined.append((kind, float(new), int(k)))
    res.events = refined
    res.track.meta["events"] = refined
    return refined


# ---------------------------------------------------------------------------------------------- Hand wählen
def choose_interacting_hand(track: HandTrack, dets: FrameDetections, ranges: list[tuple[int, int]], near_factor: float = 0.3):
    """Pro Einstellung die Hand wählen, die mit dem Objekt hantiert: die Hand, die öfter an einer Objekterkennung ist
    (sind beide Hände im Bild, ruht die andere oft – "meiste Bewegung" allein reicht nicht, z. B. an Schnitten).
    Gibt (HandTrack mit ggf. vertauschter Haupthand, Wahl je Einstellung) zurück."""
    if track.alt_valid is None:
        return track, ["haupt"] * len(ranges)
    out, choice = track, []
    size = np.sqrt(dets.box[:, 2] * dets.box[:, 3]) if len(dets.box) else np.zeros(0)
    for a, b in ranges:
        scores = []
        for alt in (False, True):
            lm = (track.alt_image_lm if alt else track.image_lm)[:, :, :2] * [track.width, track.height]
            va = track.alt_valid if alt else track.valid
            pts_v = lm[a:b][va[a:b]]
            hsz = float(np.median(np.linalg.norm(pts_v[:, MIDDLE_MCP] - pts_v[:, WRIST], axis=1))) if len(pts_v) else 100.0
            count = 0
            for i in range(a, b):
                if not va[i]:
                    continue
                for m in np.flatnonzero(dets.frame == i):
                    if size[m] <= MAX_SIZE_HANDS * hsz and _box_distance(lm[i], dets.box[m]) <= near_factor * size[m]:
                        count += 1
                        break
            scores.append(count)
        if scores[1] > scores[0]:
            out = out.swapped(a, b)
            choice.append("andere")
        else:
            choice.append("haupt")
    return out, choice


def apply_hand_choice(track: HandTrack, ranges: list[tuple[int, int]], choice: list[str]) -> HandTrack:
    """Gespeicherte Wahl (choose_interacting_hand) erneut anwenden, z. B. beim Laden aus dem Cache."""
    for (a, b), c in zip(ranges, choice):
        if c == "andere":
            track = track.swapped(a, b)
    return track
