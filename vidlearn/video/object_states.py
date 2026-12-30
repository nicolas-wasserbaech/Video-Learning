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

Mehrere Objekte (track_objects): Objekt für Objekt wird die Zustandsfolge bestimmt (jeweils ab einem anfangs
sichtbaren Ort); gewählt wird das Objekt, dessen Bewegung die Erkennungen am besten erklärt (Kostenvorteil gegenüber
"bleibt liegen"), dann das nächste – die Hand hält dabei höchstens ein Objekt zugleich. Gestapelte Objekte erkennt
der Detektor als *eine* hohe Box: Ein "Stapelort" über einem Ort ist dort sichtbar, wo die Box deutlich höher ist als
das Objekt allein (der obere Teil ist das aufgesetzte Objekt).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vidlearn.video.hands import INDEX_TIP, MIDDLE_MCP, THUMB_TIP, WRIST, HandTrack, hand_sizes_px, iter_frames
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
# Mehrere Objekte
MAX_OBJECTS = 4  # höchstens so viele bewegte Objekte je Video
MIN_GAIN = 20.0  # Kostenvorteil gegenüber "bleibt am Startort liegen", ab dem ein Objekt als bewegt gilt
STACK_RATIO = 1.4  # Turm: Box mindestens so viel höher als das Objekt allein
STACK_MIN_TIME = 0.3  # Stapelort nur mit so viel Turm-Evidenz [s]
C_UNSEEN_SWITCH = 3.0  # Greifen/Ablegen, während die Hand nicht erkannt wird (z. B. am Bildrand abgeschnitten)
MIN_CARRY = 0.3  # bewegtes Objekt: mindestens eine so lange Tragephase [s]
# Die rohen Zustandszeiten sind verzerrt (Greifen zu spät, Ablegen bis ≈ 1 s zu früh, siehe refine_events) – die Hand
# gilt daher etwas länger als belegt, wenn das nächste Objekt gesucht wird (T22: Röhrchen "gegriffen", während die Hand
# den Würfel noch hielt).
BUSY_PAD = (0.3, 0.8)  # vor dem rohen Greifen / nach dem rohen Ablegen [s]
SAME_OBJECT_GAP = 1.0  # Greifen so kurz nach einem Ablegen am selben Ort = dasselbe Objekt [s]
MIN_DWELL = 0.2  # kürzere Ruhe zwischen zwei Tragephasen bzw. kürzeres "Greifen" am selben Ort ist Flackern [s]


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
    cam: object = None  # camera_motion.CameraMotion, nur wenn sich die Kamera bewegt (nicht gespeichert)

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
    meta = {"prompts": list(detector.prompts), "groups": [list(g) for g in getattr(detector, "groups", [])] or [list(detector.prompts)],
            "model": detector.model_name, "start": start, "end": end, "stride": stride}  # fmt: skip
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
    members: np.ndarray | None = None  # Indizes der Erkennungen dieses Orts
    support: int | None = None  # Stapelort: Index des Orts, auf dem er liegt (sonst None)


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
                  (dets.hist[g] * w[:, None]).sum(0), float(dets.score[g].sum()), g)  # fmt: skip
        )
    return places


def stack_places(dets: FrameDetections, places: list[Place], n_frames: int, min_frames: int) -> list[Place]:
    """Stapelorte: Frames, in denen am Ort k eine deutlich höhere Box steht (gleiche Unterkante, waagrecht
    überlappend) – dort liegt etwas auf dem Objekt. Box des Stapelorts = oberer Teil (ohne das Objekt darunter)."""
    out = []
    bx, by, bw, bh = (dets.box[:, j] for j in range(4))
    for k, p in enumerate(places):
        if p.support is not None or p.members is None or len(p.members) < min_frames:
            continue
        h1 = float(np.percentile(dets.box[p.members, 3], 25))  # Höhe des Objekts allein
        px, py, pw, ph = p.box
        bottom = float(np.median(dets.box[p.members, 1] + dets.box[p.members, 3]))
        overlap = (np.minimum(bx + bw, px + pw) - np.maximum(bx, px)) / np.maximum(np.minimum(bw, pw), 1e-6)
        m = np.flatnonzero((overlap >= 0.6) & (np.abs(by + bh - bottom) <= 0.3 * h1) & (bh >= STACK_RATIO * h1))
        tower = np.unique(dets.frame[m])
        if len(tower) < min_frames:
            continue
        # Der Turm muss später entstehen: Die ersten Erkennungen des Orts zeigen das Objekt allein. (Steht von Anfang
        # an etwas dahinter, sieht das im Bild wie ein Turm aus – z. B. Würfel vor einem Etui.)
        if np.isin(np.unique(dets.frame[p.members])[:min_frames], tower).any():
            continue
        upper = np.column_stack([bx[m], by[m], bw[m], bh[m] - h1])
        frames = np.zeros(n_frames, bool)
        frames[dets.frame[m]] = True
        w = dets.score[m] / dets.score[m].sum()
        out.append(Place(np.median(upper, axis=0), np.median(upper[:, :2] + upper[:, 2:] / 2, axis=0),
                         float(np.median(np.sqrt(upper[:, 2] * upper[:, 3]))), frames, (dets.hist[m] * w[:, None]).sum(0),
                         float(dets.score[m].sum()), m, support=k))  # fmt: skip
    return out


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
    """Typische Handgröße [px] (Handgelenk–Mittelfinger-Grundgelenk, Median) – Maß für Bewegungs- und Abstandsschwellen
    (darauf abgestimmt)."""
    pts = hand.image_lm[hand.valid][:, :, :2] * [hand.width, hand.height]
    if len(pts) == 0:
        return 100.0
    return float(np.median(np.linalg.norm(pts[:, MIDDLE_MCP] - pts[:, WRIST], axis=1)))


EXTENT_MIN_FRAMES = 10  # so viele Bilder mit Hand braucht die Handgröße einer einzelnen Kamera


def hand_extent(hand: HandTrack, ok_time=None) -> float:
    """Handgröße [px] robust gegen perspektivische Verkürzung (hands.hand_sizes_px) – nur für Größenschranken von
    Objekten ("größer als n Hände"): bei zur Kamera zeigender Hand galt sonst ein Buch als zu groß für einen Bezug (TT1)
    und ein Würfel als zu groß für einen Ort (TT8). Bewegungsschwellen bleiben beim Maß hand_size – dort verschob die
    größere Hand Greifzeitpunkte um Sekunden (T14, Video_16).
    ok_time(t): nur Bilder einer Kamera – nach einem Schnitt ist dieselbe Hand 0,4–2,2 × so groß wie im Mittel des Clips
    (TT6: das Buch in der nahen Kamera galt als zu groß); zu wenige Bilder mit Hand dort: ganzer Clip."""
    v = hand.valid
    if not v.any():
        return 100.0
    if ok_time is not None:
        vc = v & np.array([bool(ok_time(float(t))) for t in hand.t])
        if vc.sum() >= EXTENT_MIN_FRAMES:
            v = vc
    return float(np.median(hand_sizes_px(hand.image_lm[v], hand.world_lm[v], hand.width, hand.height)))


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
    gain: float = 0.0  # Kostenvorteil der Zustandsfolge gegenüber "bleibt am Startort liegen" (bewegt = groß)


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
    busy: np.ndarray | None = None,
    multi: bool = False,
    blocked: list | None = None,
) -> StateResult | None:
    """Plausibelste Zustandsfolge (ruht an Ort k / in der Hand) und daraus die Objektbahn.

    start_box: von Hand markierte Box (x, y, w, h) – dann ist der Startort der Ort mit der größten Überlappung.
    start_mode (für Einstellungen nach einem Schnitt): "select" = Startort über die Hand wählen (Standard),
    "hand" = Objekt ist zu Beginn in der Hand, "appearance" = Startort ist der anfangs sichtbare Ort, dessen
    Farbprofil `ref_hist` am ähnlichsten ist (dasselbe Objekt aus anderer Perspektive).
    busy: Frames, in denen die Hand bereits ein anderes Objekt hält (dann kann dieses nicht in der Hand sein).
    multi: Mehrobjekt-Modus – Stapelorte (Ablegen auf einem anderen Objekt, siehe stack_places), Greifen/Ablegen
    auch bei nicht erkannter Hand (mit Aufschlag C_UNSEEN_SWITCH), Objekt beginnt nicht in der Hand.
    blocked: [(Frames, Box)] – Orte, an denen in diesen Frames schon ein anderes Objekt liegt (dort gesperrt)."""
    n = len(dets.t)
    if len(hand) != n:
        raise ValueError("Hand- und Objekterkennung haben unterschiedliche Zeitachsen (gleiche start/end/stride verwenden).")
    pts, have = _filled_hand(hand)
    hsz = hand_size(hand)
    places = build_places(dets, n, max_size=MAX_SIZE_HANDS * hsz)  # greifbare Objekte, keine Personen-/Armboxen
    if not places and start_mode != "hand":
        return None
    dt = float(np.median(np.diff(dets.t))) if n > 1 else 1 / 30
    if multi:
        places += stack_places(dets, places, n, max(2, int(round(STACK_MIN_TIME / dt))))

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
        if p.support is not None and p.frames.any():  # Turm schon einmal gesehen und Unterlage noch da (nur anders
            seen_once = np.arange(n) >= np.argmax(p.frames)  # erkannt) – das aufgesetzte Objekt liegt vermutlich noch
            occluded_ok |= places[p.support].frames & seen_once
        E[:, k] = np.where(p.frames, 0.0, np.where(occluded_ok, C_OCCLUDED, C_MISSED))
        if k != k0 and (p.frames & ~near[:, k]).sum() * dt < MIN_FREE_VIEW:
            E[:, k] = np.inf  # nie frei sichtbar → kein Ruheort
    from vidlearn.video.objects import _iou

    for mask, box in blocked or []:  # dort liegt schon ein anderes Objekt
        for k, p in enumerate(places):
            if _iou(p.box, box) > 0.5:
                E[np.asarray(mask, bool), k] = np.inf
    # Ablegen an Ort k: einmalige Kosten je nach Farbabstand; zu unähnliche Orte sind gesperrt. Stapelorte zeigen
    # beide Objekte (gemischtes Farbprofil) – dort zählt nur, dass der Turm erst beim Ablegen entsteht.
    # Beginnt die Einstellung mit dem Objekt in der Hand (nach einem Schnitt), stammt das Farbprofil aus einer anderen
    # Perspektive (z. B. schräg statt von oben) – dann kostet der Farbabstand nur, ohne Orte auszuschließen.
    app_max = np.inf if start_mode == "hand" else APPEARANCE_MAX
    enter = np.where(app <= app_max, C_SWITCH + W_APPEARANCE * np.minimum(app, APPEARANCE_MAX), np.inf)
    for k, p in enumerate(places):
        if p.support is not None:
            enter[k] = C_SWITCH
    if k0 >= 0:
        enter[k0] = C_SWITCH
    E[:, K] = np.where(seen_in_hand, C_HAND_SEEN, C_HAND_HIDDEN)
    E[~have, K] = C_HAND_HIDDEN
    if busy is not None:
        E[np.asarray(busy, bool), K] = np.inf  # Hand hält schon ein anderes Objekt
    # Wo ist ein Wechsel (Greifen/Ablegen) möglich? Hand am Ort; im Mehrobjekt-Modus auch, solange die Hand nicht
    # erkannt wird (mit Aufschlag) – verschwindet ein Objekt von A und taucht bei B auf, war es die Hand.
    unseen = ~have if multi else np.zeros(n, bool)
    can = near | unseen[:, None]
    extra = np.where(near, 0.0, C_UNSEEN_SWITCH)
    can_put, can_take = can.copy(), can.copy()
    for k, p in enumerate(places):
        if p.support is not None:  # auf einen Stapel nur ablegen, wenn der Turm in ±1 s zu sehen ist
            can_put[:, k] &= seen_near[:, k]
        elif multi:  # nur auf einen freien Ort ablegen / nur aufnehmen, wenn der Ort danach leer ist
            can_put[:, k] &= before[:, k] < 0.5
            can_take[:, k] &= after[:, k] < 0.5

    # --- Viterbi
    INF = 1e18
    D = np.full((n, K + 1), INF)
    B = np.zeros((n, K + 1), int)
    if k0 >= 0:
        D[0, k0] = E[0, k0]
        if not multi:
            D[0, K] = 10.0 + E[0, K]  # Objekt schon zu Beginn in der Hand: unwahrscheinlich, aber möglich
    else:
        D[0, K] = E[0, K]  # nach einem Schnitt: Objekt ist in der Hand
        # … oder wurde genau am Schnitt abgelegt (T21: abgestellt 0,3 s vor dem Schnitt, die Hand löst sich erst in
        # der nächsten Einstellung): ruhend beginnen wie nach einem Ablegen – nur an einem freien Ort, an dem die Hand ist
        start_put = can_put[0] & (before[0] < 0.5) if K else np.zeros(0, bool)
        D[0, :K] = np.where(start_put, enter + extra[0] + E[0, :K], INF)
    for t in range(1, n):
        prev = D[t - 1]
        # ruht an k: bleibt (0) oder wird abgelegt (Hand → k, nur wenn Hand dort)
        stay = prev[:K]
        put = np.where(can_put[t], prev[K] + enter + W_OCCUPIED * before[t] + extra[t], INF)
        D[t, :K] = np.minimum(stay, put) + E[t, :K]
        B[t, :K] = np.where(stay <= put, np.arange(K), K)
        # in der Hand: bleibt oder wird von einem Ort k aufgenommen (nur wenn Hand dort)
        take = np.where(can_take[t], prev[:K] + C_SWITCH + W_OCCUPIED * after[t] + extra[t], INF)
        j = int(np.argmin(take)) if K else 0
        if K and take[j] < prev[K]:
            D[t, K], B[t, K] = take[j] + E[t, K], j
        else:
            D[t, K], B[t, K] = prev[K] + E[t, K], K
    best = float(D[-1].min())
    static = float(E[:, k0].sum()) if k0 >= 0 else np.inf
    gain = static - best if np.isfinite(static) and best < INF / 2 else 0.0
    state = np.zeros(n, int)
    state[-1] = int(np.argmin(D[-1]))
    for t in range(n - 1, 0, -1):
        state[t - 1] = B[t, state[t]]
    state = np.where(state == K, -1, state)
    state = min_dwell(state, max(1, int(round(MIN_DWELL / dt))))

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
    return StateResult(track, places, k0, events, free, ref_hist, o, gain=gain)


def min_dwell(state: np.ndarray, min_frames: int) -> np.ndarray:
    """Physikalische Mindestdauern: Ein Objekt ruht nicht für einen Augenblick zwischen zwei Tragephasen (→ getragen),
    und ein "Greifen", das nach einem Augenblick am selben Ort endet, ist kein Greifen (→ ruht). Ohne das flackerte der
    Zustand bei schlecht erkannter Hand im Einzelbildtakt (T23: 30 Greif-/Ablegewechsel in 3 s)."""
    st = np.asarray(state).copy()
    n = len(st)
    for _ in range(3):  # wenige Durchgänge genügen (Segmente verschmelzen paarweise)
        changed = False
        bounds = np.flatnonzero(np.diff(st)) + 1
        starts, ends = np.r_[0, bounds], np.r_[bounds, n]
        for a, b in zip(starts, ends):
            if b - a >= min_frames or a == 0 or b == n:
                continue
            before, after = st[a - 1], st[b]
            if st[a] >= 0 and before == -1 and after == -1:  # kurze Ruhe zwischen zwei Tragephasen
                st[a:b] = -1
                changed = True
            elif st[a] == -1 and before >= 0 and before == after:  # kurzes "Greifen" am selben Ort
                st[a:b] = before
                changed = True
        if not changed:
            break
    return st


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
    busy: np.ndarray | None = None,
    multi: bool = False,
    blocked: list | None = None,
) -> StateResult | None:
    """Zustandsfolge über mehrere Einstellungen (Schnitte). Pro Einstellung eigene Ruheorte (Bildkoordinaten sind nur
    innerhalb einer Einstellung vergleichbar). Fortsetzung über den Schnitt: endet eine Einstellung "in der Hand",
    beginnt die nächste so; sonst am Ort mit dem ähnlichsten Farbprofil (dasselbe Objekt aus anderer Perspektive)."""
    if len(ranges) <= 1:
        res = track_object_states(dets, hand, video_size, fps, start_box=start_box, busy=busy, multi=multi, blocked=blocked)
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
        kw = {"busy": busy[a:b] if busy is not None else None, "multi": multi,
              "blocked": [(np.asarray(m)[a:b], box) for m, box in blocked or []]}  # fmt: skip
        if ref_hist is None:  # erste Einstellung mit Objekt
            r = track_object_states(sd, sh, video_size, fps, start_box=start_box, **kw)
        elif last_state == -1:
            r = track_object_states(sd, sh, video_size, fps, start_mode="hand", ref_hist=ref_hist, ref_size=ref_size, **kw)
        else:
            r = track_object_states(sd, sh, video_size, fps, start_mode="appearance", ref_hist=ref_hist, ref_size=ref_size, **kw)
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
            places.append(Place(pl.box, pl.center, pl.size, frames, pl.hist, pl.strength, None,
                                pl.support + off if pl.support is not None else None))  # fmt: skip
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
    # Wechsel genau am Schnitt (Einstellung endet "in der Hand", nächste beginnt ruhend – abgelegt, während die andere
    # Kamera lief) als Ereignis festhalten; sonst fehlte dem Objekt das Ablegen (T22: Röhrchen)
    for a, _, _ in good[1:]:
        if a > 0 and state[a - 1] == -1 and state[a] >= 0 and not any(abs(te - dets.t[a]) < 1e-6 for _, te, _ in events):
            events.append(("loslassen", float(dets.t[a]), int(state[a])))
        elif a > 0 and state[a - 1] >= 0 and state[a] == -1 and not any(abs(te - dets.t[a]) < 1e-6 for _, te, _ in events):
            events.append(("greifen", float(dets.t[a]), int(state[a - 1])))
    events.sort(key=lambda e: e[1])
    first = good[0][2]
    meta = {"method": "prompt", "places": len(places), "start_place": int(first.start_place), "events": events,
            "shots": [[a, b] for a, b, _ in parts], "start": dets.meta.get("start"), "end": dets.meta.get("end"),
            "stride": dets.meta.get("stride")}  # fmt: skip
    track = ObjectTrack(dets.t.copy(), hand.frame_idx.copy(), np.ones(n, bool), boxes, W, H, fps, meta, detected, state)
    free = np.hstack(free_cols) if free_cols else np.zeros((n, 0), bool)
    gain = float(sum(r.gain for _, _, r in good))
    return StateResult(track, places, first.start_place, events, free, first.ref_hist, first.object_size, bounds, gain)


# ---------------------------------------------------------------------------------------------- mehrere Objekte
def _complete(res: StateResult, min_carry: float = MIN_CARRY) -> bool:
    """Mindestens einmal gegriffen, mindestens `min_carry` s getragen und danach abgelegt."""
    tr = res.track
    from vidlearn.video.retarget import _runs

    for a, b in _runs(tr.state == -1):
        if a > 0 and b < len(tr) and tr.t[b] - tr.t[a] >= min_carry:
            return True
    return False


def _first_grasp(res: StateResult) -> float:
    return next((te for kind, te, _ in res.events if kind == "greifen"), np.inf)


def _padded(mask: np.ndarray, t: np.ndarray, pad: tuple[float, float]) -> np.ndarray:
    """Tragephasen (True-Läufe) um pad = (davor, danach) Sekunden verlängert."""
    from vidlearn.video.retarget import _runs

    out = mask.copy()
    for a, b in _runs(mask):
        out[(t >= t[a] - pad[0]) & (t <= t[b - 1] + pad[1])] = True
    return out


def _regrasps_released(r: StateResult, chosen: list[StateResult], ranges, gap: float = SAME_OBJECT_GAP) -> bool:
    """Beginnt Objekt r damit, dass es kurz nach dem Ablegen eines schon gewählten Objekts am selben Ort gegriffen wird?
    Dann ist es dasselbe Objekt (T23: Hand + abgelegter Würfel als zweites Objekt erkannt)."""
    g = next(((te, k) for kind, te, k in r.events if kind == "greifen"), None)
    if g is None:
        return False
    tg, kg = g
    box_g = r.places[kg].box if kg >= 0 else None
    if box_g is None:
        return False
    shot = lambda te: next((i for i, (a, b) in enumerate(ranges) if r.track.t[a] <= te <= r.track.t[b - 1]), -1)  # noqa: E731
    for c in chosen:
        for kind, te, k in c.events:
            if kind != "loslassen" or k < 0 or not (0 <= tg - te <= gap) or shot(te) != shot(tg):
                continue
            bc = c.places[k].box
            size = np.sqrt(bc[2] * bc[3])
            d = np.linalg.norm((np.asarray(box_g[:2]) + np.asarray(box_g[2:]) / 2) - (np.asarray(bc[:2]) + np.asarray(bc[2:]) / 2))
            if d <= size:
                return True
    return False


def track_objects(
    dets: FrameDetections,
    hand: HandTrack,
    video_size: tuple[int, int],
    fps: float,
    ranges: list[tuple[int, int]] | None = None,
    max_objects: int = MAX_OBJECTS,
    min_gain: float = MIN_GAIN,
) -> list[StateResult]:
    """Mehrere bewegte Objekte, nacheinander bestimmt. Kandidaten sind die anfangs sichtbaren Orte der ersten
    Einstellung mit Hand; je Runde wird für jeden Kandidaten die Zustandsfolge berechnet (Stapelorte erlaubt, Hand
    in den Tragephasen schon gewählter Objekte belegt) und das Objekt mit dem größten Kostenvorteil gegenüber
    "bleibt liegen" übernommen – solange es vollständig gegriffen und abgelegt wird und der Vorteil mindestens
    `min_gain` beträgt. Ergebnis nach erstem Greifen sortiert (ohne Verfeinerung der Zeitpunkte)."""
    from vidlearn.video.objects import _iou

    n = len(dets.t)
    ranges = list(ranges) if ranges else [(0, n)]
    # Kandidaten aus der ersten *ausreichend langen* Einstellung mit Hand (Set B TT14: die erste "Einstellung" war ein
    # 0,9 s langer, überbelichteter Schnipsel – dort war kaum ein Objekt sicher zu sehen)
    longest = max(b - a for a, b in ranges)
    a, b = next(((a, b) for a, b in ranges if hand.valid[a:b].sum() >= 3 and b - a >= min(2.0 * fps, 0.5 * longest)),
                next(((a, b) for a, b in ranges if hand.valid[a:b].sum() >= 3), ranges[0]))  # fmt: skip
    sd, sh = _slice_dets(dets, a, b), _slice_hand(hand, a, b)
    places = build_places(sd, b - a, max_size=MAX_SIZE_HANDS * hand_size(sh))
    early = sd.t <= sd.t[0] + 0.3 * max(sd.t[-1] - sd.t[0], 0.1)
    cands = sorted((p for p in places if p.frames[early].mean() >= 0.3), key=lambda p: -p.strength)
    busy = np.zeros(n, bool)
    blocked: list[tuple[np.ndarray, np.ndarray]] = []  # (Frames, Box): dort liegt ein gewähltes Objekt
    chosen: list[StateResult] = []
    used: list[np.ndarray] = []  # Ortsboxen (erste Einstellung) bereits gewählter Objekte
    for _ in range(max_objects):
        best = None
        for p in cands:
            if any(_iou(p.box, u) > 0.3 for u in used):
                continue
            r = track_object_states_shots(dets, hand, video_size, fps, ranges, start_box=p.box, busy=busy, multi=True,
                                          blocked=blocked)  # fmt: skip
            if r is None or not _complete(r) or _regrasps_released(r, chosen, ranges):
                continue
            if best is None or r.gain > best.gain:
                best = r
        if best is None or best.gain < min_gain:
            break
        chosen.append(best)
        busy |= _padded(best.track.state == -1, dets.t, BUSY_PAD)
        st = best.track.state
        t_g = _first_grasp(best)
        k0 = best.start_place
        # Bleibt der Startort nach dem Greifen belegt, stand dort ein zweites Objekt (z. B. dahinter, beide als eine
        # Box erkannt) – dann bleibt er Kandidat und ist während der anfänglichen Ruhe nicht gesperrt.
        after_g = (dets.t >= t_g) & (dets.t <= t_g + OCCUPANCY_WINDOW)
        shared = k0 >= 0 and after_g.any() and best.places[k0].frames[after_g].mean() >= 0.5
        for k in np.unique(st[st >= 0]):
            mask = st == k
            if k == k0 and shared:
                mask = mask & (dets.t > t_g)
            blocked.append((mask, best.places[k].box))
        used += [best.places[k].box for k in np.unique(st[a:b][st[a:b] >= 0]) if not (k == k0 and shared)]
    return sorted(chosen, key=_first_grasp)


def _box_at(res: StateResult, te: float, after: bool, window: float = 1.0) -> np.ndarray:
    """Box des ruhenden Objekts kurz nach (bzw. vor) dem Zeitpunkt te."""
    tr = res.track
    m = ((tr.t >= te) & (tr.t <= te + window)) if after else ((tr.t <= te) & (tr.t >= te - window))
    m &= tr.state >= 0
    if not m.any():
        return tr.boxes[min(int(np.searchsorted(tr.t, te)), len(tr) - 1)].astype(float)
    return np.median(tr.boxes[m], axis=0)


SITS_OVERLAP = 0.6  # "steht auf": so viel der schmaleren Breite überlappt (echte Stapel ≥ 0,65; T22 daneben 0,51)


def _sits_on(top, below) -> bool:
    """Objekt `top` steht im Bild auf `below`: waagrecht überlappend, Oberkante darüber, Unterkante zwischen
    0,8 Objekthöhen über der Oberkante von `below` (Box am Bildrand oder durch den Turm oft verkürzt) und dessen
    Unterkante (in Schrägsicht steht es auf der Deckfläche, die im Bild unter der Oberkante liegt). Überlappt nur die
    halbe Breite, läge die Mitte genau über der Kante und das Objekt würde kippen – dann steht es daneben (SITS_OVERLAP)."""
    tx, ty, tw, th = top
    bx, by, bw, bh = below
    overlap = max(0.0, min(tx + tw, bx + bw) - max(tx, bx)) / max(min(tw, bw), 1e-9)
    bottom = ty + th
    return overlap >= SITS_OVERLAP and ty < by and by - 0.8 * th <= bottom <= by + 1.1 * bh


def _support(results: list[StateResult], i: int, k: int, te: float, level: list[int] | None = None) -> int | None:
    """Worauf Objekt i beim Ablegen an Ort k gestellt wurde: Index eines anderen Objekts, -1 = auf etwas
    Unverfolgtem (Stapelort ohne bewegtes Objekt darunter), None = auf dem Tisch. Passen mehrere Objekte (Turm),
    gilt das oberste."""
    from vidlearn.task.spec import _iou

    level = level or [0] * len(results)
    place = results[i].places[k] if k >= 0 else None
    box_i = _box_at(results[i], te, after=True)
    others = [j for j in range(len(results)) if j != i]

    def resting(j):
        tj = results[j].track
        idx = min(int(np.searchsorted(tj.t, te)), len(tj) - 1)
        return tj.state[idx] >= 0, tj.boxes[idx]

    if place is not None and place.support is not None:
        sup = results[i].places[place.support].box
        hits = [j for j in others if resting(j)[0] and _iou(resting(j)[1], sup) > 0.3]
        return max(hits, key=lambda j: level[j]) if hits else -1
    hits = [j for j in others if resting(j)[0] and _sits_on(box_i, _box_at(results[j], te, after=False))]
    return max(hits, key=lambda j: level[j]) if hits else None


def _carries(res: StateResult) -> list[list]:
    """Tragephasen aus den Ereignissen: [i_greifen, t_greifen, i_loslassen, t_loslassen] (Indizes in res.events,
    fehlende Seite None)."""
    out, open_ = [], None
    for j, (kind, te, _) in enumerate(res.events):
        if kind == "greifen":
            open_ = [j, te, None, None]
            out.append(open_)
        elif open_ is not None:
            open_[2], open_[3] = j, te
            open_ = None
    return out


def enforce_one_hand(results: list[StateResult], gap: float = 0.1) -> int:
    """Nach der Verfeinerung der Zeitpunkte: Eine Hand hält höchstens ein Objekt. Überlappt eine Tragephase die eines
    Objekts mit stärkerem Beleg (gain), weicht das schwächere aus – sein Greifen rückt hinter das Ablegen des anderen
    bzw. sein Ablegen vor dessen Greifen; dazwischen ruht es am bisherigen Ort. (T22: Das Röhrchen ist in der
    Seitenansicht kaum erkannt; sein geschätztes Greifen fiel in die Zeit, in der die Hand den Würfel hielt.)
    Gibt die Zahl der Korrekturen zurück. Ändert events und track.state."""
    order = sorted(range(len(results)), key=lambda i: -results[i].gain)
    fixed = 0
    for rank, i in enumerate(order):
        r = results[i]
        t, st = r.track.t, r.track.state
        for c in _carries(r):
            jg, tg, jr, tr = c
            for jj in order[:rank]:  # stärkere Objekte
                for _, ga, _, ra in _carries(results[jj]):
                    ra = ra if ra is not None else t[-1]
                    end = tr if tr is not None else t[-1]
                    if ga <= tg < ra and ra + gap < end - 0.2:  # Greifen während das andere getragen wird
                        k = r.events[jg][2]
                        st[(t >= tg) & (t < ra + gap)] = k
                        r.events[jg] = ("greifen", float(ra + gap), k)
                        c[1] = tg = ra + gap
                        fixed += 1
                    elif tr is not None and ga < tr <= ra and tg < ga - gap - 0.2:  # Ablegen während das andere getragen wird
                        k = r.events[jr][2]
                        st[(t > ga - gap) & (t <= tr)] = k
                        r.events[jr] = ("loslassen", float(ga - gap), k)
                        c[3] = tr = ga - gap
                        fixed += 1
    return fixed


def object_steps(results: list[StateResult]) -> list[dict]:
    """Schrittfolge aus den Zustandsfolgen mehrerer Objekte: je Tragephase {obj, t_grasp, t_release, on,
    grasp_level, release_level}; on = Index des Objekts, auf das abgelegt wurde (-1 = unverfolgtes Objekt,
    None = Tisch); level = Anzahl Objekte darunter (0 = auf dem Tisch)."""
    level = [0] * len(results)
    evs = sorted((te, 0 if kind == "loslassen" else 1, kind, k, i) for i, r in enumerate(results) for kind, te, k in r.events)
    steps, open_ = [], {}
    for te, _, kind, k, i in evs:
        if kind == "greifen":
            open_[i] = {"obj": i, "t_grasp": float(te), "t_release": None, "on": None, "grasp_level": level[i],
                        "release_level": None}  # fmt: skip
            continue
        st = open_.pop(i, None) or {"obj": i, "t_grasp": None, "grasp_level": level[i]}
        on = _support(results, i, k, te, level)
        level[i] = (level[on] + 1 if on >= 0 else 1) if on is not None else 0
        st.update(t_release=float(te), on=on, release_level=level[i])
        steps.append(st)
    steps += list(open_.values())
    return sorted(steps, key=lambda s: s["t_grasp"] if s["t_grasp"] is not None else -1.0)


# Die Erkennungen widersprechen dem Drehbuch nur, wenn Name und Gegenstand eindeutig zusammengehören: so viel Anteil hat der Name an seinen
# Erkennungen, und so viel Anteil hat er an allen Erkennungen dieses Namens
OWN_NAME, ONLY_ONE = 0.6, 0.7


def object_names(results: list[StateResult], dets: FrameDetections, told: list[int | None] | None = None) -> list[int]:
    """Objektgruppe (Index in dets.meta["groups"]) je Objekt: Erkennungen am ruhenden Objekt werden nach den
    Begriffen ihrer Gruppe gezählt; Zuordnung nach dem Anteil je Gruppe (Begriffe, die mehreren Gruppen angehören,
    zählen nicht).
    told: laut Drehbuch heißt der Gegenstand so (None = unbekannt, dann zählt die Mehrheit seiner eigenen Erkennungen); mehrere dürfen gleich
    heißen. Die Objekterkennung widerspricht nur mit einem Namen, den sie (fast) allein diesem Gegenstand gibt (TT4: "blue box" statt zweimal
    "brown beer") – ähnliche kann sie nicht trennen (YT27: jeder Stein war "orange candy"). Ohne told trägt jede Gruppe höchstens einen Gegenstand
    (vorgegebene Namen: je Begriff ein Exemplar) – bei fünf gleichen Dosen hieß so eine "can", die übrigen bekamen die restlichen Namen
    (YT24: "blue pen")."""
    groups = dets.meta.get("groups") or [dets.meta.get("prompts", [])]
    prompts = dets.meta.get("prompts", [])
    owner = {t: [g for g, terms in enumerate(groups) if t in terms] for t in prompts}
    S = np.zeros((len(results), len(groups)))
    for i, r in enumerate(results):
        tr = r.track
        for f in np.flatnonzero(tr.state >= 0):
            for m in np.flatnonzero(dets.frame == f):
                gs = owner.get(prompts[dets.label[m]], []) if 0 <= dets.label[m] < len(prompts) else []
                if len(gs) == 1 and _iou_boxes(dets.box[m], tr.boxes[f]) > 0.5:
                    S[i, gs[0]] += dets.score[m]
    share = S / np.maximum(S.sum(0, keepdims=True), 1e-9)
    if told is not None:
        best, k = S.argmax(1), np.arange(len(S))
        sure = (S[k, best] >= np.maximum(OWN_NAME * S.sum(1), 1e-9)) & (share[k, best] >= ONLY_ONE)
        return [int(b) if g is None or s else g for b, s, g in zip(best, sure, told)]
    out = [-1] * len(results)
    free_g = set(range(len(groups)))
    for _ in range(min(len(results), len(groups))):
        cand = [(share[i, g], i, g) for i in range(len(results)) if out[i] < 0 for g in free_g]
        if not cand:
            break
        v, i, g = max(cand)
        if v <= 0:
            break
        out[i] = g
        free_g.discard(g)
    rest = sorted(free_g)
    for i in range(len(results)):  # ohne eindeutige Erkennung: übrige Gruppen der Reihe nach
        if out[i] < 0:
            out[i] = rest.pop(0) if rest else min(i, len(groups) - 1)
    return out


def _iou_boxes(a, b) -> float:
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return float(inter / max(a[2] * a[3] + b[2] * b[3] - inter, 1e-9))


def combine_objects(results: list[StateResult], groups: list[int], group_names: list[list[str]]) -> ObjectTrack:
    """Mehrere Objektspuren zu einer ObjectTrack zusammenfassen: state = -1, solange irgendein Objekt in der Hand
    ist (Greifzustand des Roboters), Box = aktives Objekt (in der Hand, sonst das als Nächstes gegriffene bzw. das
    zuletzt gegriffene). Die Einzelspuren stehen in obj_state/obj_boxes, Schritte und Namen in meta."""
    tr0 = results[0].track
    n, M = len(tr0), len(results)
    obj_state = np.stack([r.track.state for r in results], 1)
    obj_boxes = np.stack([r.track.boxes for r in results], 1)
    obj_det = np.stack([r.track.detected for r in results], 1)
    in_hand = obj_state == -1
    grasps = sorted((te, i) for i, r in enumerate(results) for kind, te, _ in r.events if kind == "greifen")
    active = np.zeros(n, int)
    for f in range(n):
        h = np.flatnonzero(in_hand[f])
        if len(h):
            active[f] = h[-1]
            continue
        nxt = next((i for te, i in grasps if te >= tr0.t[f]), None)
        active[f] = nxt if nxt is not None else (grasps[-1][1] if grasps else 0)
    rows = np.arange(n)
    state = np.where(in_hand.any(1), -1, obj_state[rows, active])
    names = [group_names[g][0] if 0 <= g < len(group_names) and group_names[g] else f"Objekt {i + 1}" for i, g in enumerate(groups)]
    if len(set(names)) < len(names):  # gleicher Prompt für mehrere Objekte: durchnummerieren
        names = [f"{n} {i + 1}" for i, n in enumerate(names)]
    steps = object_steps(results)
    events = sorted([(kind, float(te), int(k), i) for i, r in enumerate(results) for kind, te, k in r.events], key=lambda e: e[1])
    meta = {**tr0.meta, "method": "prompt", "events": events, "steps": steps,
            "objects": [{"name": names[i], "group": int(groups[i]), "gain": round(float(r.gain), 1),
                         "start_box": [round(float(v), 1) for v in r.places[r.start_place].box] if r.start_place >= 0 else None}
                        for i, r in enumerate(results)]}  # fmt: skip
    return ObjectTrack(tr0.t.copy(), tr0.frame_idx.copy(), np.ones(n, bool), obj_boxes[rows, active].copy(), tr0.width,
                       tr0.height, tr0.fps, meta, obj_det[rows, active].copy(), state, obj_boxes, obj_state)  # fmt: skip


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
def choose_interacting_hand(track: HandTrack, dets: FrameDetections, ranges: list[tuple[int, int]], near_factor: float = 0.3,
                            move_hands: float = 0.5, window_s: float = 0.5):  # fmt: skip
    """Pro Einstellung die Hand wählen, die mit dem Objekt hantiert: gezählt werden Frames, in denen die Hand an einer
    Objekterkennung ist *und* sich bewegt (Handteller in ±window_s um mehr als move_hands Handgrößen versetzt) – eine
    ruhende Hand neben den Objekten zählt nicht (T23: sie lag neben dem Turm und gewann am Schnitt). Bei Gleichstand
    bleibt es dieselbe physische Hand wie in der vorigen Einstellung (links/rechts aus meta["hands_per_shot"]).
    Gibt (HandTrack mit ggf. vertauschter Haupthand, Wahl je Einstellung) zurück."""
    if track.alt_valid is None:
        return track, ["haupt"] * len(ranges)
    out, choice = track, []
    size = np.sqrt(dets.box[:, 2] * dets.box[:, 3]) if len(dets.box) else np.zeros(0)
    labels = track.meta.get("hands_per_shot") or []
    win = max(1, int(round(window_s * track.fps)))
    prev_label = None
    for s_i, (a, b) in enumerate(ranges):
        scores = []
        for alt in (False, True):
            lm = (track.alt_image_lm if alt else track.image_lm)[:, :, :2] * [track.width, track.height]
            va = track.alt_valid if alt else track.valid
            palm = lm[:, [WRIST, 5, MIDDLE_MCP, 13, 17]].mean(axis=1)
            pts_v = lm[a:b][va[a:b]]
            hsz = float(np.median(np.linalg.norm(pts_v[:, MIDDLE_MCP] - pts_v[:, WRIST], axis=1))) if len(pts_v) else 100.0
            moving = near = 0
            for i in range(a, b):
                if not va[i]:
                    continue
                for m in np.flatnonzero(dets.frame == i):
                    if size[m] <= MAX_SIZE_HANDS * hsz and _box_distance(lm[i], dets.box[m]) <= near_factor * size[m]:
                        near += 1
                        j0, j1 = max(a, i - win), min(b, i + win + 1)
                        P = palm[j0:j1][va[j0:j1]]
                        moving += bool(len(P) > 1 and np.linalg.norm(P.max(axis=0) - P.min(axis=0)) > move_hands * hsz)
                        break
            scores.append((moving, near))
        main_label = labels[s_i] if s_i < len(labels) else None
        other_label = {"left": "right", "right": "left"}.get(main_label)
        if scores[1] > scores[0] and scores[1][0] > scores[0][0]:
            use_alt = True
        elif scores[1][0] == scores[0][0] and prev_label is not None and other_label == prev_label:
            use_alt = True  # Gleichstand bei der Bewegung: dieselbe physische Hand wie zuvor
        else:
            use_alt = scores[1][0] == scores[0][0] and scores[1][1] > scores[0][1] and prev_label is None
        if use_alt:
            out = out.swapped(a, b)
            choice.append("andere")
        else:
            choice.append("haupt")
        prev_label = (other_label if use_alt else main_label) or prev_label
    return out, choice


def apply_hand_choice(track: HandTrack, ranges: list[tuple[int, int]], choice: list[str]) -> HandTrack:
    """Gespeicherte Wahl (choose_interacting_hand) erneut anwenden, z. B. beim Laden aus dem Cache."""
    for (a, b), c in zip(ranges, choice):
        if c == "andere":
            track = track.swapped(a, b)
    return track
