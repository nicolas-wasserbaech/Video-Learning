"""Tragephasen aus der Hand: Welches Objekt greift die Hand, wann, und wo legt sie es ab?

Statt zuerst die *genannten* Objekte zu suchen und dann zu prüfen, welches sich bewegt (object_states), beginnt
dieser Weg bei der Hand:
1. **Greif-Kandidaten:** Der Handteller verweilt an einer Stelle und entfernt sich danach – dort könnte gegriffen
   worden sein (großzügig, lieber zu viele).
2. **Was liegt dort?** Im letzten freien Bild vor dem Verweilen (keine Hand an der Stelle) markiert ein Punkt an der
   späteren Greifstelle das Objekt für SAM 2 (klassenunabhängig, ohne Namen), das seine Maske Bild für Bild verfolgt.
3. **Tragephase nur mit Evidenz:** Die Maske muss sich deutlich verschieben (≥ MOVE_SIZES Objektgrößen) und dabei
   an der Hand sein (oder die Hand ist nicht zu sehen). Losgelassen ist es, wenn die Maske ruht und die Hand sich
   von ihr getrennt hat. Kandidaten, an denen sich nichts bewegt, kosten nur wenige Sekunden Verfolgung.
4. **Zeitpunkte** wie in object_states.refine_events auf den Kontakt bezogen (interaction.contact_grasp_time /
   contact_release_time), aber aus der Maskenbewegung statt aus einem CSRT-Lauf.
Über einen Schnitt: Endet eine Einstellung mit dem Objekt in der Hand, wird in der nächsten an der Greifstelle der
Hand nachgesehen, ob sie dort etwas mitbewegt ("in der Hand" nur mit Evidenz). Welche Tragephasen zum selben Objekt
gehören, entscheidet erst link_carries (gemeinsame Zuordnung über Ort und Aussehen).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from vidlearn.video.hands import INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP, THUMB_TIP, WRIST, HandTrack
from vidlearn.video.interaction import (_runs, contact_grasp_time, contact_release_time, hand_opening_time, motion_onset,
                                        object_speed, palm_speed)

MAX_LEARNED = 10  # höchstens so viele bewegte Gegenstände mit Drehbuch (so viele Würfel fasst die Szene)
STRIDE = 2  # jedes wievielte Bild der Handspur SAM sieht
DWELL_HANDS = 1.0  # Handteller ruht: langsamer als so viele Handgrößen/s (geglättet; Erkennungszittern ≈ 0,6–0,9)
DWELL_SMOOTH = 0.1  # Glättung der Handteller-Geschwindigkeit für die Kandidatensuche [s]
MIN_DWELL = 0.1  # [s]
FORESHORTEN_MAX = 2.0  # Handgröße für Bewegungsschwellen mindestens robuste Größe / so viel (_shot_hand_scale)
DEPART_HANDS = 1.0  # nach dem Verweilen entfernt sich der Handteller um mindestens so viele Handgrößen …
DEPART_WINDOW = 2.5  # … innerhalb dieser Zeit [s]
FREE_HANDS = 0.6  # freier Blick: Hand (konvexe Hülle der Landmarks) nicht näher an der Greifstelle [Handgrößen]
FREE_SEARCH = 4.0  # so weit vor dem Verweilen nach einem freien Blick suchen [s]
OBJ_HANDS = (0.2, 3.0)  # plausible Objektgröße (Wurzel der Maskenfläche) [Handgrößen]
MAX_AREA = 0.2  # Masken über diesem Bildanteil sind Tisch/Hintergrund
GROW_MAX = 3.0  # Maske größer als so viel × Ausgangsfläche: auf Hand/Arm übergelaufen, Bild zählt nicht
MOVE_SIZES = 0.5  # bewegt: Verschiebung mindestens so viele Objektgrößen
MIN_CARRY = 0.5  # Bewegungsbeginn bis Loslassen mindestens so lange (innerhalb einer Einstellung) [s]
FAR_SIZES = 1.0  # deutlich weggetragen (danach zählt ein Ablegen auch nahe am Ausgangsort)
NO_MOVE_STOP = 2.5  # kein Bewegungsbeginn bis so lange nach dem Verweilen → kein Greifen, Verfolgung abbrechen [s]
HAND_AT_HANDS = 0.6  # Hand an der Maske: ein Landmark höchstens so weit von der Maskenbox [Handgrößen]
LIFT_WINDOW = 0.5  # um das erste Anheben (±) muss eine Hand an der Maske sein [s] …
ONSET_NEAR_FRAMES = 2  # … in mindestens so vielen Bildern (danach darf sie verdeckt oder aus dem Bild sein)
VANISH_MIN = 1.0  # Ort verschwindet mindestens so lange … [s]
VANISH_HAND = 1.5  # … und kurz davor war eine Hand höchstens so weit entfernt [Handgrößen] (oder nicht zu sehen)
REST_FREE = 1.0  # losgelassen: Maske ruht so lange ohne Hand daran [s] (TT1: die Tasse hing 0,5 s still am oberen
#                 Bildrand, die greifende Hand war nicht erkannt – eine kurze Ruhe ohne Hand ist kein Ablegen)
REST_BEFORE = 0.2  # vor dem Bewegungsbeginn ruht das Objekt mindestens so lange (sonst mitten im Tragen erfasst) [s]
STILL_SPEED = 0.3  # Maske ruht (online, grob) [Objektgrößen/s]
AFTER_VIEW = 0.6  # nach dem Loslassen noch so lange verfolgen (freie Ansicht der Ablage) [s]
END_REST = 0.5  # Einstellung endet mit ruhender, verschobener Maske (Hand noch daran): abgelegt am Schnitt [s]
MAX_FOLLOW = 30.0  # höchstens so lange je Kandidat verfolgen [s]
CROP = 160  # Ausschnitt für das Aussehen [px]


@dataclass
class Carry:
    shot: int
    t_grasp: float | None  # None: Einstellung beginnt mit dem Objekt in der Hand (Fortsetzung über einen Schnitt)
    t_release: float | None  # None: Einstellung endet mit dem Objekt in der Hand
    t_onset: float | None  # Bewegungsbeginn der Maske
    t_stop: float | None  # Maske kommt zur Ruhe
    box_before: np.ndarray | None  # ruhend vor dem Greifen (x, y, w, h) [px, Vollbild]
    box_after: np.ndarray | None  # ruhend nach dem Ablegen
    size: float  # Objektgröße [px]
    displacement: float  # größte Verschiebung [Objektgrößen]
    evidence: float  # Anteil der Bewegungsbilder mit Hand an der Maske
    t_track: np.ndarray = field(repr=False, default=None)  # Zeiten der Verfolgung
    boxes: np.ndarray = field(repr=False, default=None)  # (T, 4) Maskenbox je Zeit (NaN = keine Maske)
    crop_before: np.ndarray | None = field(repr=False, default=None)  # freie Ansicht (RGB, Hintergrund grau)
    crop_after: np.ndarray | None = field(repr=False, default=None)
    prompt: tuple | None = None  # (t, x, y) der Markierung
    hand: int = 0  # greifende Hand (0 = Haupthand der übergebenen Handspur, 1 = andere)
    near_hand: np.ndarray | None = field(repr=False, default=None)  # je Verfolgungsbild: Hand an der Maske (-1 = keine)
    who: tuple | None = None  # einzeln verfolgtes Exemplar (movers.Move.who)

    @property
    def interval(self) -> tuple[float, float]:
        a = self.t_grasp if self.t_grasp is not None else (self.t_onset if self.t_onset is not None else -np.inf)
        b = self.t_release if self.t_release is not None else np.inf
        return a, b


# ---------------------------------------------------------------------------------------------- Hilfen
def hand_points(hand: HandTrack, max_gap: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Landmarks in Pixeln, kurze Lücken interpoliert; zweite Rückgabe: Hand (interpoliert) vorhanden."""
    from vidlearn.video.object_states import _filled_hand

    return _filled_hand(hand, max_gap)


def _shot_hand_size(pts: np.ndarray, valid: np.ndarray, world: np.ndarray | None = None) -> float:
    """Handgröße [px] einer Einstellung (pts: Landmarks in Pixeln; world: metrische Landmarks derselben Bilder –
    dann robust gegen perspektivische Verkürzung, hands.hand_sizes_px)."""
    from vidlearn.video.hands import hand_sizes_px

    p = pts[valid]
    if not len(p):
        return 100.0
    return float(np.median(hand_sizes_px(p / 1.0, None if world is None else world[valid], 1, 1)))


def _shot_hand_scale(pts: np.ndarray, valid: np.ndarray, world: np.ndarray | None) -> float:
    """Handgröße für die Bewegungsschwellen einer Einstellung [px]: das alte Maß (Handgelenk–Mittelfinger-Grundgelenk),
    auf das die Schwellen abgestimmt sind (in der üblichen Schrägsicht ist es gegenüber der robusten Größe ≈ 1,6–1,9×
    verkürzt), aber nie kleiner als die robuste Größe / FORESHORTEN_MAX. Eine Hand, die zur Kamera zeigt (TT8: 3,8×),
    wirkte sonst in jeder Bewegung zu schnell und verweilte beim Greifen nie."""
    old = _shot_hand_size(pts, valid)
    if world is None:
        return old
    return max(old, _shot_hand_size(pts, valid, world) / FORESHORTEN_MAX)


def _shot_hand_extent(hands, views, a: int, b: int) -> float | None:
    """Größte robuste Handgröße der Einstellung (für Größenschranken, siehe object_states.hand_extent)."""
    vals = [_shot_hand_size(p[a:b], h.valid[a:b], h.world_lm[a:b]) for h, (p, _) in zip(hands, views)
            if h.valid[a:b].sum() >= 3]  # fmt: skip
    return max(vals) if vals else None


def _box_dist(pts: np.ndarray, box) -> float:
    x, y, w, h = box
    dx = np.maximum(0, np.maximum(x - pts[:, 0], pts[:, 0] - (x + w)))
    dy = np.maximum(0, np.maximum(y - pts[:, 1], pts[:, 1] - (y + h)))
    return float(np.min(np.hypot(dx, dy)))


def _read_frames(video, frame_indices: list[int]):
    """Bilder (RGB) zu aufsteigenden Video-Framenummern, sequentiell gelesen. Absteigende Nummern (Clip rückwärts,
    step_carries): in Stücken vorwärts gelesen und umgedreht ausgegeben."""
    if len(frame_indices) > 1 and frame_indices[0] > frame_indices[-1]:
        for k in range(0, len(frame_indices), 40):
            yield from list(_read_frames(video, list(frame_indices[k : k + 40])[::-1]))[::-1]
        return
    cap = cv2.VideoCapture(str(video))
    try:
        want = list(frame_indices)
        if not want:
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES, want[0])
        idx = want[0]
        k = 0
        while k < len(want):
            ok, bgr = cap.read()
            if not ok:
                return
            if idx == want[k]:
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                k += 1
            idx += 1
    finally:
        cap.release()


def masked_crop(rgb: np.ndarray, mask: np.ndarray, size: int = CROP) -> np.ndarray | None:
    """Quadratischer Ausschnitt um die Maske, Hintergrund grau (für Aussehens-Vergleiche)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    s = int(max(x1 - x0, y1 - y0) * 1.1) + 2
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    H, W = mask.shape
    a0, b0 = max(0, cx - s // 2), max(0, cy - s // 2)
    a1, b1 = min(W, a0 + s), min(H, b0 + s)
    img = rgb[b0:b1, a0:a1].copy()
    img[~mask[b0:b1, a0:a1]] = 128
    out = np.full((s, s, 3), 128, np.uint8)
    out[: img.shape[0], : img.shape[1]] = img
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------------------------- Kandidaten
@dataclass
class Candidate:
    i_start: int  # Verweilen (Index der Handspur)
    i_end: int
    point: np.ndarray  # Greifstelle (x, y) [px]
    i_prompt: int  # freier Blick
    held: bool = False  # Einstellung beginnt mit dem Objekt in der Hand (Fortsetzung)
    hand: int = 0  # 0 = Haupthand, 1 = andere Hand der Handspur
    why: str = ""  # Grund, falls keine Tragephase (Diagnose)
    box: np.ndarray | None = None  # Ortsbox (Kandidat aus der Objekterkennung) – Markierung als Box
    alts: list | None = None  # Ersatz-Markierungen, falls die erste Maske unplausibel ist (z. B. Tisch statt Würfel)
    # Fortsetzung über das Objekt (Option zustandswechsel): gehaltenes Objekt nach einem Schnitt, markiert über seine
    # Erkennungsbox statt über die Hand – die tragende Hand ist dann oft angeschnitten und nicht erkannt
    by_object: bool = False
    rest_at: list | None = None  # Ortswechsel: Stellen (Boxen), an denen die Objekterkennung es danach ruhen sieht
    # gelerntes Verstehen (step_carries): Greifen und Ablegen stehen schon fest [s] (Ablegen None = über den Schnitt gehalten),
    # gesucht ist nur noch das Objekt. still_ok: auch eine Maske gilt, die sich nicht (mehr) bewegt
    span: tuple[float, float | None] | None = None
    still_ok: bool = False
    blind: bool = False  # in dieser Zeit ist kaum eine Hand erkannt: die bewegte Maske genügt, eine Hand daran wird nicht verlangt
    may_stay: bool = False  # das andere Ende liegt hinter einem Schnitt: das Objekt kann dort schon fast am Ziel gewesen sein
    rejected: list | None = None  # Boxen schon verworfener Masken an dieser Stelle – andere Maskenvorschläge versuchen


def grasp_candidates(hand: HandTrack, pts: np.ndarray, have: np.ndarray, a: int, b: int, hs: float, views=None,
                     h: int = 0) -> list[Candidate]:  # fmt: skip
    """Stellen, an denen der Handteller verweilt und sich danach entfernt (je mit freiem Blick davor – frei von
    allen Händen in `views`)."""
    from vidlearn.video.interaction import _smooth

    t = hand.t
    sub = _slice(hand, a, b)
    dt0 = float(np.median(np.diff(t[a:b]))) if b - a > 1 else 1 / 30
    v = _smooth(palm_speed(sub, hs), DWELL_SMOOTH / dt0)
    palm = pts[a:b][:, [WRIST, 5, MIDDLE_MCP, 13, 17]].mean(1)
    grasp = 0.5 * (pts[a:b, THUMB_TIP] + pts[a:b, INDEX_TIP])
    ok = have[a:b]
    dt = float(np.median(np.diff(t[a:b]))) if b - a > 1 else 1 / 30
    out: list[Candidate] = []
    for s, e in _runs((v < DWELL_HANDS) & ok):
        if (e - s) * dt < MIN_DWELL:
            continue
        j1 = min(b - a, e + int(DEPART_WINDOW / dt))
        later = np.flatnonzero(ok[e:j1])
        if not len(later) or np.max(np.linalg.norm(palm[e:j1][later] - palm[e - 1], axis=1)) < DEPART_HANDS * hs:
            continue
        L = np.median(grasp[s:e], axis=0)
        if out and np.linalg.norm(out[-1].point - L) < 0.5 * hs and s + a - out[-1].i_end < 1.0 / dt:
            out[-1].i_end = e + a  # gleiche Stelle, kurz unterbrochen
            continue
        free = _free_view(views or [(pts, have)], a, s + a, L, hs, t)
        if free is None:
            continue  # (Greifen direkt nach einem Schnitt übernimmt der Kandidat am Anfang der Einstellung)
        # Ersatzpunkte: beim Griff mit der ganzen Hand liegt die Mitte zwischen Daumen- und Zeigefingerspitze oft neben dem
        # Objekt (Tisch) – das Objekt liegt dann unter Handteller/Fingern
        lm = np.median(pts[s + a : e + a], axis=0)
        palm_c = lm[[WRIST, 5, MIDDLE_MCP, 13, 17]].mean(0)
        tips = lm[[INDEX_TIP, MIDDLE_TIP, 16]].mean(0)
        alts = [0.5 * (palm_c + tips), lm[MIDDLE_MCP], lm[INDEX_TIP], lm[MIDDLE_TIP], lm[THUMB_TIP]]
        out.append(Candidate(s + a, e + a, L, free, hand=h, alts=alts))
    return out


def place_candidates(dets, views, a: int, b: int, hs: float, t, size_hs: float | None = None) -> list[Candidate]:
    """Kandidaten aus der Objekterkennung: Orte (gleiche Stelle über die Zeit), die nach Handnähe verschwinden – für
    schnelle Griffe ohne messbares Verweilen und Hände, die genau beim Greifen verloren gehen (TT1: Taschenlampe vom
    Bildrand). Markierung = Ortsbox im letzten freien Blick."""
    from vidlearn.video.object_states import MAX_SIZE_HANDS, _slice_dets, build_places

    if dets is None or b - a < 3:
        return []
    sd = _slice_dets(dets, a, b)
    dt = float(np.median(np.diff(t[a:b])))
    out = []
    for p in build_places(sd, b - a, max_size=MAX_SIZE_HANDS * max(hs, size_hs or 0.0)):  # Größenschranke: robuste Hand
        seen = p.frames
        if seen.sum() * dt < 0.3:
            continue
        for s, e in _runs(~seen):
            if s == 0 or (e - s) * dt < VANISH_MIN:
                continue  # nie gesehen bzw. nur kurz weg (bis zum Ende weg = genommen)
            i = a + s  # verschwindet hier
            j0 = int(np.searchsorted(t, t[i] - 1.5))
            near = lost = False
            for j in range(max(a, j0), min(b, i + int(0.3 / dt) + 1)):
                vis = [(pp, hv) for pp, hv in views if hv[j]]
                lost |= not vis
                near |= any(_box_dist(pp[j], p.box) <= VANISH_HAND * hs for pp, _ in vis)
            if not (near or lost):
                continue
            # freier Blick: zuletzt gesehen, keine Hand am Ort
            k = i - 1
            free = None
            while k >= max(a, i - int(FREE_SEARCH / dt)):
                if seen[k - a] and _hands_away(views, k, a, b, lambda q: _box_dist(q, p.box), FREE_HANDS * hs, dt):
                    free = k
                    break
                k -= 1
            last_seen = a + int(np.flatnonzero(seen[: s])[-1])
            out.append(Candidate(last_seen, i, p.center.copy(), free if free is not None else last_seen, box=p.box.copy()))
    return out


CONT_SEARCH = 2.0  # Fortsetzung über das Objekt: Erkennungen so lange nach dem Schnitt als Markierung [s]
CONT_MAX = 3  # höchstens so viele Objekt-Markierungen je Schnitt
CONT_SCORE, CONT_DUR = 0.3, 0.4  # sicher bewegt nach dem Schnitt: mittlere Sicherheit der Erkennungen, Dauer der Spur [s]
CONT_ON_OBJECT = 0.5  # … dann liegt eine richtige Fortsetzung in mindestens so vielen Bildern darauf (echte ≥ 0,94, falsche ≤ 0,04)


def _chains(dets, sel: np.ndarray) -> list[list[int]]:
    """Erkennungen sel über die Zeit zu Spuren verketten (Box überlappt die letzte der Spur)."""
    from vidlearn.video.object_states import _iou_boxes

    chains: list[list[int]] = []
    for m in sel[np.argsort(dets.frame[sel], kind="stable")]:
        ious = [(_iou_boxes(dets.box[m], dets.box[ch[-1]]), k) for k, ch in enumerate(chains)
                if dets.frame[ch[-1]] < dets.frame[m]]  # fmt: skip
        best = max(ious, default=(0.0, -1))
        if best[0] > 0.3:
            chains[best[1]].append(m)
        else:
            chains.append([m])
    return chains


def _cut_chains(dets, prev: "Carry", a: int, b: int, hs: float, size_hs: float | None,
                min_score: float = 0.0) -> list[list[int]]:  # fmt: skip
    """Erkennungen der ersten CONT_SEARCH s einer Einstellung [a, b), die zu der am Schnitt offenen Tragephase prev passen
    (gleiche Begriffsgruppe, falls bekannt; plausible Größe), über die Zeit zu Spuren verkettet."""
    from vidlearn.video.object_states import MAX_SIZE_HANDS

    if dets is None or len(dets.box) == 0 or b - a < 3:
        return []
    t = dets.t
    g_prev = None
    if prev.box_before is not None and prev.prompt is not None and prev.t_grasp is not None:
        g_prev = _detected_group(dets, prev.box_before, prev.prompt[0], prev.t_grasp)
    if g_prev is None and prev.boxes is not None:  # (selbst schon Fortsetzung) – zuletzt gesehene Maske
        ok = np.flatnonzero(np.isfinite(prev.boxes).all(1))
        if len(ok):
            k = ok[-1]
            g_prev = _detected_group(dets, prev.boxes[k], prev.t_track[k] - 1.0, prev.t_track[k])
    groups, owner, prompts = _label_groups(dets)
    sel = np.flatnonzero((dets.frame >= a) & (dets.frame < b) & (dets.score >= min_score)
                         & (t[np.clip(dets.frame, 0, len(t) - 1)] <= t[a] + CONT_SEARCH))  # fmt: skip
    size_max = MAX_SIZE_HANDS * max(hs, size_hs or 0.0)
    keep = []
    for m in sel:
        gs = owner.get(prompts[dets.label[m]], []) if 0 <= dets.label[m] < len(prompts) else []
        if g_prev is not None and g_prev not in gs:
            continue
        if OBJ_HANDS[0] * hs <= dets.size[m] <= size_max:
            keep.append(m)
    return _chains(dets, np.array(keep, int))


def _chain_moved(dets, ch: list[int]) -> float:
    """Weg einer Erkennungsspur in Objektgrößen."""
    return float(np.linalg.norm(dets.center[ch[-1]] - dets.center[ch[0]])) / max(float(np.median(dets.size[ch])), 1.0)


def _off_object(dets, prev: "Carry", r: "Carry", a: int, b: int, hs: float, size_hs: float | None) -> bool:
    """Widerspricht die Objekterkennung der Fortsetzung r? Sieht sie das getragene Objekt nach dem Schnitt sicher in
    Bewegung – Gegenstände bewegen sich nur getragen –, muss die Maske darauf liegen (Maskenmitte in der Box; die Maske darf
    nur einen Teil zeigen – Video_9). T22: Der Würfel war zu sehen, die Maske nahm erst Verpackung und Tisch, dann Finger."""
    t = dets.t if dets is not None else None
    shares = []
    for ch in _cut_chains(dets, prev, a, b, hs, size_hs, CONT_SCORE):
        if _chain_moved(dets, ch) < MOVE_SIZES or t[dets.frame[ch[-1]]] - t[dets.frame[ch[0]]] < CONT_DUR:
            continue
        on = []
        for m in ch:
            tm = float(t[dets.frame[m]])
            if tm < r.t_track[0] - 0.1:
                continue  # Maske beginnt erst später (Hand noch nicht erkannt)
            j = int(np.argmin(np.abs(r.t_track - tm)))
            (x, y, w, h), (cx, cy) = dets.box[m], _center(r.boxes[j])
            on.append(abs(r.t_track[j] - tm) < 0.1 and x <= cx <= x + w and y <= cy <= y + h)  # (Maske verloren: nein)
        if on:
            shares.append(float(np.mean(on)))
    return bool(shares) and max(shares) < CONT_ON_OBJECT


def object_continuations(dets, prev: "Carry", a: int, b: int, hs: float, size_hs: float | None,
                         hand: int = 0) -> list[Candidate]:  # fmt: skip
    """Markierungen für die Fortsetzung einer am Schnitt offenen Tragephase über das Objekt selbst: Erkennungen der
    ersten CONT_SEARCH s der neuen Einstellung mit derselben Begriffsgruppe wie das getragene Objekt (falls bekannt) und
    plausibler Größe, über die Zeit zu Spuren verkettet (Box überlappt die letzte der Spur). Spuren, die sich bewegen,
    zuerst (das getragene Objekt wird noch abgesenkt), dann nach Score; markiert wird die früheste Erkennung der Spur
    (später ruht es oft schon – TT15). Nach einem Schnitt hält die Hand das Objekt oft vom Bildrand her (nur Finger
    sichtbar – TT6, TT14, TT15); MediaPipe erkennt sie nicht, die Objekterkennung das Objekt schon. Ob es wirklich
    getragen wird, entscheidet die Verfolgung (bewegt und kommt zur Ruhe)."""
    chains = _cut_chains(dets, prev, a, b, hs, size_hs)
    ranked = sorted(chains, key=lambda ch: (-(_chain_moved(dets, ch) >= MOVE_SIZES), -float(dets.score[ch].sum())))
    out: list[Candidate] = []
    for ch in ranked[:CONT_MAX]:
        m = ch[0]
        j = int(dets.frame[m])
        box = dets.box[m].astype(float)
        out.append(Candidate(j, j, box[:2] + box[2:] / 2, j, held=True, hand=hand, box=box.copy(), by_object=True))
    return out


REPEAT_MAX = 8.0  # Wiederholung ohne neues Greifen: Ruhe vor dem Schnitt höchstens so lange zurück [s] (= replay.REPLAY_MAX)


def repeated_at_cut(carries: list["Carry"], assign: list[int], ranges: list[tuple[int, int]], t: np.ndarray) -> set[int]:
    """Option zustandswechsel: Tragephasen, die eine Einstellung mit dem Objekt in der Hand beginnen, obwohl am Schnitt
    nichts offen war (find_carries: „genau am Schnitt gegriffen“), während dasselbe Objekt (gemeinsame Zuordnung) in der
    Einstellung davor kurz vor dem Schnitt abgelegt wurde. In einer durchgehenden Szene ist das unmöglich – das Objekt
    müsste im Schnitt selbst wieder gegriffen worden sein; die neue Einstellung wiederholt das Ablegen aus einer anderen
    Sicht (zeitverzögerter Schnitt: TT6 10,0 s, TT4 9,3 s). replay.detect_replays verlangt zusätzlich übereinstimmende
    Handbewegung und überspringt die Wiederholung im Retargeting; hier entfällt nur der doppelte Schritt.
    Gibt die Indizes der entfallenden Tragephasen zurück."""
    starts = [float(t[a]) for a, _ in ranges]
    out: set[int] = set()
    for j, cn in enumerate(carries):
        if cn.shot == 0 or cn.shot >= len(starts) or cn.t_grasp is None or abs(cn.t_grasp - starts[cn.shot]) > 1e-6:
            continue
        c = starts[cn.shot]
        for i, ck in enumerate(carries):
            if ck.shot != cn.shot - 1 or assign[i] != assign[j] or ck.t_release is None or ck.t_release >= c - 0.05:
                continue  # (am Schnitt abgelegt = offene Tragephase, kein doppeltes Ereignis)
            rest = ck.t_stop if ck.t_stop is not None else ck.t_release
            if c - rest <= REPEAT_MAX:
                out.add(j)
    return out


def _hands_away(views, k: int, a: int, b: int, dist, thr: float, dt: float, window: float = 0.5) -> bool:
    """Keine Hand an der Stelle: in Bild k und bis window s danach ist jede erkannte Hand weiter als thr entfernt
    (Abstand zur herankommenden Hand). Eine Hand, die in Bild k nicht erkannt ist, muss auch window s davor weg sein
    (eine Hand, die genau beim Greifen verloren geht, gilt nicht als weg – TT1, Taschenlampe); eine in Bild k erkannte
    Hand, die die Stelle schon verlassen hat, zählt nicht (Video_12: die andere Hand hatte das Auto eben abgestellt)."""
    w = max(1, int(round(window / dt)))
    for pp, hv in views:
        lo = k if hv[k] else max(a, k - w)
        for j in range(lo, min(b, k + w + 1)):
            if hv[j] and dist(pp[j]) <= thr:
                return False
    return any(hv[k] for _, hv in views) or not any(hv[max(a, k - w) : min(b, k + w + 1)].any() for _, hv in views)


def _free_view(views, a: int, i: int, L, hs: float, t) -> int:
    """Letztes Bild vor i (höchstens FREE_SEARCH s), in dem keine Hand an der Stelle L ist (mindestens eine Hand
    erkannt, damit "frei" belegt ist)."""
    lo = int(np.searchsorted(t, t[i] - FREE_SEARCH))
    lo = max(a, lo)
    dt = float(np.median(np.diff(t[a : i + 1]))) if i > a else 1 / 30
    for j in range(i, lo - 1, -1):
        ds = [_hull_dist(p[j], L) for p, hv in views if hv[j]]
        if not ds:
            continue
        if min(ds) > FREE_HANDS * hs and _hands_away(views, j, a, len(t), lambda q: _hull_dist(q, L), FREE_HANDS * hs, dt):
            return j
    return None  # kein freier Blick: Stelle war nie ohne Hand zu sehen (Schatten, Ärmel – kein liegendes Objekt)


def _hull_dist(pts: np.ndarray, L) -> float:
    """Abstand des Punkts L zur konvexen Hülle der Hand-Landmarks (0, wenn innen). Die Greifstelle (Mitte zwischen
    Daumen- und Zeigefingerspitze) liegt bei weit geöffneter Hand weit weg von jedem Landmark, aber in der Hand."""
    hull = cv2.convexHull(np.asarray(pts[:, :2], np.float32))
    d = cv2.pointPolygonTest(hull, (float(L[0]), float(L[1])), True)
    return max(0.0, -float(d))


def _slice(hand: HandTrack, a: int, b: int) -> HandTrack:
    from vidlearn.video.object_states import _slice_hand

    return _slice_hand(hand, a, b)


# ---------------------------------------------------------------------------------------------- Verfolgen + prüfen
PALM = [WRIST, 5, MIDDLE_MCP, 13, 17]
SAME_MASK = 0.7  # zwei Masken mit so ähnlicher Box sind dieselbe (Candidate.rejected)
ONSET_NEAR_START = 0.15  # Bewegungsbeginn: zuletzt so nah am Ausgangsort [Objektgrößen] (robust gegen Maskenzittern)
MOVING_START = 1.0  # schon zu Beginn schneller als so viele Objektgrößen/s → mitten im Tragen erfasst
HAND_MASK_MAX = 0.5  # mehr als dieser Anteil der Hand-Landmarks in der Maske: die Maske ist die Hand
# Maske schrumpft während der Verfolgung und liegt dann (fast) ganz in der Handfläche (Hülle der Landmarks): auf die
# Hand gewandert (T20: lief nach dem Ablegen mit dem Finger weg) – die Landmark-Zählung oben merkt das nicht (ein Finger
# enthält nur 3–4 der 21 Punkte). Im Markierungsbild taugt der Test nicht: ein gehaltenes Objekt liegt in Nahaufnahmen
# ebenfalls fast ganz in der Handfläche und ist dort oft klein (Video_9: Controller 96 %, 0,26 Handgrößen).
MASK_IN_HAND_DRIFT = 0.9
HAND_HULL_GROW = 0.1  # Hülle der Hand um so viele Handgrößen erweitert
ARM_MAX = 0.4  # mehr als dieser Anteil der Maske im Unterarm-Streifen (vom Handgelenk weg): Ärmel/Arm (Video_1_Figure)
SHRINK_MIN = 0.15  # Maske kleiner als dieser Anteil der Ausgangsfläche: verdeckt, keine Position (Reste beim Nesteln)
LEAVE_REST = 0.4  # losgelassen: Objekt ruht so lange, während sich die Hand um … [s]
LEAVE_HANDS = 0.5  # … mindestens so viele Handgrößen von ihm wegbewegt (Stapeln: Hand bleibt in der Nähe)
LONG_REST = 2.0  # oder das Objekt ruht so lange (egal, wo die Hand ist) [s]
PUT_WINDOW = 0.5  # beim Zur-Ruhe-Kommen (±) ist eine Hand am Objekt [s]
STILL_NET = 0.3  # "ruht": Maske verschiebt sich im Zeitfenster netto weniger als so viele Objektgrößen
STILL_NET_LEAVE = 0.2  # … bei Regel (b) strenger (kurzes Fenster)
# Objekt schon in der Hand (Einstellungsbeginn): Es bewegt sich mit dem Handteller – der Versatz Maske–Handteller ändert
# sich bis zum Abstellen höchstens um HELD_DRIFT Handgrößen (echte: ≤ 1,6; ein Hintergrundobjekt, das der Arm freigibt,
# T21/TT11: 3–7; der Schatten der Hand, T21: 2,4–2,9), und die Maske wandert nicht ohne die Hand (höchstens
# HELD_LAG × Netto-Weg des Handtellers + HELD_SLACK Handgrößen; TT4: Maske 1,6, Hand 0,04)
HELD_DRIFT = 2.0
HELD_LAG, HELD_SLACK = 3.0, 0.5


def _arm_strip(image_lm: np.ndarray, width: int, height: int, length: float = 3.0) -> np.ndarray:
    """Streifen vom Handgelenk weg (Unterarm/Ärmel, `length` Handgrößen lang), ohne die Hand selbst – bool-Maske."""
    pts = image_lm[:, :2] * [width, height]
    hand = np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST]) + 1e-6
    d = (pts[WRIST] - pts[MIDDLE_MCP]) / hand
    perp = np.array([-d[1], d[0]])
    w = 0.75 * hand
    strip = np.array([pts[WRIST] + perp * w, pts[WRIST] - perp * w, pts[WRIST] - perp * w + d * length * hand,
                      pts[WRIST] + perp * w + d * length * hand])  # fmt: skip
    arm = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(arm, strip.astype(np.int32), 255)
    hull = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts.astype(np.int32)), 255)
    return (arm > 0) & (hull == 0)


def _move_min(cand: Candidate) -> float:
    """Verschiebung, ab der die Maske als bewegt gilt [Objektgrößen]. Bei einem nach dem Schnitt bewegten Objekt
    (Relocation.held) hat schon die Objekterkennung MOVE_SIZES gemessen – die Maske muss nur bestätigen, dass es nicht
    ruht (TT3: 0,62 gegen 0,47 Objektgrößen)."""
    return STILL_NET if cand.rest_at and cand.held else MOVE_SIZES


def _order_proposals(options, dets, point, s, min_size: float = 0.0, rejected=None) -> list:
    """Maskenvorschläge (Maske, geschätzte Güte, Logit) in der Reihenfolge, in der sie geprüft werden; der erste
    plausible gilt. SAM selbst nimmt den mit der höchsten geschätzten Güte – bei gemusterten Objekten oft ein Teil
    (Farbfeld des Zauberwürfels, Etikett, Kappe). Liegt an der Greifstelle eine Box der Objekterkennung (dets =
    (Boxen, Scores); mindestens min_size groß – winzige Boxen sind Teile), legt die sicherste davon die Ausdehnung
    fest: zuerst die Vorschläge, die mit ihr übereinstimmen (IoU ≥ 0,5, beste zuerst), danach SAMs Wahl. Ohne eine
    solche Box nur SAMs Wahl – sonst bekämen auch Schatten- oder Tischvorschläge eine Chance (Video_18). Welches
    Objekt relevant ist, bestimmt weiterhin die Hand; die Erkennung entscheidet nur zwischen Teil, ganzem Objekt und
    Objektgruppe. rejected (step_carries): Boxen schon verworfener Masken – dann kommen alle übrigen Vorschläge an die Reihe."""
    from vidlearn.task.spec import _iou

    if not options:
        return []
    if rejected:
        def box_of(m):
            ys, xs = np.nonzero(m)
            return np.array([xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1]) / s

        rest = [r for r in options if r[0].any() and max(_iou(box_of(r[0]), q) for q in rejected) < SAME_MASK]
        return sorted(rest, key=lambda r: -r[1])
    best = max(options, key=lambda r: r[1])
    if dets is None or not len(dets[0]) or len(options) < 2:
        return [best]
    x, y = point
    inside = [(sc, b) for b, sc in zip(*dets) if b[0] <= x <= b[0] + b[2] and b[1] <= y <= b[1] + b[3]
              and np.sqrt(b[2] * b[3]) >= min_size]  # fmt: skip
    if not inside:
        return [best]
    db = max(inside, key=lambda r: r[0])[1]
    scored = []
    for r in options:
        ys, xs = np.nonzero(r[0])
        if not len(xs):
            continue
        mb = np.array([xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1]) / s
        scored.append((_iou(mb, db), r))
    match = [r for v, r in sorted(scored, key=lambda x: -x[0]) if v >= 0.5]
    return match + ([best] if not any(r is best for r in match) else [])


def _first_mask_problem(mask, logit, s, hs_obj, views, hands, j, held, ref_box=None, either=False) -> str | None:
    """Ist die Maske im Markierungsbild ein plausibles Objekt? Gibt den Grund zurück, wenn nicht. ref_box (Ortswechsel):
    Box der Objekterkennung als Größenmaßstab statt der Handgröße (angeschnittene Hände wirken zu klein – TT3);
    either: eines von beiden genügt."""
    from vidlearn.task.spec import _iou

    ys, xs = np.nonzero(mask)
    o = np.sqrt(len(xs) / (s * s))
    size_ok = OBJ_HANDS[0] * hs_obj <= o <= OBJ_HANDS[1] * hs_obj
    if ref_box is not None and len(xs) and not (either and size_ok):
        mb = np.array([xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1]) / s
        size_ok = _iou(mb, ref_box) >= 0.5
    if not size_ok or len(xs) > MAX_AREA * mask.size or logit <= 0:
        return f"Maske unplausibel (Größe {o / hs_obj:.2f} Handgrößen, Logit {logit:+.1f})"
    if max((_hand_in_mask(mask, p[j], s) for p, hv in views if hv[j]), default=0.0) > HAND_MASK_MAX:
        return "Maske ist die Hand"
    if not held:
        Hm, Wm = mask.shape
        arm = max((float((mask & _arm_strip(h_.image_lm[j], Wm, Hm)).sum()) / max(len(xs), 1)
                   for h_ in hands if h_.valid[j]), default=0.0)  # fmt: skip
        if arm > ARM_MAX:
            return f"Maske ist Arm/Ärmel ({100 * arm:.0f} % im Unterarm-Streifen)"
    return None


def _mask_in_hand(mask: np.ndarray, pts: np.ndarray, s: float, grow: float) -> float:
    """Anteil der Maskenpixel innerhalb der (um `grow` px erweiterten) konvexen Hülle der Hand-Landmarks (Pixel,
    Vollbild; Maske in Arbeitsauflösung, Faktor s)."""
    n = int(mask.sum())
    if n == 0:
        return 0.0
    hull = cv2.convexHull(np.round(pts[:, :2] * s).astype(np.int32))
    region = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(region, hull, 1)
    if grow >= 1:
        k = int(round(grow))
        region = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    return float((mask & region.astype(bool)).sum()) / n


def _hand_in_mask(mask: np.ndarray, pts: np.ndarray, s: float) -> float:
    """Anteil der Hand-Landmarks (Pixel, Vollbild) innerhalb der Maske (Arbeitsauflösung, Faktor s)."""
    H, W = mask.shape
    q = np.round(pts[:, :2] * s).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
    if not ok.any():
        return 0.0
    return float(np.mean(mask[q[ok, 1], q[ok, 0]]))


def follow_candidate(video, hands: list[HandTrack], views, seg, cand: Candidate, a: int, b: int, hs: float,
                     shot: int, stride: int = STRIDE, hs_obj: float | None = None, dets=None,
                     opening: bool = True) -> Carry | None:  # fmt: skip
    """Objekt an der Kandidatenstelle segmentieren, verfolgen und prüfen, ob es mit einer Hand getragen wird.
    hands/views: alle Hände der Handspur (HandTrack, (Landmarks px, vorhanden)); cand.hand = die verweilende.
    dets: Erkennungen (object_states.FrameDetections) – nur zur Wahl der Maskengröße (_pick_proposal).
    opening: Loslassen auch am Öffnen der Hand erkennen (interaction.hand_opening_time)."""
    from vidlearn.video.segment import resize_frames

    hand = hands[cand.hand]
    pts, have = views[cand.hand]
    t = hand.t
    hs_obj = hs_obj or hs  # Bezug für plausible Objektgrößen (größte Hand – eine halb verdeckte wirkt kleiner)
    span_end = None if cand.span is None else float(t[b - 1]) if cand.span[1] is None else float(cand.span[1])
    i_end_max = min(b, int(np.searchsorted(t, max(t[cand.i_prompt] + MAX_FOLLOW, -np.inf if span_end is None else span_end + LONG_REST + 0.5))))
    idx = list(range(cand.i_prompt, i_end_max, stride))
    if len(idx) < 4:
        cand.why = "zu kurz"
        return None
    W, H = hand.width, hand.height
    frames_iter = _read_frames(video, [int(hand.frame_idx[j]) for j in idx])
    first = next(frames_iter, None)
    if first is None:
        return None
    small, s = resize_frames([first])
    P = pts[cand.i_prompt]
    j0 = idx[0]
    # Masken-Zwischenspeicher (segment.CachedSegmenter): Bildnummern der Folge + Arbeitsmaßstab
    fkey = (int(hand.frame_idx[idx[0]]), int(hand.frame_idx[idx[-1]]), int(stride), round(float(s), 5))
    kw_one = {"key": ("bild",) + fkey[:1] + fkey[3:]} if getattr(seg, "caches", False) else {}
    kw_seq = {"key": ("folge",) + fkey} if getattr(seg, "caches", False) else {}
    box_prompt = None
    either = cand.span is not None and cand.by_object  # Handgröße *oder* Erkennungsbox belegt die Größe
    size_box = cand.box if cand.rest_at or either else None
    if cand.box is not None:  # Ortsbox aus der Objekterkennung
        x, y, w, h = cand.box
        box_prompt = (x * s, y * s, (x + w) * s, (y + h) * s)

    def prompt_for(q):
        neg_q = []
        if cand.by_object:  # über die Erkennungsbox markiert: die Hand ist hier nicht (sicher) erkannt
            pass
        elif cand.held:  # Objekt in der Hand: Handteller gehört nicht dazu
            neg_q = [tuple(P[k] * s) for k in (WRIST, 5, MIDDLE_MCP, 17)]
        elif cand.box is None:  # Hand-Landmarks in der Nähe (nicht an der Stelle) als Gegenbeispiele
            for k in (WRIST, 5, MIDDLE_MCP, 17, THUMB_TIP, INDEX_TIP):
                d = np.linalg.norm(P[k] - q)
                if have[cand.i_prompt] and 0.3 * hs < d < 3.0 * hs:
                    neg_q.append(tuple(P[k] * s))
        return [tuple(np.asarray(q) * s)], neg_q

    # erste Maske prüfen; ist sie unplausibel (Tisch, Hand, Arm), Ersatzpunkte versuchen (je ein Bild). Mit
    # Maskenvorschlägen (SAM-Bildmodell: Teil / Fläche / ganzes Objekt) wird unter den plausiblen gewählt
    # (_order_proposals) – gegriffen wird das ganze Objekt, nicht ein Farbfeld des Zauberwürfels (Video_17). Nicht
    # bei einem Objekt, das schon in der Hand ist: Dessen Erkennungsbox schließt die Finger ein, gewählt würde
    # Objekt + Finger, und die Maske liefe nach dem Ablegen mit der Hand weg (T20); dort bleibt es bei SAMs eigener
    # Maske zu Punkt + Gegenpunkten auf dem Handteller
    use_prop = hasattr(seg, "proposals") and not cand.held
    near_boxes = None
    if dets is not None and len(dets.box) and not cand.held:
        sel = np.abs(dets.frame - j0) <= 1
        near_boxes = (dets.box[sel], dets.score[sel])
    pos = neg = init_mask = None
    tries = [cand.point] + ([] if cand.box is not None or cand.held else list(cand.alts or []))
    for q in tries:
        pq, nq = prompt_for(q)
        lab = [1] * len(pq) + [0] * len(nq)
        if use_prop:
            options = _order_proposals(seg.proposals(small[0], pq + nq, lab, box_prompt, **kw_one), near_boxes,
                                       np.asarray(q, float), s, OBJ_HANDS[0] * hs_obj, cand.rejected)  # fmt: skip
        else:
            m_, lg_ = next(iter(seg.stream([small[0]], pq + nq, lab, box_prompt, **kw_one)))
            options = [(m_, 1.0, lg_)]
        why = "keine Maske"
        for m0, _, lg0 in options:
            why = _first_mask_problem(m0, lg0, s, hs_obj, views, hands, j0, cand.held, size_box, either)
            if why is None and q is not tries[0]:
                ys0, xs0 = np.nonzero(m0)
                b0 = np.array([xs0.min(), ys0.min(), xs0.max() - xs0.min() + 1, ys0.max() - ys0.min() + 1]) / s
                if _box_dist(np.asarray(cand.point, float)[None], b0) > 0.3 * hs:
                    why = "Ersatzpunkt traf ein anderes Objekt (nicht an der Greifstelle)"
            if why is None:
                break
        if why is None:
            pos, neg = pq, nq
            init_mask = m0 if use_prop else None
            cand.point = np.asarray(q, float)
            break
        cand.why = why
    if pos is None:
        return None
    cand.why = ""
    init_kw = {"mask": init_mask} if init_mask is not None else {}

    def frames():
        yield small[0]
        for rgb in frames_iter:
            yield resize_frames([rgb], int(round(W * s)))[0][0] if s < 1 else rgb

    ts, boxes, near, seen, near_hand, palms = [], [], [], [], [], []
    crop_before = None
    c0 = A0 = o = None
    moved = False
    last_mask = last_box = None
    t_first_move = None
    for k, (mask, logit) in enumerate(seg.stream(frames(), pos + neg, [1] * len(pos) + [0] * len(neg), box_prompt,
                                                 **init_kw, **kw_seq)):  # fmt: skip
        j = idx[k]
        ys, xs = np.nonzero(mask)
        area = len(xs) / (s * s)
        on_hand = max((_hand_in_mask(mask, p[j], s) for p, hv in views if hv[j]), default=0.0)
        if k == 0:
            o = np.sqrt(area)
            why = _first_mask_problem(mask, logit, s, hs_obj, views, hands, j, cand.held, size_box, either)
            if why is not None:
                cand.why = why
                return None
            A0 = area
            box = np.array([xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1]) / s
            c0 = box[:2] + box[2:] / 2
            if not cand.held:
                crop_before = masked_crop(small[0], mask)
        # Bild zählt nur mit Objekt (Logit), ohne Überlaufen auf Hand/Arm
        valid = len(xs) > 0 and logit > 0 and SHRINK_MIN * A0 <= area <= GROW_MAX * A0 and on_hand <= HAND_MASK_MAX
        if valid and area < 0.6 * A0:  # geschrumpft: auf die Hand gewandert? (T20: Maske lief mit dem Finger weg)
            in_hand = max((_mask_in_hand(mask, p[j], s, HAND_HULL_GROW * hs_obj * s) for p, hv in views if hv[j]),
                          default=0.0)  # fmt: skip
            valid = in_hand <= MASK_IN_HAND_DRIFT
        box = np.array([xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1]) / s if valid else np.full(4, np.nan)
        ts.append(t[j])
        boxes.append(box)
        seen.append(any(hv[j] for _, hv in views))
        ref_box = box if valid else last_box  # verdeckt (Maske ungültig): Nähe an der letzten gültigen Box messen
        dists = [(_box_dist(p[j], ref_box) if hv[j] and ref_box is not None else np.inf) for p, hv in views]
        near.append(bool(min(dists) <= HAND_AT_HANDS * hs))
        near_hand.append(int(np.argmin(dists)) if near[-1] else -1)
        palms.append([p[j][PALM].mean(0) if hv[j] else np.full(2, np.nan) for p, hv in views])
        if valid:
            last_mask = mask
            last_box = box
        # --- Abbruchregeln (online): nichts bewegt → aufhören; abgelegt und Ablage gesehen → aufhören
        if valid and np.linalg.norm(box[:2] + box[2:] / 2 - c0) > _move_min(cand) * o:
            moved = True
            t_first_move = t_first_move if t_first_move is not None else t[j]
        t_ref = t[cand.i_end] if not cand.held else t[cand.i_prompt]
        if span_end is not None:  # (Zeiten bekannt: bis zur freien Ansicht nach dem Ablegen)
            if t[j] > span_end + 0.5 and not (moved or cand.still_ok):
                cand.why = "nichts bewegt"
                return None
            if t[j] >= span_end + AFTER_VIEW and (not near[-1] or t[j] >= span_end + LONG_REST):
                break
            continue
        if not moved and t[j] > t_ref + NO_MOVE_STOP:
            cand.why = "nichts bewegt"
            return None
        if moved and k % 4 == 0 and len(ts) > 8:
            rel = _find_release(np.array(ts), np.array(boxes), np.array(near), np.array(seen), np.array(near_hand),
                                np.array(palms), o, hs, int(np.searchsorted(ts, t_first_move)), (W, H),
                                cand.rest_at)  # fmt: skip
            if rel is not None and ts[-1] - ts[rel] >= AFTER_VIEW + LEAVE_REST:
                break
    if o is None or not (moved or cand.still_ok):
        cand.why = cand.why or "nichts bewegt (Ende)"
        return None
    if cand.span is not None:
        from vidlearn.video.step_carries import carry_in_span

        return carry_in_span(video, hands, views, cand, shot, a, b, hs, o, np.array(ts), np.array(boxes), np.array(near),
                             np.array(near_hand), np.array(palms), crop_before, last_mask, idx,
                             getattr(dets, "cam", None))  # fmt: skip
    return _analyse(video, hands, cand, shot, a, b, hs, o, np.array(ts), np.array(boxes), np.array(near),
                    np.array(seen), np.array(near_hand), np.array(palms), crop_before, last_mask, idx, s,
                    opening)  # fmt: skip


def _inside(boxes: np.ndarray, ref, grow: float = 0.15) -> np.ndarray:
    """Anteil jeder Box, der in der (um `grow` vergrößerten) Referenzbox liegt; NaN-Boxen → NaN. Verdeckt die Hand einen
    Teil des ruhenden Objekts, schrumpft die Maske, bleibt aber in ihrer Box (Anteil ≈ 1) – erst Anheben/Verschieben
    führt hinaus."""
    x, y, w, h = ref
    x0, y0, x1, y1 = x - grow * w, y - grow * h, x + (1 + grow) * w, y + (1 + grow) * h
    bx, by, bw, bh = (boxes[:, j] for j in range(4))
    iw = np.clip(np.minimum(bx + bw, x1) - np.maximum(bx, x0), 0, None)
    ih = np.clip(np.minimum(by + bh, y1) - np.maximum(by, y0), 0, None)
    return iw * ih / np.maximum(bw * bh, 1e-9)


def _centers(ts, boxes):
    valid = np.isfinite(boxes).all(1)
    c = boxes[:, :2] + boxes[:, 2:] / 2
    ci = c.copy()
    if valid.any():
        for j in range(2):
            ci[:, j] = np.interp(ts, ts[valid], c[valid, j])
    return ci, valid


def _find_release(ts, boxes, near, seen, near_hand, palms, o, hs, k_from: int, size=None, rest_at=None) -> int | None:
    """Erstes Bild ab k_from, ab dem das Objekt abgelegt ist. Abgelegt wird nur, wo eine Hand das Objekt sichtbar zur
    Ruhe bringt (Hand am Objekt, wenn es zur Ruhe kommt – sonst hängt es nur still in einer unsichtbaren Hand: TT1,
    Tasse am oberen Bildrand, Taschenlampe hochgehalten), und nicht, wo die Maske einen Bildrand neu berührt (Objekt
    teils aus dem Bild). Dann ruht es und
    (a) keine Hand ist mindestens REST_FREE s daran, oder
    (b) die Hand, die zuletzt daran war, entfernt sich in LEAVE_REST s um LEAVE_HANDS Handgrößen vom ruhenden Objekt
        (Stapeln: die Hand bleibt in der Nähe, löst sich aber), oder
    (c) es ruht LONG_REST s lang.
    rest_at (Ortswechsel): an diesen Stellen (Boxen) sieht die Objekterkennung das Objekt danach ruhen – das belegt das
    Ablegen auch ohne erkannte Hand und am Bildrand; dort genügt REST_FREE s Ruhe."""
    ci, valid = _centers(ts, boxes)
    if valid.sum() < 3:
        return None
    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 1 / 15
    apart = ~near & (seen | (ts - ts[0] > 1.0))
    n_free, n_leave, n_long = (max(1, int(round(x / dt))) for x in (REST_FREE, LEAVE_REST, LONG_REST))
    start = ci[min(k_from, len(ci) - 1)]
    n_at = max(1, int(round(PUT_WINDOW / dt)))
    edge = np.zeros(len(ts), bool)
    if size is not None:
        W, H = size
        m = 3.0
        x, y, w, h = (np.nan_to_num(boxes[:, j], nan=-1e9) for j in range(4))
        touch = np.column_stack([x <= m, y <= m, x + w >= W - m, y + h >= H - m]) & valid[:, None]
        first = touch[int(np.argmax(valid))]
        edge = (touch & ~first).any(1)  # berührt einen Rand, den das ruhende Objekt anfangs nicht berührte

    def still(k, n, tol):  # ruht: Maske verschiebt sich über das ganze Fenster netto kaum (langsames Absenken in der
        # Hand ist keine Ruhe – Video_1)
        if k + n > len(ts):
            return False
        return float(np.max(np.linalg.norm(ci[k : k + n] - ci[k], axis=1))) < tol * o

    went_far = False  # schon einmal deutlich weggetragen – danach darf es überall abgelegt werden, auch nahe am
    # Ausgangsort (T17: große Verpackung, um ein Drittel ihrer Größe versetzt – das Ablegen wurde nie gefunden)
    for k in range(max(1, k_from), len(ts)):
        went_far |= bool(np.linalg.norm(ci[k] - ci[0]) >= FAR_SIZES * o)
        if not went_far and np.linalg.norm(ci[k] - ci[0]) < MOVE_SIZES * o and np.linalg.norm(ci[k] - start) < MOVE_SIZES * o:
            continue  # (noch) am Ausgangsort
        if rest_at and min(np.linalg.norm(ci[k] - _center(q)) for q in rest_at) <= RELOC_AT * o and still(k, n_free, STILL_NET):
            return k
        if edge[k] or not near[max(0, k - n_at) : k + n_at + 1].any():
            continue  # teils aus dem Bild bzw. keine Hand bringt es hier zur Ruhe
        if apart[k : k + n_free].all() and still(k, n_free, STILL_NET):
            return k
        if still(k, n_leave, STILL_NET_LEAVE) and k + n_leave <= len(ts):
            # (b) sichtbar lösen: die Hand am ruhenden Objekt ist am Ende des Fensters erkannt, nicht mehr daran und hat
            # sich um LEAVE_HANDS bewegt (Umgreifen in der Luft löst die Hand nicht – TT1, Tasse bei 9–10 s)
            h = near_hand[k]
            e = k + n_leave - 1
            if h >= 0 and not near[e] and np.isfinite(palms[e, h]).all() and np.isfinite(palms[k, h]).all() and                     np.linalg.norm((palms[e, h] - ci[e]) - (palms[k, h] - ci[k])) >= LEAVE_HANDS * hs:
                return k
        if still(k, n_long, STILL_NET):
            return k
    return None


def _held_problem(ci: np.ndarray, valid: np.ndarray, palm: np.ndarray, k_end: int, hs: float) -> str | None:
    """Bewegt sich ein (angeblich) schon gehaltenes Objekt mit der Hand? ci: Maskenmitte je Verfolgungsbild, palm:
    Handteller der greifenden Hand (NaN = nicht erkannt), bis k_end (Abstellen). Gibt den Grund zurück, wenn nicht."""
    k = np.flatnonzero(valid[:k_end] & np.isfinite(palm[:k_end]).all(1))
    if len(k) < 3:
        return None  # Hand kaum zu sehen – nicht prüfbar (über den Bildrand getragen)
    off = ci[k] - palm[k]
    drift = float(np.max(np.linalg.norm(off - off[0], axis=1))) / hs
    if drift > HELD_DRIFT:
        return f"nicht mit der Hand bewegt (Versatz zur Hand ändert sich um {drift:.1f} Handgrößen)"
    net = float(np.max(np.linalg.norm(palm[k] - palm[k[0]], axis=1))) / hs
    moved = float(np.max(np.linalg.norm(ci[k] - ci[k[0]], axis=1))) / hs
    if moved > HELD_LAG * net + HELD_SLACK:
        return f"bewegt sich ohne die Hand (Maske {moved:.1f}, Handteller {net:.1f} Handgrößen)"
    return None


def _analyse(video, hands, cand, shot, a, b, hs, o, ts, boxes, near, seen, near_hand, palms, crop_before, last_mask,
             idx, s, opening: bool = True) -> Carry | None:  # fmt: skip
    t = hands[0].t
    ci, valid = _centers(ts, boxes)
    if valid.sum() < 3:
        cand.why = "Maske verloren"
        return None
    speed = object_speed(ts, np.where(valid[:, None], boxes[:, :2] + boxes[:, 2:] / 2, 0), o, valid)
    d0 = np.linalg.norm(ci - ci[0], axis=1) / o
    box0 = boxes[int(np.argmax(valid))]
    ins = _inside(boxes, box0)
    for k in range(1, len(ins)):  # Lücken: letzter Wert
        if not np.isfinite(ins[k]):
            ins[k] = ins[k - 1]
    # bewegt = deutlich verschoben *und* aus der Ausgangsbox heraus (nicht nur teilweise verdeckt – Video_1_Figure,
    # Video_6_hard: die Hand nestelte am liegenden Objekt, der Maskenschwerpunkt wanderte)
    big = np.flatnonzero((d0 >= MOVE_SIZES) & (ins < 0.5)) if not cand.held else np.flatnonzero(d0 >= _move_min(cand))
    if not len(big):
        cand.why = "kein Bewegungsbeginn (nur verdeckt/angestupst)"
        return None
    if cand.held:
        k_on, onset = 0, float(ts[0])
    else:
        # Bewegungsbeginn: zuletzt nah am Ausgangsort, bevor die Verschiebung MOVE_SIZES erreicht (robust gegen
        # Maskenzittern beim Zugreifen und gegen kurze Ruhe direkt nach einem Schnitt)
        calm = np.flatnonzero((d0[: big[0]] <= ONSET_NEAR_START) | (ins[: big[0]] >= 0.95))
        k_on = int(calm[-1]) if len(calm) else 0
        onset = float(ts[k_on])
        calm_d = np.flatnonzero(d0[: big[0]] <= ONSET_NEAR_START)  # erstes Anheben (Schwerpunkt verlässt die Ruhelage)
        t_lift = float(ts[calm_d[-1]]) if len(calm_d) else onset
        n0 = max(1, int(round(REST_BEFORE / max(float(np.median(np.diff(ts))), 1e-3))))
        if k_on == 0 and float(np.median(speed[:n0 + 1])) > MOVING_START:
            cand.why = "schon in Bewegung (mitten im Tragen erfasst)"
            return None
    k_sep = _find_release(ts, boxes, near, seen, near_hand, palms, o, hs, k_on + 1, (hands[0].width, hands[0].height),
                          cand.rest_at)  # fmt: skip
    t_shot_end = float(t[b - 1])
    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 1 / 15
    if k_sep is None:
        # Ende der Einstellung: ruht die verschobene Maske dort schon eine Weile, wurde sie abgestellt (die Hand hält
        # sie nur noch) – sonst ist das Objekt am Schnitt noch in der Hand
        n_end = max(1, int(round(END_REST / dt)))
        at_end = ts[-1] >= t_shot_end - 2 * dt
        if at_end and len(ts) > n_end and (speed[-n_end:] < 2 * STILL_SPEED).all() and d0[-1] >= MOVE_SIZES:
            k_sep = len(ts) - 1
    k_end = k_sep if k_sep is not None else len(ts)
    seg_near, seg_seen = near[k_on:k_end], seen[k_on:k_end]
    if len(seg_near) == 0:
        cand.why = "keine Bewegungsbilder"
        return None
    co = float(np.mean(seg_near | ~seg_seen))
    # Evidenz: beim Bewegungsbeginn ist eine Hand an der Maske (danach darf sie verdeckt, aus dem Bild oder falsch
    # verfolgt sein – TT1: die greifende Hand verschwindet mit der Tasse oben aus dem Bild, sichtbar bleibt die ruhende)
    # Evidenz: Beim Anheben ist eine Hand an der Maske – mindestens ONSET_NEAR_FRAMES Bilder in ±LIFT_WINDOW s um das
    # erste Anheben. Danach darf sie verdeckt, aus dem Bild oder falsch verfolgt sein (TT1: die Hand verschwand beim
    # Anheben der Taschenlampe). Schatten und Ärmel scheiden schon vorher aus (freier Blick, Arm-Prüfung).
    t_lift = onset if cand.held else min(t_lift, onset)
    win = (ts >= t_lift - LIFT_WINDOW) & (ts <= t_lift + LIFT_WINDOW)
    n_at = int(near[win].sum())
    if n_at < ONSET_NEAR_FRAMES and not cand.by_object:
        # (Fortsetzung über das Objekt: dass es in der Hand ist, belegt die am Schnitt offene Tragephase – die Hand
        # selbst ist nach dem Schnitt oft nur angeschnitten zu sehen)
        cand.why = f"ohne Hand bewegt ({n_at} Bilder mit Hand am Anheben, insgesamt {100 * co:.0f} %)"
        return None
    win = win & valid
    disp = float(np.max(d0[k_on:k_end])) if k_end > k_on else 0.0
    if disp < _move_min(cand):
        cand.why = f"zu wenig verschoben ({disp:.2f} Objektgrößen)"
        return None
    # greifende Hand: die am Bewegungsbeginn an der Maske (bei Ort-Kandidaten nicht vorab bekannt)
    w_h = win & (near_hand >= 0)
    gh = int(np.bincount(near_hand[w_h]).argmax()) if w_h.any() else cand.hand
    hand = hands[gh]
    if cand.held and (w_h.any() or not cand.by_object):  # (prüfbar nur an einer Hand, die an der Maske ist)
        why = _held_problem(ci, valid, palms[:, gh], k_end, hs)
        if why is not None:
            cand.why = why
            return None
    # Zeitpunkte auf den Kontakt beziehen (wie annotiert)
    sub = _slice(hand, a, b)
    th = sub.t
    pv = palm_speed(sub, o)
    lo = float(t[cand.i_prompt])
    if cand.held:
        t_grasp = None
    else:
        # Bewegungsbeginn genauer: Geschwindigkeit rückwärts bis zur Ruhe (wie refine_events), nicht vor dem Ruhebild
        on2 = motion_onset(ts[k_on:], speed[k_on:])
        onset = max(onset, on2) if on2 is not None else onset
        t_grasp = contact_grasp_time(th, pv, onset, lo)
    t_stop = t_release = None
    box_after = crop_after = None
    if k_sep is not None:
        # zur Ruhe gekommen = Beginn des Ruhefensters (die Geschwindigkeitsschwelle rückwärts lag bei langsamem
        # Absenken zu früh – TT1, Tasse)
        t_stop = float(ts[k_sep])
        # Kontakt-Suche nur, solange noch eine Hand am abgestellten Objekt ist – sonst findet sie das Wegbewegen mit
        # dem nächsten Objekt (Video_18: Hand blieb neben dem Turm, griff dann den nächsten Würfel)
        away = (ts > t_stop) & ~near & seen  # sichtbar getrennt (ein Erkennungsaussetzer zählt nicht)
        away3 = away & np.r_[away[1:], False] & np.r_[away[2:], False, False]
        later = np.flatnonzero(away3)
        t_apart = float(ts[later[0]]) if len(later) else t_shot_end
        hi = min(t_shot_end, max(t_apart, t_stop) + 0.3)
        after = valid & (ts >= ts[k_sep])
        box_after = np.median(boxes[after], axis=0) if after.any() else boxes[valid][-1]
        # Loslassen = Hand bewegt sich weg ODER öffnet sich am Objekt (langsames Loslassen bewegt den Handteller kaum –
        # TT15, TT16, T21: Hand 1–1,6 s am ruhenden Objekt, Wegbewegen nicht erkennbar), das Frühere zählt
        found = [x for x in (contact_release_time(th, pv, t_stop, hi, fallback=None),
                             hand_opening_time(sub, t_stop, hi, box_after, o) if opening else None)
                 if x is not None]  # fmt: skip
        t_release = min(hi, min(found)) if found else t_stop
        if cand.rest_at and not near[(ts >= t_stop) & (ts <= t_release)].any():
            t_release = t_stop  # keine Hand am abgestellten Objekt zu sehen: das Zur-Ruhe-Kommen zählt, nicht die nächste
            # irgendwo auftauchende Hand (T15: erst 2 s später wieder erkannt, anderswo)
        if not cand.held and t_release - onset < MIN_CARRY:
            # Anheben, Versetzen und Loslassen dauert beim Menschen länger; so kurz "bewegt" sich eine Maske, die der
            # Arm nur verdeckt (T17: Tasche hinter der Tischkante, 0,27 s – echte Tragephasen ≥ 1,6 s)
            cand.why = f"zu kurz getragen ({t_release - onset:.2f} s)"
            return None
        if last_mask is not None:  # letzte Maske = freie Ansicht der Ablage (Bild dazu nachlesen)
            j_last = idx[len(ts) - 1]
            rgb = next(_read_frames(video, [int(hands[0].frame_idx[j_last])]), None)
            if rgb is not None:
                from vidlearn.video.segment import resize_frames

                crop_after = masked_crop(resize_frames([rgb])[0][0], last_mask)
    first_valid = int(np.argmax(valid))
    box_before = None if cand.held else boxes[first_valid]
    return Carry(shot, t_grasp, t_release, float(onset), t_stop, box_before, box_after, float(o), disp, co, ts, boxes,
                 crop_before, crop_after, (float(t[cand.i_prompt]), float(cand.point[0]), float(cand.point[1])), gh,
                 near_hand)  # fmt: skip


# ---------------------------------------------------------------------------------------------- alle Einstellungen
def _grasped_at_cut(r: Carry, t_cut: float) -> None:
    """In der Hand ohne offene Tragephase davor: Greifen am Schnittzeitpunkt, Ausgangsort = erste Maske."""
    r.t_grasp = t_cut
    ok = np.isfinite(r.boxes).all(1)
    r.box_before = r.boxes[int(np.argmax(ok))].copy() if ok.any() else None


def find_carries(video, hand: HandTrack, ranges: list[tuple[int, int]], seg=None, stride: int = STRIDE,
                 verbose: bool = True, dets=None, ignore=None, by_object: bool = False,
                 opening: bool = True) -> list[Carry]:  # fmt: skip
    """Alle Tragephasen des Clips (je Einstellung), zeitlich sortiert. seg = VideoSegmenter (sonst wird einer
    geladen und danach wieder freigegeben). ignore: Einstellungen, die nur Wiederholungen zeigen (replay.py) – dort
    keine Tragephasen; eine offene Tragephase davor wird in der Einstellung danach fortgesetzt.
    by_object (Option zustandswechsel): findet sich für eine am Schnitt offene Tragephase keine Fortsetzung an einer
    erkannten Hand, wird das Objekt in der neuen Einstellung über die Objekterkennung gesucht (object_continuations),
    statt es am Schnitt abzulegen – die Hand hält es dort oft vom Bildrand her und wird nicht erkannt. Die Fortsetzung
    zählt nur, wenn das Objekt in der neuen Einstellung abgestellt wird."""
    ignore = set(ignore or ())
    own = seg is None
    if own:
        from vidlearn.video.segment import VideoSegmenter

        seg = VideoSegmenter()
    try:
        hands = [hand] + ([hand.swapped(0, len(hand))] if hand.alt_valid is not None and hand.alt_valid.any() else [])
        views = [hand_points(h) for h in hands]
        out: list[Carry] = []
        open_carry = False
        for si, (a, b) in enumerate(ranges):
            if si in ignore or not any(h.valid[a:b].sum() >= 3 for h in hands):
                continue
            # Handgröße je Hand (eine halb verdeckte, ruhende Hand wirkt kleiner)
            hsz = [_shot_hand_scale(p[a:b], h.valid[a:b], h.world_lm[a:b]) if h.valid[a:b].sum() >= 3 else None
                   for h, (p, _) in zip(hands, views)]  # fmt: skip
            cands = []
            for k, (h, (p, hv)) in enumerate(zip(hands, views)):
                if hsz[k] is not None:
                    cands += grasp_candidates(h, p, hv, a, b, hsz[k], views, k)
            hs_max = max(x for x in hsz if x)
            size_hs = _shot_hand_extent(hands, views, a, b)
            cands += place_candidates(dets, views, a, b, hs_max, hand.t, size_hs=size_hs)
            cands.sort(key=lambda c: c.i_start)
            # nach einer übersprungenen Wiederholung ist der Beginn kein Kamerawechsel: Die Hand hält dort, was sie am
            # Schnitt hielt (Ende der Wiederholung = Zustand am Schnitt) – gehalten nur, wenn dort etwas offen war
            # (TT2: sonst kleine Fingermaske ohne Ablegen bis Videoende)
            after_replay = si - 1 in ignore
            if si > 0 and (open_carry or not after_replay):
                # Einstellung beginnt evtl. mit dem Objekt in der Hand (über den Schnitt getragen oder genau
                # am Schnitt gegriffen – Video_8/10): an den Händen nachsehen, ob sie etwas mitbewegen
                for k, (h, (p, _)) in enumerate(zip(hands, views)):
                    j = next((j for j in range(a, b) if h.valid[j]), None)
                    if j is not None and h.t[j] - h.t[a] < 2.0:
                        g = 0.5 * (p[j, THUMB_TIP] + p[j, INDEX_TIP])
                        cands.insert(0, Candidate(j, j, g, j, held=True, hand=k))
            found: list[Carry] = []
            for c in cands:
                tc = hand.t[c.i_start]
                if any(f.interval[0] - 0.3 <= tc <= f.interval[1] + 0.3 for f in found):
                    continue  # eine Hand hält gerade ein gefundenes Objekt (bzw. hat es eben abgestellt)
                r = follow_candidate(video, hands, views, seg, c, a, b, hsz[c.hand] or hs_max, si, stride, hs_max, dets,
                                     opening)  # fmt: skip
                if (r is not None and r.t_grasp is None and by_object and open_carry and out
                        and _off_object(dets, out[-1], r, a, b, hs_max, size_hs)):  # fmt: skip
                    r, c.why = None, "nicht das getragene Objekt (Erkennung bewegt sich anderswo)"
                if verbose == 2:
                    src = "Ort" if c.box is not None else f"Hand {c.hand}"
                    print(f"    Kandidat {src} {hand.t[c.i_start]:.2f}-{hand.t[c.i_end - 1]:.2f} s bei "
                          f"{c.point.round().tolist()}, frei {hand.t[c.i_prompt]:.2f} s: {c.why or 'Tragephase'}")
                if r is not None:
                    found.append(r)
                    if verbose:
                        tg = "Schnitt" if r.t_grasp is None else f"{r.t_grasp:5.2f}"
                        tr = "Schnitt" if r.t_release is None else f"{r.t_release:5.2f}"
                        print(f"  Tragephase: Einstellung {si + 1}, greifen {tg} s, ablegen {tr} s "
                              f"(Verschiebung {r.displacement:.1f} Objektgrößen, Hand dran {100 * r.evidence:.0f} %)")  # fmt: skip
            if by_object and open_carry and out and not any(r.t_grasp is None for r in found):
                # keine Fortsetzung an einer erkannten Hand: das getragene Objekt selbst in der neuen Einstellung suchen
                for c in object_continuations(dets, out[-1], a, b, hs_max, size_hs, hand=out[-1].hand):
                    r = follow_candidate(video, hands, views, seg, c, a, b, hs_max, si, stride, hs_max, dets, opening)
                    if r is not None and r.t_release is None:
                        # ohne Ablegen in dieser Einstellung belegt die Fortsetzung nichts – dann bleibt es beim Ablegen
                        # am Schnitt (Video_14: Maske der schon ruhenden Verpackung, offen bis Videoende)
                        r, c.why = None, "ohne Ablegen"
                    if verbose == 2:
                        print(f"    Kandidat Objekt {hand.t[c.i_start]:.2f} s bei {c.point.round().tolist()}: "
                              f"{c.why or 'Fortsetzung'}")  # fmt: skip
                    if r is not None:
                        found.append(r)
                        if verbose:
                            tr = "Schnitt" if r.t_release is None else f"{r.t_release:5.2f}"
                            print(f"  Fortsetzung über das Objekt: Einstellung {si + 1}, ablegen {tr} s "
                                  f"(Verschiebung {r.displacement:.1f} Objektgrößen)")  # fmt: skip
                        break
            found = dedupe(found)
            for r in found:
                if r.t_grasp is None and not open_carry:
                    # in der Hand, ohne offene Tragephase davor: genau am Schnitt gegriffen (Video_8: Greifen 3,68 s,
                    # Schnitt 3,7 s) – Greifen am Schnittzeitpunkt, Ausgangsort = erste Maske
                    _grasped_at_cut(r, float(hand.t[a]))
            if open_carry and not any(r.t_grasp is None for r in found) and out:
                # offene Tragephase ohne Fortsetzung in der Hand: am Schnitt abgelegt (Video_8: Schnitt 8,7 s, Ablegen
                # 8,80 s) – Ablage = letzte Maske vor dem Schnitt (Ort nur in derselben Kamera gültig)
                prev = out[-1]
                prev.t_release = float(hand.t[a])
                ok = np.isfinite(prev.boxes).all(1)
                prev.box_after = prev.boxes[np.flatnonzero(ok)[-1]].copy() if ok.any() else prev.box_before
            open_carry = bool(found) and found[-1].t_release is None
            out += found
        return sorted(out, key=lambda c: c.interval[0])
    finally:
        if own:
            seg.close()


RELOC_VERSION = 5  # Cache-Schlüssel der ergänzten Tragephasen (relocated_carries)
RELOC_SCORE = 0.3  # Ortswechsel: nur so sichere Erkennungen (ab ≈ 0,2 kommen falsche Ortswechsel vor, ab 0,3 keine)
RELOC_REST = 0.4  # … das Objekt ist an beiden Stellen mindestens so lange zu sehen [s]
RELOC_MOVE = 0.75  # … die mindestens so weit auseinanderliegen [Objektgrößen]
RELOC_GAP = 6.0  # … und dazwischen höchstens so lange nicht an einer Ruhestelle war [s]
RELOC_COVER = 0.5  # eine Tragephase deckt den Ortswechsel, wenn sie ihn überlappt oder höchstens so weit entfernt liegt [s]
RELOC_STILL_IOU = 0.85  # in Ruhe: Erkennungsbox deckt sich so gut mit der (mittleren) Ruhebox
RELOC_AT = 0.5  # verfolgte Maske endet höchstens so weit von der neuen Stelle [Objektgrößen]


@dataclass
class Relocation:
    """Ortswechsel laut Objekterkennung: ein Objekt ruht bei box_a (zuletzt i_leave), danach an anderen Stellen boxes_b
    (frühestens ab i_arrive; mehrere, weil ein langsam getragenes Objekt auch unterwegs kurz zu ruhen scheint)."""

    shot: int
    i_leave: int
    i_arrive: int
    box_a: np.ndarray
    boxes_b: list
    size: float
    held: bool = False  # nach einem Schnitt schon in Bewegung (box_a = erste Erkennung), vorher nichts in der Hand erkannt
    frames_a: np.ndarray = field(repr=False, default=None)  # Bilder, in denen es dort unverdeckt und unbewegt liegt


def relocations(dets, carries: list["Carry"], ranges: list[tuple[int, int]], ignore=None) -> list[Relocation]:
    """Bleibende Ortswechsel ohne Tragephase (zeitlich sortiert). Gegenstände bewegen sich nicht von selbst: Sieht die
    Objekterkennung ein Objekt derselben Begriffsgruppe erst sicher an der einen, dann nur noch an einer anderen Stelle,
    wurde es getragen – auch wenn die Hand dabei nicht erkannt wurde (T15: nur Arm und Finger am Bildrand). Nur innerhalb
    einer Einstellung (danach ist die Kamera eine andere). Ebenso, wenn es gleich nach einem Schnitt schon in Bewegung ist
    und danach ruht, obwohl am Schnitt nichts in der Hand erkannt war (TT3: Flasche am Bildrand kurz vor dem Schnitt
    gegriffen, danach 1,5 s keine Hand erkannt)."""
    from vidlearn.video.object_states import FrameDetections, _iou_boxes, build_places

    if dets is None or len(dets.box) == 0:
        return []
    t = dets.t
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30
    groups, owner, prompts = _label_groups(dets)
    out: list[Relocation] = []
    for si, (a, b) in enumerate(ranges):
        if si in set(ignore or ()):
            continue
        inside = (dets.frame >= a) & (dets.frame < b) & (dets.score >= RELOC_SCORE)
        # am Schnitt offen (wird fortgesetzt bzw. dort abgelegt) oder Teilung hinter einer übersprungenen Wiederholung:
        # dann ist "schon in Bewegung" kein Hinweis auf ein fehlendes Greifen
        prev = [c for c in carries if c.shot < si]
        fresh = si > 0 and si - 1 not in set(ignore or ()) and not (
            prev and (prev[-1].t_release is None or abs(prev[-1].t_release - t[a]) <= 2 * dt))  # fmt: skip

        def covered(t0, t1):
            return any(c.shot == si and min(c.interval[1], t1) - max(c.interval[0], t0) > -RELOC_COVER for c in carries)

        for g in range(len(groups)):
            terms = [i for i, p in enumerate(prompts) if g in owner[p]]
            k = np.flatnonzero(inside & np.isin(dets.label, terms))
            if not len(k):
                continue
            sub = FrameDetections(t[a:b], dets.frame[k] - a, dets.box[k], dets.center[k], dets.score[k], dets.label[k],
                                  dets.hist[k], dets.meta)  # fmt: skip
            rest = [p for p in build_places(sub, b - a) if p.frames.sum() * dt >= RELOC_REST]
            for pa in rest:
                i_leave = a + int(np.flatnonzero(pa.frames)[-1])
                later = []
                for pb in rest:
                    i_arrive = a + int(np.flatnonzero(pb.frames)[0])
                    if i_arrive <= i_leave or t[i_arrive] - t[i_leave] > RELOC_GAP:
                        continue
                    if np.linalg.norm(pa.center - pb.center) < RELOC_MOVE * pa.size:
                        continue
                    if covered(t[i_leave], t[i_arrive]):
                        continue
                    later.append((i_arrive, pb.box.copy()))
                if later:
                    # als Markierung taugen nur Bilder, in denen die Erkennung genau auf der Ruhebox liegt (nicht halb
                    # verdeckt, nicht schon angehoben)
                    still = [int(f) for q, f in zip(sub.box[pa.members], sub.frame[pa.members])
                             if _iou_boxes(q, pa.box) >= RELOC_STILL_IOU]  # fmt: skip
                    out.append(Relocation(si, i_leave, min(i for i, _ in later), pa.box.copy(), [q for _, q in later],
                                          pa.size, frames_a=a + np.unique(still).astype(int)))  # fmt: skip
            if not fresh:
                continue
            for ch in _chains(dets, k[t[dets.frame[k]] <= t[a] + CONT_SEARCH]):
                f0, f1 = int(dets.frame[ch[0]]), int(dets.frame[ch[-1]])
                size = float(np.median(dets.size[ch]))
                way = float(np.max(np.linalg.norm(dets.center[ch] - dets.center[ch[0]], axis=1))) / max(size, 1.0)
                ends = [q.box.copy() for q in rest if a + int(np.flatnonzero(q.frames)[0]) > f0]
                if t[f1] - t[f0] >= RELOC_REST and way >= MOVE_SIZES and ends and not covered(t[f0], t[f1]):
                    out.append(Relocation(si, f0, f1, dets.box[ch[0]].astype(float), ends, size, held=True))
    return sorted(out, key=lambda r: (r.i_leave, r.i_arrive))


def relocated_carries(video, dets, hand: HandTrack, ranges: list[tuple[int, int]], carries: list["Carry"],
                      moves: list[Relocation], seg=None, stride: int = STRIDE, verbose: bool = True,
                      opening: bool = True) -> list["Carry"]:  # fmt: skip
    """Tragephasen zu Ortswechseln ohne Tragephase (relocations): das Objekt wird vom letzten freien Blick an der alten
    Stelle aus verfolgt wie jeder Kandidat, nur ohne Handbeleg am Anheben – den ersetzt die Objekterkennung. Es zählt nur,
    wenn die Maske auch an der neuen Stelle zur Ruhe kommt."""
    own = seg is None
    if own:
        from vidlearn.video.segment import VideoSegmenter

        seg = VideoSegmenter()
    try:
        hands = [hand] + ([hand.swapped(0, len(hand))] if hand.alt_valid is not None and hand.alt_valid.any() else [])
        views = [hand_points(h) for h in hands]
        t = hand.t
        dt = float(np.median(np.diff(t)))
        new: list[Carry] = []
        for m in moves:
            a, b = ranges[m.shot]
            if any(c.shot == m.shot and min(c.interval[1], t[m.i_arrive]) - max(c.interval[0], t[m.i_leave]) > -RELOC_COVER
                   for c in new):  # fmt: skip
                continue
            hsz = [_shot_hand_scale(p[a:b], h.valid[a:b], h.world_lm[a:b]) for h, (p, _) in zip(hands, views)
                   if h.valid[a:b].sum() >= 3]  # fmt: skip
            if not hsz:
                continue
            hs = max(hsz)
            free = [] if m.held else [k for k in m.frames_a[::-1] if t[k] >= t[m.i_leave] - FREE_SEARCH
                    and _hands_away(views, int(k), a, b, lambda q: _box_dist(q, m.box_a), FREE_HANDS * hs, dt)]  # fmt: skip
            if m.held:
                k0 = m.i_leave
            elif free:
                k0 = int(free[0])
            else:  # Hand nicht erkannt: zuletzt sicher in Ruhe, etwas vor dem Verschwinden
                early = m.frames_a[t[m.frames_a] <= t[m.i_leave] - REST_BEFORE]
                k0 = int(early[-1]) if len(early) else int(m.frames_a[0]) if len(m.frames_a) else m.i_leave
            cand = Candidate(m.i_leave, k0 if m.held else m.i_arrive, m.box_a[:2] + m.box_a[2:] / 2, k0, held=m.held,
                             box=m.box_a.copy(), by_object=True, rest_at=m.boxes_b)  # fmt: skip
            r = follow_candidate(video, hands, views, seg, cand, a, b, hs, m.shot, stride, hs, dets, opening)
            if r is not None:
                end = r.box_after if r.t_release is not None else None
                off = [np.linalg.norm(_center(end) - _center(q)) / m.size for q in m.boxes_b] if end is not None else []
                if min(off, default=np.inf) > RELOC_AT:
                    r, cand.why = None, "kommt nicht an einer neuen Stelle zur Ruhe"
                elif m.held:
                    _grasped_at_cut(r, float(t[a]))
            if verbose:
                what = (f"greifen {r.t_grasp:5.2f} s, ablegen {r.t_release:5.2f} s" if r is not None
                        else f"verworfen ({cand.why})")  # fmt: skip
                print(f"  Ortswechsel ohne Tragephase: Einstellung {m.shot + 1}, {t[m.i_leave]:.2f} bis "
                      f"{t[m.i_arrive]:.2f} s: {what}")
            if r is not None:
                new.append(r)
        return sorted(list(carries) + new, key=lambda c: c.interval[0])
    finally:
        if own:
            seg.close()


def steps_of(carries: list[Carry]) -> list[tuple[float | None, float | None, list[int]]]:
    """Tragephasen über Schnitte zu Schritten zusammenfassen: eine offene Tragephase und ihre Fortsetzung in der Hand
    in der nächsten Einstellung sind ein Schritt. (Greifen, Ablegen, Indizes der Tragephasen)."""
    out = []
    for i, c in enumerate(carries):
        if out and c.t_grasp is None and out[-1][1] is None:
            out[-1] = (out[-1][0], c.t_release, out[-1][2] + [i])
        else:
            out.append((c.t_grasp, c.t_release, [i]))
    return out


def dedupe(carries: list[Carry]) -> list[Carry]:
    """Überlappende Tragephasen derselben Einstellung (mehrere Kandidaten, dasselbe Objekt): die besser belegte bleibt."""
    keep: list[Carry] = []
    for c in sorted(carries, key=lambda c: -(c.evidence * min(c.displacement, 5.0))):
        a0, a1 = c.interval
        clash = False
        for k in keep:
            b0, b1 = k.interval
            inter = min(a1, b1) - max(a0, b0)
            if inter > 0 and inter >= 0.5 * min(a1 - a0, b1 - b0):
                clash = True
                break
        if not clash:
            keep.append(c)
    return sorted(keep, key=lambda c: c.interval[0])


# ---------------------------------------------------------------------------------------------- Objekte zuordnen
LINK_NEW = 1.0  # Kosten "neues Objekt" (gegenüber einer Fortsetzung)
LINK_POS_MAX = 1.0  # gleiche Kamera: Greifort höchstens so weit vom letzten Ablageort [Objektgrößen], sonst anderes Objekt
LINK_OTHER_CAM = 0.5  # andere Kamera: Ort nicht vergleichbar (neutrale Kosten)
LINK_BLIND = 1.0  # Aufschlag, wenn gar nichts für dasselbe Objekt spricht (weder Ort noch Aussehen noch Begriff): neues Objekt
SIM_SAME, SIM_DIFF = 0.75, 0.45  # Kosinus-Ähnlichkeit typisch für dasselbe / ein anderes Objekt (DINOv2-small)
W_APP = 1.0  # Gewicht des Aussehens
W_LABEL = 1.0  # Aufschlag, wenn die Objekterkennung zwei verschiedene Begriffsgruppen sieht
BEAM = 64  # Breite der Strahlsuche


def _center(box) -> np.ndarray:
    b = np.asarray(box, float)
    return b[:2] + b[2:] / 2


def link_carries(carries: list[Carry], groups: list[int] | None = None, emb_before=None, emb_after=None,
                 labels: list[tuple[int | None, int | None]] | None = None, max_objects: int = 6,
                 blind_new: bool = False, cam=None, t: np.ndarray | None = None) -> list[int]:  # fmt: skip
    """Welche Tragephasen gehören zum selben Objekt? Gemeinsame Zuordnung aller Tragephasen (Strahlsuche über alle
    Zuordnungen statt Objekt für Objekt): Eine Tragephase setzt ein Objekt fort, wenn sie es dort aufnimmt, wo es
    zuletzt abgelegt wurde (gleiche Kamera: Ort; andere Kamera: nur Aussehen), oder sie beginnt ein neues Objekt.
    Eine über einen Schnitt in der Hand getragene Fortsetzung gehört immer zur offenen Tragephase davor.

    groups: Kameragruppe je Einstellung; emb_before/emb_after: Einbettung je Tragephase (freie Ansicht vor dem
    Greifen / nach dem Ablegen, None = keine); labels: (Begriffsgruppe vorher, nachher) aus der Objekterkennung.
    blind_new (gelerntes Verstehen): Spricht nichts für dasselbe Objekt (andere Kamera, kein Aussehen, kein Begriff – z. B. Schritte,
    deren Ort nur die Hand zeigt), ist es ein neues; Menschen greifen meist den nächsten Gegenstand. Mit Regeln aus, weil dort doppelte
    Ablagen nach einem Schnitt (repeated_at_cut, replay.py) nur am selben Objekt erkannt werden.
    cam, t (camera_motion.CameraMotion, Zeitachse): Bewegt sich die Kamera, werden Orte derselben Einstellung ohne ihren Schwenk verglichen.
    Gibt die Objektnummer je Tragephase zurück (0, 1, … in der Reihenfolge des ersten Greifens)."""
    n = len(carries)
    if n == 0:
        return []
    groups = groups or list(range(max(c.shot for c in carries) + 1))
    eb = emb_before if emb_before is not None else [None] * n
    ea = emb_after if emb_after is not None else [None] * n
    lab = labels or [(None, None)] * n

    def last_view(chain: list[int]):
        """Letzte Ansicht des Objekts (Tragephasen chain). Widerspricht sie seiner eigenen freien Ansicht vor dem Greifen
        (so unähnlich wie ein anderes Objekt), war die Maske beim Ablegen unbrauchbar – dann zählt die Ansicht davor
        (T22: Maske in der Nahaufnahme 2,8 × so groß wie der Würfel)."""
        e = ea[chain[-1]]
        own = next((eb[m] for m in reversed(chain) if eb[m] is not None), None)
        return own if e is not None and own is not None and float(np.dot(e, own)) < SIM_DIFF else e

    def link_cost(i: int, j: int, chain: list[int]) -> float:
        ci, cj = carries[i], carries[j]
        if cj.t_grasp is None:  # Fortsetzung in der Hand: nur die offene Tragephase direkt davor
            return 0.0 if ci.t_release is None and ci.shot < cj.shot else np.inf
        if ci.t_release is None and not (ci.shot < cj.shot):
            return np.inf  # noch in der Hand
        if ci.who is not None and cj.who is not None and ci.shot == cj.shot:
            if ci.who == cj.who:
                return 0.0
            if min(ci.who[3], cj.who[3]) - max(ci.who[2], cj.who[2]) > 1.0:
                return np.inf  # beide waren gleichzeitig zu sehen
        cost = 0.0
        if ci.box_after is not None and cj.box_before is not None and groups[ci.shot] == groups[cj.shot]:
            laid = ci.box_after
            if cam is not None and ci.shot == cj.shot:
                laid = cam.boxes(laid, _frame_at(t, ci.t_release), _frame_at(t, cj.t_grasp))
            d = np.linalg.norm(_center(laid) - _center(cj.box_before)) / max(ci.size, cj.size, 1.0)
            if d > LINK_POS_MAX:
                return np.inf
            cost += d
        else:
            cost += LINK_OTHER_CAM
        view = last_view(chain)
        s = None if view is None or eb[j] is None else float(np.dot(view, eb[j]))
        if s is not None:
            cost += W_APP * float(np.clip((SIM_SAME - s) / (SIM_SAME - SIM_DIFF), 0.0, 2.0))
        li, lj = lab[i][1], lab[j][0]
        if li is not None and lj is not None and li != lj:
            cost += W_LABEL
        elif blind_new and s is None and cost == LINK_OTHER_CAM and (li is None or lj is None):
            cost += LINK_BLIND
        return cost

    # Zustand: (Kosten, Objektnummer je bisheriger Tragephase, letzte Tragephase je Objekt)
    beams: list[tuple[float, list[int], list[int]]] = [(0.0, [], [])]
    for j in range(n):
        nxt = []
        for cost, assign, last in beams:
            opts = []
            if carries[j].t_grasp is not None and len(last) < max_objects:
                opts.append((LINK_NEW, len(last)))
            for o, i in enumerate(last):
                if carries[i].interval[1] <= carries[j].interval[0] + 1e-6 or (carries[j].t_grasp is None and carries[i].t_release is None):
                    c = link_cost(i, j, [m for m in range(j) if assign[m] == o])
                    if np.isfinite(c):
                        opts.append((c, o))
            if not opts:  # nichts passt (z. B. Fortsetzung ohne offene Tragephase): neues Objekt
                opts.append((LINK_NEW, len(last)))
            for c, o in opts:
                new_last = list(last)
                if o == len(last):
                    new_last.append(j)
                else:
                    new_last[o] = j
                nxt.append((cost + c, assign + [o], new_last))
        nxt.sort(key=lambda x: x[0])
        beams = nxt[:BEAM]
    return beams[0][1]


# ---------------------------------------------------------------------------------------------- Ausgabe
def _interp_boxes(t: np.ndarray, ts: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ok = np.isfinite(boxes).all(1)
    out = np.full((len(t), 4), np.nan)
    if ok.sum() == 0:
        return out
    for j in range(4):
        out[:, j] = np.interp(t, ts[ok], boxes[ok, j])
    return out


def _frame_at(t: np.ndarray, tm: float) -> int:
    return int(np.clip(np.searchsorted(t, tm), 0, len(t) - 1))


def object_results(carries: list[Carry], assign: list[int], hand: HandTrack, ranges: list[tuple[int, int]],
                   groups: list[int] | None = None, cam=None) -> list:  # fmt: skip
    """Je Objekt eine object_states.StateResult (Zustand ruht an Ort k / in der Hand, Boxen, Ereignisse, Orte) im
    Format des bisherigen Trackers – so bleiben Schrittfolge (object_steps), Benennung (object_names), Zusammenfassung
    (combine_objects), Retargeting und TaskSpec unverändert nutzbar. cam: Bewegt sich die Kamera, wandern die Ruhe-Boxen mit dem Bild."""
    from vidlearn.video.object_states import N_HIST, Place, StateResult
    from vidlearn.video.objects import ObjectTrack

    t = hand.t
    n = len(t)
    groups = groups or list(range(len(ranges)))
    shot_of = np.zeros(n, int)
    for si, (a, b) in enumerate(ranges):
        shot_of[a:b] = si
    out = []
    for o in sorted(set(assign), key=lambda o: min(carries[j].interval[0] for j in range(len(carries)) if assign[j] == o)):
        cs = [carries[j] for j in range(len(carries)) if assign[j] == o]
        places: list[Place] = []
        place_group: list[int] = []
        place_at: list[tuple[int, int]] = []  # (Einstellung, Bild), in dem die Box gemessen wurde

        def add_place(box, shot, tm) -> int:
            box = np.asarray(box, float)
            frames = np.zeros(n, bool)
            places.append(Place(box.copy(), _center(box), float(np.sqrt(box[2] * box[3])), frames,
                                np.full(N_HIST, 1.0 / N_HIST, np.float32), 1.0))  # fmt: skip
            place_group.append(groups[shot])
            place_at.append((shot, _frame_at(t, tm if tm is not None else t[ranges[shot][0]])))
            return len(places) - 1

        def rest_box(k: int, i) -> np.ndarray:
            """Ruhe-Box des Orts k in Bild i (Zahl oder Feld) derselben Einstellung; anderswo wie gemessen."""
            shot, at = place_at[k]
            if cam is None or not cam.moving[shot]:
                return places[k].box
            i = np.clip(i, ranges[shot][0], ranges[shot][1] - 1)
            return cam.back(cam.boxes(places[k].box, at), i)

        state = np.full(n, -3)  # -3 = noch offen
        boxes = np.full((n, 4), np.nan)
        detected = np.zeros(n, bool)
        events = []
        k_rest = None
        first = cs[0]
        if first.box_before is not None:
            k_rest = add_place(first.box_before, first.shot, first.t_grasp)
        for c in cs:
            a, b = ranges[c.shot]
            g0 = c.t_grasp if c.t_grasp is not None else float(t[a])
            g1 = c.t_release if c.t_release is not None else float(t[b - 1]) + 1e-6
            carry = (t >= g0) & (t < g1)
            # davor: ruht am letzten Ort (bis zum Greifen)
            before = (state == -3) & (t < g0)
            if k_rest is not None:
                state[before] = k_rest
            if c.box_before is not None and c.t_grasp is not None:
                if k_rest is None or place_group[k_rest] != groups[c.shot] or \
                        np.linalg.norm(_center(rest_box(k_rest, _frame_at(t, g0))) - _center(c.box_before)) > 0.5 * c.size:
                    k_rest = add_place(c.box_before, c.shot, g0)  # dasselbe Objekt aus anderer Kamera / neu gesehen
                    state[before & (shot_of == c.shot)] = k_rest
                events.append(("greifen", float(g0), int(k_rest)))
            state[carry] = -1
            tb = _interp_boxes(t[carry], c.t_track, c.boxes)
            boxes[carry] = tb
            detected[carry] = np.isfinite(tb).all(1)
            if c.t_release is not None and c.box_after is not None:
                k_rest = add_place(c.box_after, c.shot, g1)
                events.append(("loslassen", float(g1), int(k_rest)))
        if k_rest is not None:
            state[state == -3] = k_rest
        state[state == -3] = -1 if k_rest is None else k_rest
        # Ruhe-Boxen: Box des Orts, gemessen in dieser Einstellung (Orte gelten innerhalb einer Kameragruppe)
        for k, p in enumerate(places):
            m = state == k
            boxes[m] = rest_box(k, np.flatnonzero(m))
            same = np.array([groups[s] == place_group[k] for s in shot_of])
            p.frames = m & same
            detected[m & same] = True
        # Lücken (z. B. in der Hand ohne Maske): Nachbarboxen
        ok = np.isfinite(boxes).all(1)
        if ok.any():
            for j in range(4):
                boxes[:, j] = np.interp(t, t[ok], boxes[ok, j])
        else:
            boxes[:] = [0, 0, 1, 1]
        meta = {"method": "Tragephasen", "places": len(places), "start_place": 0 if places else -1, "events": events,
                "shots": [list(r) for r in ranges], "rest_box_measured_only": True}  # fmt: skip
        track = ObjectTrack(t.copy(), hand.frame_idx.copy(), np.ones(n, bool), boxes, hand.width, hand.height, hand.fps,
                            meta, detected, state)  # fmt: skip
        free = np.column_stack([p.frames for p in places]) if places else np.zeros((n, 0), bool)
        gain = float(sum(c.displacement * c.evidence for c in cs)) * 10
        bounds = [(float(t[a]), float(t[b - 1])) for a, b in ranges]
        out.append(StateResult(track, places, 0 if places else -1, events, free, None, float(np.median([c.size for c in cs])),
                               bounds, gain))  # fmt: skip
    return out


def hand_at_objects(hand: HandTrack, carries: list[Carry], ranges: list[tuple[int, int]], min_run: float = 0.3, by_step: bool = False):
    """Handspur fürs Retargeting:
    - je Einstellung die Hand, die dort greift (Mehrheit der Tragephasen); by_step: zwischen zwei Tragephasen wechselt sie in der
      Mitte der Pause – vor jedem Greifen gilt schon die Hand, die gleich greift (sie ist erst im Rückblick bekannt);
    - während jeder Tragephase Bild für Bild die Hand an der Objektmaske. Die Handerkennung springt sonst gern auf
      die ruhende Hand (TT1: die greifende Hand verschwand mit der Tasse oben aus dem Bild, erkannt blieb die Hand an
      der großen Tasse – das Retargeting wäre ihr gefolgt);
    - ist keine Hand an der Maske zu sehen, misst die Maske, wo die Hand ist: die letzte Hand an der Maske wird mit
      der Maske mitverschoben (gleiche Größe → gleiche Tiefe). Ohne eine solche Hand: Lücke (wird überbrückt).
    Gibt (HandTrack, Wahl je Einstellung als "haupt"/"andere" relativ zu `hand`) zurück."""
    t = hand.t
    n = len(t)
    has_alt = hand.alt_valid is not None and hand.alt_valid.any()
    choice = []
    use_alt = np.zeros(n, bool)
    for si, (a, b) in enumerate(ranges):
        cs = [c for c in carries if c.shot == si]
        alt = has_alt and bool(cs) and sum(c.hand == 1 for c in cs) > sum(c.hand == 0 for c in cs)
        use_alt[a:b] = alt
        if by_step and has_alt and cs:
            cs = sorted(cs, key=lambda c: c.interval)
            mid = [0.5 * (min(p.interval[1], t[b - 1]) + max(q.interval[0], t[a])) for p, q in zip(cs, cs[1:])]
            for c, lo, hi in zip(cs, [-np.inf, *mid], [*mid, np.inf]):
                use_alt[a:b][(t[a:b] >= lo) & (t[a:b] < hi)] = c.hand == 1
        choice.append("andere" if alt else "haupt")
    hands = [hand, hand.swapped(0, n)] if has_alt else [hand]
    views = [hand_points(h) for h in hands]
    W, H = hand.width, hand.height
    dt = float(np.median(np.diff(t))) if n > 1 else 1 / 30
    hs = _shot_hand_size(views[0][0], hand.valid)
    # Ergebnis: Landmarks je Bild (zunächst die gewählte Hand)
    out = hand
    for s_, e_ in _runs(use_alt):
        out = out.swapped(int(s_), int(e_))
    valid = out.valid.copy()
    img = out.image_lm.copy()
    world = out.world_lm.copy()
    synthetic = np.zeros(n, bool)
    for c in carries:
        # nur innerhalb der eigenen Einstellung: Boxen und Hände anderer Einstellungen stammen aus einer anderen
        # Kamera (eine offene Tragephase reichte sonst bis zum Videoende, ein Ablegen am Schnitt ins erste Bild der
        # nächsten Einstellung – dort entstand eine verschobene Hand aus der alten Kamera, Video_8_Keys)
        a, b = ranges[c.shot]
        g0, g1 = c.interval
        idx = np.flatnonzero((t >= g0) & (t <= g1) & (np.arange(n) >= a) & (np.arange(n) < b))
        if not len(idx):
            continue
        tb = _interp_boxes(t[idx], c.t_track, c.boxes)
        pref = np.full(len(idx), -1)
        for q, (j, box) in enumerate(zip(idx, tb)):
            if not np.isfinite(box).all():
                continue
            d = [(_box_dist(p[j], box) if hv[j] else np.inf) for p, hv in views]
            if min(d) <= HAND_AT_HANDS * hs:
                pref[q] = int(np.argmin(d))
        # kurze Wechsel glätten
        for val in range(len(hands)):
            runs = [(s_, e_) for s_, e_ in _runs(pref == val) if (e_ - s_) * dt >= min_run or (e_ - s_) == len(idx)]
            for s_, e_ in runs:
                src = hands[val]
                js = idx[s_:e_]
                valid[js] = src.valid[js]
                img[js] = src.image_lm[js]
                world[js] = src.world_lm[js]
        # keine Hand an der Maske: letzte Hand an der Maske mit der Maske verschieben
        ref = None
        for q, j in enumerate(idx):
            box = tb[q]
            if pref[q] >= 0 and valid[j]:
                ref = (j, box)
                continue
            if not np.isfinite(box).all():
                if ref is None:
                    valid[j] = False
                continue
            if ref is None:
                valid[j] = False  # (noch) keine Hand am Objekt gesehen: Lücke
                continue
            jr, br = ref
            shift = (_center(box) - _center(br)) / [W, H]
            img[j] = img[jr]
            img[j, :, 0] += shift[0]
            img[j, :, 1] += shift[1]
            world[j] = world[jr]
            valid[j] = True
            synthetic[j] = True
    res = HandTrack(t.copy(), hand.frame_idx.copy(), valid, img, world, out.score.copy(), W, H, hand.fps,
                    {**out.meta, "synthetic_from_object": int(synthetic.sum())}, out.alt_valid, out.alt_image_lm,
                    out.alt_world_lm, out.alt_score)  # fmt: skip
    return res, choice


# ---------------------------------------------------------------------------------------------- Gesamtablauf
def _label_groups(dets) -> tuple[list, dict, list]:
    """(Begriffsgruppen, Begriff → Gruppen, Begriffe) der Objekterkennung."""
    groups = dets.meta.get("groups") or [dets.meta.get("prompts", [])]
    prompts = dets.meta.get("prompts", [])
    owner = {p: [g for g, terms in enumerate(groups) if p in terms] for p in prompts}
    return groups, owner, prompts


def _detected_group(dets, box, t0: float, t1: float) -> int | None:
    """Begriffsgruppe, die die Objekterkennung an der Box zwischen t0 und t1 sieht (Score-gewichtete Mehrheit von
    mindestens 60 %, nur eindeutig einer Gruppe zugeordnete Begriffe), sonst None."""
    from vidlearn.video.object_states import _iou_boxes

    if box is None:
        return None
    groups, owner, prompts = _label_groups(dets)
    fr = np.flatnonzero((dets.t >= t0) & (dets.t <= t1))
    S = np.zeros(len(groups))
    for m in np.flatnonzero(np.isin(dets.frame, fr)):
        gs = owner.get(prompts[dets.label[m]], []) if 0 <= dets.label[m] < len(prompts) else []
        if len(gs) == 1 and _iou_boxes(dets.box[m], box) > 0.3:
            S[gs[0]] += dets.score[m]
    if S.sum() <= 0 or S.max() < 0.6 * S.sum():
        return None
    return int(np.argmax(S))


def carry_labels(carries: list[Carry], dets, window: float = 1.0) -> list[tuple[int | None, int | None]]:
    """Begriffsgruppe (Index in dets.meta["groups"]) der Objekterkennung an jeder Tragephase: vor dem Greifen
    (Box vorher) und nach dem Ablegen (Box nachher); None, wenn dort nichts Eindeutiges erkannt wurde. Ein Objekt bleibt
    unterwegs dasselbe: Fehlt eine Seite (am Schnitt schon in der Hand), gilt die andere."""
    if dets is None or len(dets.box) == 0:
        return [(None, None)] * len(carries)

    def vote(box, t0, t1):
        return _detected_group(dets, box, t0, t1)

    out = []
    for c in carries:
        t_pre = c.prompt[0] if c.prompt else (c.t_grasp or 0.0) - window
        before = vote(c.box_before, t_pre, c.t_grasp if c.t_grasp is not None else t_pre)
        after = vote(c.box_after, c.t_release, c.t_release + window) if c.t_release is not None else None
        out.append((before if before is not None else after, after if after is not None else before))
    return out


def _told_names(carries: list[Carry], assign: list[int], steps, named: list) -> list[int | None]:
    """Begriffsgruppe je Objekt (Reihenfolge wie object_results) laut Drehbuch: Mehrheit der Schritte, in denen es getragen wird."""
    order = sorted(set(assign), key=lambda o: min(c.interval[0] for c, a in zip(carries, assign) if a == o))
    votes: list[dict[int, int]] = [{} for _ in order]
    for c, o in zip(carries, (order.index(a) for a in assign)):
        a, b = c.interval
        over = [min(b, r) - max(a, g) for g, r in steps]
        k = int(np.argmax(over)) if over else 0
        if over and over[k] > 0 and named[k] is not None:
            votes[o][named[k]] = votes[o].get(named[k], 0) + 1
    return [max(v, key=v.get) if v else None for v in votes]


def embed_carries(carries: list[Carry]) -> tuple[list | None, list | None]:
    """DINOv2-Einbettungen der freien Ansichten vor dem Greifen / nach dem Ablegen (None ohne das Extra)."""
    from vidlearn.video.appearance import AppearanceEncoder, encoder_available

    if not carries or not encoder_available():
        return None, None
    enc = AppearanceEncoder()
    try:
        crops = [(i, side, c) for i, cr in enumerate(carries) for side, c in (("b", cr.crop_before), ("a", cr.crop_after))
                 if c is not None]  # fmt: skip
        E = enc.embed([c for _, _, c in crops]) if crops else []
    finally:
        enc.close()
    eb, ea = [None] * len(carries), [None] * len(carries)
    for (i, side, _), e in zip(crops, E):
        (eb if side == "b" else ea)[i] = e
    return eb, ea


def save_carries(path: Path, key: dict, carries: list[Carry], eb, ea) -> None:
    """Tragephasen (teurer Teil: SAM 2, DINOv2) zwischenspeichern – Zuordnung, Handspur und Ausgabe lassen sich daraus
    ohne Segmentierer neu rechnen. Eigene Zwischenergebnisse dieses Projekts (pickle)."""
    with open(path, "wb") as f:
        pickle.dump({"key": key, "carries": carries, "eb": eb, "ea": ea}, f)


def load_carries(path: Path, key: dict):
    """(Tragephasen, Einbettungen vorher, nachher) aus dem Zwischenspeicher oder None (fehlt / anderer Schlüssel)."""
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            d = pickle.load(f)
    except Exception:  # alte/defekte Datei
        return None
    if d.get("key") != key:
        return None
    return d["carries"], d["eb"], d["ea"]


STILL_THERE = 0.5  # "bleibt liegen": in mindestens so vielen Bildern danach an derselben Stelle erkannt


def refute_supports(obj: ObjectTrack, dets) -> list[int]:
    """"auf X" widerlegen: Wird X später weggetragen und das Objekt liegt danach unverändert da, stand es nicht darauf.
    In Schrägsicht sieht "dahinter" wie "auf" aus (T15: Tasse hinter dem Kopfhörer). Ändert meta["steps"] (on = None,
    Höhenstufen neu) und gibt die Nummern der geänderten Schritte zurück."""
    from vidlearn.video.object_states import _iou_boxes

    steps = obj.meta.get("steps") or []
    changed = []
    for k, st in enumerate(steps):
        i, j, te = st["obj"], st["on"], st["t_release"]
        if j is None or j < 0 or te is None or dets is None:
            continue
        later = [x for x in steps if x["obj"] == j and x["t_grasp"] is not None and x["t_grasp"] > te]
        if not later or any(x["obj"] == i and x["t_grasp"] is not None and x["t_grasp"] > te for x in steps):
            continue  # X bleibt liegen bzw. das Objekt wird selbst noch bewegt (Turm abbauen, zusammen tragen)
        end = later[0]["t_release"]
        after = np.flatnonzero(dets.t > end) if end is not None else np.zeros(0, int)
        if not len(after):
            continue
        box = obj.obj_boxes[min(int(np.searchsorted(obj.t, te + 0.3)), len(obj) - 1), i]
        m = np.flatnonzero(np.isin(dets.frame, after) & (dets.score >= RELOC_SCORE))
        there = {int(dets.frame[q]) for q in m if _iou_boxes(dets.box[q], box) > 0.6}
        if len(there) >= STILL_THERE * len(after):
            st["on"] = None
            changed.append(k)
    if changed:
        stack_levels(steps)
    return changed


def stack_levels(steps: list[dict]) -> None:
    """Höhenstufen der Schritte neu zählen, nachdem sich ein "on" geändert hat."""
    level: dict[int, int] = {}
    for st in sorted(steps, key=lambda x: x["t_release"] if x["t_release"] is not None else np.inf):
        st["grasp_level"] = level.get(st["obj"], 0)
        if st["t_release"] is not None:
            on = st["on"]
            level[st["obj"]] = 0 if on is None else level.get(on, 0) + 1
            st["release_level"] = level[st["obj"]]


def track_objects_by_carries(video, dets, hand: HandTrack, ranges: list[tuple[int, int]], groups: list[int] | None = None,
                             verbose: bool = True, cache: Path | None = None, key: dict | None = None,
                             ignore=None, by_object: bool = False, drop_repeats: bool | None = None,
                             relocate: bool = False, opening: bool = True, masks: Path | None = None,
                             steps: list[tuple[float, float]] | None = None, named: list | None = None, moved: list | None = None):  # fmt: skip
    """Greifzentrierte Objektverfolgung: Tragephasen finden (SAM 2), Aussehen vergleichen (DINOv2, falls vorhanden),
    gemeinsam Objekten zuordnen, benennen (Begriffsgruppen der Objekterkennung) und im Format des bisherigen Trackers
    ausgeben. Gibt (ObjectTrack | None, Handspur fürs Retargeting, Handwahl je Einstellung, Tragephasen) zurück.
    cache/key: Zwischenspeicher der Tragephasen (save_carries) – bei passendem Schlüssel ohne Segmentierer.
    by_object (Option zustandswechsel): Fortsetzung offener Tragephasen über das Objekt (find_carries) und Wegfall
    wiederholter Ablagen nach einem Schnitt (repeated_at_cut). drop_repeats (Standard = by_object) schaltet nur den
    Wegfall: die Wiederholungserkennung (replay.detect_replays) braucht das doppelte Ereignis noch und läuft vorher.
    relocate (Option ortswechsel): bleibende Ortswechsel laut Objekterkennung ohne Tragephase ergänzen (relocations,
    relocated_carries) – eigener Zwischenspeicher, nur wenn es welche gibt.
    opening: Loslassen auch am Öffnen der Hand (Schalter, Standard an). masks: Masken-Zwischenspeicher
    (segment.CachedSegmenter; Standard `<name>_masken.pkl` neben `cache`).
    steps (gelerntes Verstehen, understand/apply.py): (Greifen, Ablegen) je Schritt – dann entfällt die Suche nach Tragephasen
    mit Regeln (find_carries, relocations); zu jedem Schritt wird nur das Objekt bestimmt (step_carries.carries_from_steps).
    named (Drehbuch, storyboard.py): Begriffsgruppe des gegriffenen Gegenstands je Schritt (None = unbekannt).
    moved (movers.py): je Schritt der schon einzeln verfolgte Umzug (None = noch zu suchen)."""
    from vidlearn.video.segment import CachedSegmenter

    if drop_repeats is None:
        drop_repeats = by_object
    found = load_carries(cache, key or {}) if cache is not None else None
    if found is not None and verbose:
        print(f"Tragephasen aus Cache: {cache}")
    if masks is None and cache is not None:
        masks = mask_cache_path(cache)
    seg = CachedSegmenter(masks)  # (SAM wird erst geladen, wenn eine Maske fehlt)
    try:
        return _track_by_carries(video, dets, hand, ranges, groups, verbose, cache, key, ignore, by_object, drop_repeats,
                                 relocate and steps is None, opening, masks, found, seg, steps, named, moved)  # fmt: skip
    finally:
        if verbose and (seg.hits or seg.misses):
            print(f"  SAM-Masken: {seg.hits} aus dem Zwischenspeicher, {seg.misses} neu gerechnet")
        seg.close()


def mask_cache_path(cache: Path) -> Path:
    """Masken-Zwischenspeicher eines Clips (gemeinsam für alle Tragephasen-Zwischenspeicher desselben Clips)."""
    stem = cache.stem.split("_carries")[0]
    return cache.with_name(f"{stem}_masken.pkl")


def _track_by_carries(video, dets, hand, ranges, groups, verbose, cache, key, ignore, by_object, drop_repeats, relocate,
                      opening, masks, found, seg, steps=None, named=None, moved=None):  # fmt: skip
    from vidlearn.video.object_states import combine_objects, object_names

    if found is not None:
        carries, eb, ea = found
    elif steps is not None:
        from vidlearn.video.step_carries import carries_from_steps

        carries = carries_from_steps(video, hand, ranges, steps, seg, dets, ignore=ignore, verbose=verbose, named=named,
                                     moved=moved)  # fmt: skip
        eb, ea = embed_carries(carries)
        if cache is not None:
            save_carries(cache, key or {}, carries, eb, ea)
    else:
        carries = find_carries(video, hand, ranges, seg=seg, dets=dets, verbose=verbose, ignore=ignore,
                               by_object=by_object, opening=opening)  # fmt: skip
        eb, ea = embed_carries(carries)
        if cache is not None:
            save_carries(cache, key or {}, carries, eb, ea)
    moves = relocations(dets, carries, ranges, ignore) if relocate else []
    if moves:
        cache2 = cache.with_name(f"{cache.stem}_ortswechsel.pkl") if cache is not None else None
        key2 = {**(key or {}), "ortswechsel": RELOC_VERSION, "stellen": [[m.shot, m.i_leave, m.i_arrive, m.held] for m in moves]}
        found = load_carries(cache2, key2) if cache2 is not None else None
        if found is not None:
            carries, eb, ea = found
        else:
            n = len(carries)
            carries = relocated_carries(video, dets, hand, ranges, carries, moves, seg=seg, verbose=verbose,
                                        opening=opening)  # fmt: skip
            if len(carries) > n:
                eb, ea = embed_carries(carries)
            if cache2 is not None:
                save_carries(cache2, key2, carries, eb, ea)
    cam = getattr(dets, "cam", None)
    if not carries:
        return None, hand, ["haupt"] * len(ranges), carries
    labels = carry_labels(carries, dets)
    more = {"max_objects": MAX_LEARNED} if named is not None else {}  # (viele Gegenstände: YouTube)
    assign = link_carries(carries, groups, eb, ea, labels, blind_new=steps is not None, cam=cam, t=hand.t, **more)
    drop = repeated_at_cut(carries, assign, ranges, hand.t) if drop_repeats else set()
    if drop:  # Wiederholung des Ablegens nach einem Schnitt: doppelter Schritt entfällt, Zuordnung neu
        if verbose:
            for i in sorted(drop):
                print(f"  Wiederholung nach dem Schnitt (Objekt kurz davor abgelegt): Tragephase "
                      f"{carries[i].t_grasp:.2f} s entfällt")  # fmt: skip
        keep = [i for i in range(len(carries)) if i not in drop]
        carries = [carries[i] for i in keep]
        eb = [eb[i] for i in keep] if eb is not None else None
        ea = [ea[i] for i in keep] if ea is not None else None
        labels = [labels[i] for i in keep]
        assign = link_carries(carries, groups, eb, ea, labels, blind_new=steps is not None, cam=cam, t=hand.t, **more)
    results = object_results(carries, assign, hand, ranges, groups, cam)
    hand_track, choice = hand_at_objects(hand, carries, ranges, by_step=named is not None)
    if verbose:
        print(f"Objekte (greifzentriert): {len(results)} bewegt, {len(carries)} Tragephasen")
    if len(results) == 1:
        obj = results[0].track
        steps = None
    else:
        told = _told_names(carries, assign, steps, named) if named is not None and steps is not None else None
        names_idx = object_names(results, dets, told) if dets is not None else list(range(len(results)))
        obj = combine_objects(results, names_idx, dets.meta.get("groups") or [dets.meta.get("prompts", [])]
                              if dets is not None else [[f"object {i + 1}"] for i in range(len(results))])  # fmt: skip
        obj.meta["method"] = "Tragephasen"
        obj.meta["rest_box_measured_only"] = True
        for k in refute_supports(obj, dets):
            if verbose:
                print(f"  Schritt {k + 1}: liegt noch da, nachdem die vermeintliche Unterlage weggetragen wurde – nicht 'auf'")
        steps = obj.meta["steps"]
    obj.meta["carries"] = [{"shot": c.shot, "t_grasp": c.t_grasp, "t_release": c.t_release, "object": int(assign[i]),
                            "hand": c.hand, "evidence": round(c.evidence, 2), "displacement": round(c.displacement, 2)}
                           for i, c in enumerate(carries)]  # fmt: skip
    if verbose and steps:
        names = [o["name"] for o in obj.meta["objects"]]
        for k, st in enumerate(steps):
            tg = f"{st['t_grasp']:5.2f}" if st["t_grasp"] is not None else "  ?  "
            tr = f"{st['t_release']:5.2f}" if st["t_release"] is not None else "  ?  "
            print(f"  Schritt {k + 1}: '{names[st['obj']]}' greifen {tg} s, ablegen {tr} s")
    return obj, hand_track, choice, carries
