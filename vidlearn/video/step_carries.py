"""Gelerntes Verstehen in der Pipeline: aus Schritten (Greifen, Ablegen) werden Tragephasen (carries.Carry).

Bisher entschieden Regeln, ob, wann und was getragen wird (carries.find_carries). Hier stehen Schritte und Zeiten schon fest – das
Gremium hat sie bestimmt (understand/apply.py). Offen ist nur, *welches Objekt* es war. Dazu wird je Schritt der Gegenstand an der
Hand im letzten freien Blick vor dem Greifen markiert und mit SAM 2 bis nach dem Ablegen verfolgt (carries.follow_candidate mit
Candidate.span). Eine Maske gilt, wenn sie sich in dieser Zeit bewegt und eine Hand daran ist; sonst wird die nächste Markierung
versucht. Gibt es keinen freien Blick davor (die Hand liegt schon am Gegenstand), wird der Clip rückwärts angesehen: Nach dem
Ablegen liegt der Gegenstand frei, von dort wird er bis zum Greifen zurückverfolgt (`follow_back`).

Reicht ein Schritt über Schnitte, entsteht je Einstellung ein Stück; nach dem Schnitt wird das Objekt zuerst rückwärts vom Ablegen
her gesucht, dann in der Hand bzw. über die Objekterkennung. Findet SAM nichts, bleibt der Schritt trotzdem erhalten: Dann zeigt
die Hand, wo gegriffen und abgelegt wurde (`carry_from_hand`). Nur ohne Hand *und* ohne Objekt lässt sich kein Ort angeben, dann
entfällt das Stück."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from vidlearn.video.carries import (
    MOVE_SIZES,
    ONSET_NEAR_FRAMES,
    ONSET_NEAR_START,
    PALM,
    STILL_NET,
    STRIDE,
    THUMB_TIP,
    Candidate,
    Carry,
    _center,
    _centers,
    _free_view,
    _held_problem,
    _off_object,
    _read_frames,
    _shot_hand_extent,
    _shot_hand_scale,
    follow_candidate,
    grasp_candidates,
    hand_points,
    masked_crop,
    object_continuations,
    place_candidates,
)
from vidlearn.video.hands import INDEX_TIP

STEP_CARRY_VERSION = 5  # Cache-Schlüssel von <name>_carries_netz.pkl
MIN_PIECE = 0.3  # kürzere Stücke am Schnitt sind Rundung des 10-Hz-Rasters [s]
GRASP_NEAR = 1.0  # Markierungen, bei denen die Hand höchstens so weit vom gelernten Greifen verweilt [s]
STAYS = 0.75  # überlappt die Maske ihren Ausgangsort in jedem Bild mindestens so stark, wurde das Objekt nicht getragen
MASK_TRIES = 2  # so viele weitere Maskenvorschläge an derselben Stelle, wenn die Maske an ihrem Platz bleibt
AFTER_WINDOW = 1.5  # Ablage = Median der Maske in dieser Zeit nach dem Ablegen [s]
LATE_REST = 0.5  # liegt ein erst nach dem Greifen markierter Gegenstand so lange still, ist die Markierung sein Ausgangsort [s]


def pieces(step: tuple[float, float], ranges, t: np.ndarray, ignore=()) -> list[tuple[int, float | None, float | None]]:
    """Stücke eines Schritts je Einstellung: (Einstellung, Greifen | None, Ablegen | None). None = über den Schnitt gehalten."""
    out = []
    for si, (a, b) in enumerate(ranges):
        lo, hi = max(step[0], float(t[a])), min(step[1], float(t[b - 1]))
        if si not in ignore and hi - lo >= MIN_PIECE:
            out.append((si, lo, hi))
    if not out:
        return []
    return [(si, lo if k == 0 else None, hi if k == len(out) - 1 else None) for k, (si, lo, hi) in enumerate(out)]


def stays_in_place(boxes: np.ndarray, start: np.ndarray) -> float:
    """Kleinste Überlappung der Maske mit ihrem Ausgangsort (Schnittfläche / kleinere der beiden Boxen; ein Ausreißer zählt nicht).
    Ein getragener Gegenstand verlässt seinen Platz (nahe 0). Bleibt sie groß, wurde die Maske nur verdeckt oder ist gewachsen – z. B.
    die Verpackung, von der ein Würfel genommen wurde (T22), oder ein Gegenstand, vor dem ein anderer weggenommen wurde (TT14)."""
    lo = np.maximum(boxes[:, :2], start[:2])
    hi = np.minimum(boxes[:, :2] + boxes[:, 2:], start[:2] + start[2:])
    v = np.prod(np.clip(hi - lo, 0, None), axis=1) / np.maximum(np.minimum(np.prod(boxes[:, 2:], axis=1), np.prod(start[2:])), 1e-9)
    return float(np.sort(v)[min(1, len(v) - 1)]) if len(v) else 0.0


def carry_in_span(video, hands, views, cand: Candidate, shot: int, a: int, b: int, hs: float, o: float, ts, boxes, near, near_hand,
                  palms, crop_before, last_mask, idx) -> Carry | None:  # fmt: skip
    """Verfolgung zu bekannten Zeiten auswerten (ersetzt carries._analyse): Ist die Maske das getragene Objekt, und wo lag es
    vorher und nachher? cand.why nennt den Grund, wenn nicht."""
    ci, valid = _centers(ts, boxes)
    if valid.sum() < 3:
        cand.why = "Maske verloren"
        return None
    g, r = cand.span
    t0, t1 = (ts[0] if cand.held else g), (ts[-1] if r is None else r)
    inside = (ts >= t0 - 0.3) & (ts <= t1 + 0.5)
    d0 = np.linalg.norm(ci - ci[0], axis=1) / o
    disp = float(np.max(d0[inside & valid], initial=0.0))
    if disp < MOVE_SIZES and not cand.still_ok:
        cand.why = f"zu wenig verschoben ({disp:.2f} Objektgrößen)"
        return None
    if not (cand.held or cand.still_ok or cand.may_stay):
        b0 = boxes[int(np.argmax(valid))]
        if stays_in_place(boxes[inside & valid], b0) >= STAYS:
            cand.why = "bleibt an seinem Platz"
            cand.rejected = [*(cand.rejected or []), b0]
            return None
    at_hand = inside & (near_hand >= 0)
    if at_hand.sum() < ONSET_NEAR_FRAMES and not (cand.by_object or cand.still_ok):
        cand.why = "keine Hand am Objekt"
        return None
    gh = int(np.bincount(near_hand[at_hand]).argmax()) if at_hand.any() else cand.hand
    if cand.held and (at_hand.any() or not cand.by_object):
        cand.why = _held_problem(ci, valid, palms[:, gh], int(np.searchsorted(ts, t1)), hs) or ""
        if cand.why:
            return None
    calm = np.flatnonzero((d0 <= ONSET_NEAR_START) & (ts <= t1))
    onset = float(ts[0]) if cand.held else float(np.clip(ts[calm[-1]] if len(calm) else g, g, max(g, t1)))
    box_after = crop_after = t_stop = None
    if r is not None:
        after = valid & (ts >= r) & (ts <= r + AFTER_WINDOW)
        free = after & ~near
        use = free if free.sum() >= 2 else after
        if use.any():
            box_after = np.median(boxes[use], axis=0)
        else:  # Maske beim Ablegen verloren: die Hand zeigt den Ort, das Objekt die Größe
            last = boxes[valid & (ts <= r)][-1] if (valid & (ts <= r)).any() else boxes[valid][-1]
            p = _grasp_point(views, hands[0].t, r, gh)
            box_after = last if p is None else np.r_[p - last[2:] / 2, last[2:]]
        rest = np.linalg.norm(ci - _center(box_after), axis=1) / o < STILL_NET
        away = np.flatnonzero(~rest & (ts <= r))
        t_stop = float(ts[min(away[-1] + 1, len(ts) - 1)]) if len(away) else float(ts[0])
        t_stop = min(t_stop, float(r))
        if last_mask is not None and use.any():
            rgb = next(_read_frames(video, [int(hands[0].frame_idx[idx[len(ts) - 1]])]), None)
            if rgb is not None:
                from vidlearn.video.segment import resize_frames

                crop_after = masked_crop(resize_frames([rgb])[0][0], last_mask)
    seg = (ts >= t0) & (ts <= t1)
    return Carry(shot, None if cand.held else float(g), None if r is None else float(r), onset, t_stop,
                 None if cand.held else boxes[int(np.argmax(valid))], box_after, float(o), disp, float(near[seg].mean()) if seg.any() else 0.0,
                 ts, boxes, crop_before, crop_after, (float(ts[0]), float(cand.point[0]), float(cand.point[1])), gh, near_hand)  # fmt: skip


def _grasp_point(views, t: np.ndarray, tm: float, hand: int | None = None, window: float = 0.3) -> np.ndarray | None:
    """Mitte zwischen Daumen- und Zeigefingerspitze um den Zeitpunkt tm (Median, Vollbild-Pixel); None ohne erkannte Hand."""
    js = np.flatnonzero(np.abs(t - tm) <= window)
    for k in ([hand] if hand is not None else []) + [k for k in range(len(views)) if k != hand]:
        p, hv = views[k]
        ok = js[hv[js]]
        if len(ok):
            return np.median(0.5 * (p[ok, THUMB_TIP] + p[ok, INDEX_TIP]), axis=0)
    return None


def grasp_marks(hands, views, dets, a: int, b: int, g: float, hsz, size_hs, until: float | None = None) -> list[Candidate]:
    """Markierungen für das Objekt, das zur Zeit g gegriffen wird, beste zuerst: wo eine Hand um g verweilt, wo sie zu g ist, und
    Gegenstände, die um g von ihrem Platz verschwinden. Jede mit dem letzten freien Blick davor.
    until: stattdessen die übrigen Stellen, die nach g, aber vor `until` verlassen werden (freier Blick erst nach dem Greifen)."""
    t = hands[0].t
    hs_max = max(x for x in hsz if x)
    marks: list[tuple[float, int, Candidate]] = []
    for k, (h, (p, hv)) in enumerate(zip(hands, views)):
        if hsz[k] is None:
            continue
        for c in grasp_candidates(h, p, hv, a, b, hsz[k], views, k):
            marks.append((max(t[c.i_start] - g, g - t[min(c.i_end, b) - 1], 0.0), 0, c))
        i = int(np.clip(np.searchsorted(t, g), a, b - 1))
        L = _grasp_point([(p, hv)], t, g)
        free = _free_view(views, a, i, L, hsz[k], t) if L is not None else None
        if free is not None:
            marks.append((0.1, 1, Candidate(i, i + 1, L, free, hand=k)))
    for c in place_candidates(dets, views, a, b, hs_max, t, size_hs=size_hs):
        marks.append((max(t[c.i_start] - g, g - t[min(c.i_end, b - 1)], 0.0), 2, c))
    marks.sort(key=lambda m: m[:2])
    before = lambda d, c: d <= GRASP_NEAR and t[c.i_prompt] <= g + 0.3  # noqa: E731
    if until is not None:
        return [c for d, _, c in marks if not before(d, c) and g < t[c.i_start] < until]
    return [c for d, _, c in marks if before(d, c)]


def start_of_late(got: Carry, views, t: np.ndarray, g: float) -> None:
    """Ausgangsort eines Gegenstands, der erst nach dem gelernten Greifen g markiert wurde: Lag er dort still, ist es sein Platz.
    Sonst war er schon unterwegs – dann zeigt die Hand zur Zeit g, wo er herkam. Die gelernte Zeit bleibt in jedem Fall."""
    ok = np.isfinite(got.boxes).all(1) & (got.t_track <= got.t_track[0] + LATE_REST)
    c = got.boxes[ok, :2] + got.boxes[ok, 2:] / 2
    if len(c) and np.max(np.linalg.norm(c - c[0], axis=1)) < STILL_NET * got.size:
        return
    p = _grasp_point(views, t, g, got.hand)
    if p is not None:
        got.box_before = np.r_[p - got.box_before[2:] / 2, got.box_before[2:]]


class Reversed:
    """Der Clip rückwärts: gleiche Bilder, Zeit T − t. Ablegen wird zu Greifen – dieselben Verfahren finden das Objekt vom Ende her."""

    def __init__(self, hands, dets):
        t, n = hands[0].t, len(hands[0])
        self.n, self.T = n, float(t[0] + t[-1])
        rev = lambda x: None if x is None else x[::-1].copy()  # noqa: E731
        self.hands = [replace(h, t=self.T - rev(t), **{k: rev(getattr(h, k)) for k in (
            "frame_idx", "valid", "image_lm", "world_lm", "score", "alt_valid", "alt_image_lm", "alt_world_lm", "alt_score")}) for h in hands]
        self.views = [hand_points(h) for h in self.hands]
        self.dets = None if dets is None else replace(dets, t=self.T - rev(dets.t), frame=len(dets.t) - 1 - rev(dets.frame), **{
            k: rev(getattr(dets, k)) for k in ("box", "center", "score", "label", "hist")})

    def carry(self, c: Carry, g: float | None, r: float) -> Carry:
        """Rückwärts gefundene Tragephase in die wirkliche Zeitrichtung übersetzen."""
        flip = lambda x: None if x is None else self.T - x  # noqa: E731
        return replace(c, t_grasp=g, t_release=r, t_onset=flip(c.t_stop) if c.t_stop is not None else float(self.T - c.t_track[-1]),
                       t_stop=min(flip(c.t_onset), r), box_before=c.box_after, box_after=c.box_before, crop_before=c.crop_after,
                       crop_after=c.crop_before, t_track=flip(c.t_track[::-1]), boxes=c.boxes[::-1], near_hand=c.near_hand[::-1],
                       prompt=(flip(c.prompt[0]), *c.prompt[1:]))  # fmt: skip


def _follow(video, hands, views, seg, c: Candidate, a: int, b: int, hs: float, shot: int, hs_obj: float, dets) -> Carry | None:
    """Markierung verfolgen; bleibt die Maske an ihrem Platz, die übrigen Maskenvorschläge an derselben Stelle versuchen."""
    for _ in range(1 + MASK_TRIES):
        n = len(c.rejected or [])
        got = follow_candidate(video, hands, views, seg, c, a, b, hs, shot, STRIDE, hs_obj, dets)
        if got is not None or len(c.rejected or []) == n:
            return got
    return None


def follow_back(video, back: Reversed, seg, shot: int, a: int, b: int, g: float | None, r: float, hsz, hs: float, size_hs,
                verbose=False, still=False) -> Carry | None:  # fmt: skip
    """Objekt vom freien Blick nach dem Ablegen (r) bis zum Greifen (g; None = bis zum Schnitt) zurückverfolgen. still: auch ein
    Gegenstand, der seit dem Schnitt schon am Ziel ist – die Hand hat ihn dort losgelassen."""
    a2, b2 = back.n - b, back.n - a
    t = back.hands[0].t
    for c in grasp_marks(back.hands, back.views, back.dets, a2, b2, back.T - r, hsz, size_hs):
        c.span, c.may_stay, c.still_ok = (back.T - r, None if g is None else back.T - g), g is None, still
        got = _follow(video, back.hands, back.views, seg, c, a2, b2, hsz[c.hand] or hs, shot, hs, back.dets)
        if verbose == 2:
            print(f"    Markierung {back.T - t[c.i_prompt]:.2f} s rückwärts{' (ruht)' if still else ''} bei "
                  f"{np.round(c.point).astype(int).tolist()}: {c.why or 'Objekt'}")
        if got is not None:
            return back.carry(got, g, r)
    return None


def carry_from_hand(hands, views, shot: int, a: int, b: int, g: float | None, r: float | None, size: float, hand: int | None) -> Carry | None:
    """Notlösung ohne Maske: Das Objekt ist dort, wo die Hand greift. Für den Ort genügt das, das Aussehen bleibt unbekannt."""
    t = hands[0].t
    t0, t1 = float(t[a]) if g is None else g, float(t[b - 1]) if r is None else r
    js = np.arange(a, b)[(t[a:b] >= t0) & (t[a:b] <= t1)][::STRIDE]
    if hand is None or not len(js) or not views[hand][1][js].any():  # die Hand, die in dieser Zeit am weitesten kommt
        way = []
        for p, hv in views:
            q = p[js[hv[js]]][:, PALM].mean(1) if len(js) and hv[js].any() else np.zeros((0, 2))
            way.append(float(np.max(np.linalg.norm(q - q[0], axis=1))) if len(q) > 2 else -1.0)
        hand = int(np.argmax(way))
        if way[hand] < 0:
            return None
    p, hv = views[hand]
    c = np.where(hv[js, None], 0.5 * (p[js, THUMB_TIP] + p[js, INDEX_TIP]), np.nan)
    boxes = np.column_stack([c - size / 2, np.full((len(js), 2), size)])
    boxes[~hv[js]] = np.nan

    def box_at(tm):
        q = _grasp_point(views, t, tm, hand)
        ok = np.flatnonzero(hv[js])
        q = q if q is not None else c[ok[np.argmin(np.abs(t[js][ok] - tm))]]
        return np.r_[q - size / 2, size, size]

    return Carry(shot, g, r, t0, r, box_at(g) if g is not None else None, box_at(r) if r is not None else None, float(size),
                 float(np.nanmax(np.linalg.norm(c - c[np.flatnonzero(hv[js])[0]], axis=1))) / size, 0.0, t[js], boxes, None, None,
                 None, hand, np.where(hv[js], hand, -1))  # fmt: skip


def carries_from_steps(video, hand, ranges, steps, seg, dets=None, ignore=None, verbose=True) -> list[Carry]:
    """Tragephasen zu den Schritten [(Greifen, Ablegen) in s], je Einstellung eine. ignore: übersprungene Einstellungen (replay.py)."""
    hands = [hand] + ([hand.swapped(0, len(hand))] if hand.alt_valid is not None and hand.alt_valid.any() else [])
    views = [hand_points(h) for h in hands]
    t = hand.t
    back = None  # der Clip rückwärts (erst bei Bedarf)
    out: list[Carry] = []
    for n, step in enumerate(steps):
        done: list[Carry] = []
        for si, g, r in pieces(step, ranges, t, set(ignore or ())):
            a, b = ranges[si]
            hsz = [_shot_hand_scale(p[a:b], h.valid[a:b], h.world_lm[a:b]) if h.valid[a:b].sum() >= 3 else None
                   for h, (p, _) in zip(hands, views)]  # fmt: skip
            hs = max([x for x in hsz if x], default=None)
            if hs is None:
                continue  # keine Hand in dieser Einstellung: ohne sie ist kein Ort bestimmbar
            size_hs = _shot_hand_extent(hands, views, a, b)
            prev = done[-1] if done else None
            if g is None and prev is None:
                g = float(t[a])  # das Stück mit dem Greifen fehlt: genau am Schnitt gegriffen
            before, held = _marks(hands, views, dets, prev, a, b, g, hsz, hs, size_hs)
            late = grasp_marks(hands, views, dets, a, b, g, hsz, size_hs, until=r if r is not None else float(t[b - 1])) if g is not None else []
            got, how = None, "verfolgt"
            rest = next((k for k, c in enumerate(held) if c.still_ok), len(held))
            for c in [*before, "zurück", *held[:rest], *(["zurück, ruht"] if g is None else []), *held[rest:], *late]:
                if isinstance(c, str):  # vor den Markierungen am Objekt in der Hand: rückwärts vom Ablegen her
                    if r is None:
                        continue
                    back = back or Reversed(hands, dets)
                    got = follow_back(video, back, seg, si, a, b, g, r, hsz, hs, size_hs, verbose, "ruht" in c)
                    if got is not None and (prev is None or not _off_object(dets, prev, got, a, b, hs, size_hs)):
                        how = "rückwärts verfolgt"
                        break
                    got = None
                    continue
                c.span = (g if g is not None else float(t[a]), r)
                got = _follow(video, hands, views, seg, c, a, b, hsz[c.hand] or hs, si, hs, dets)
                if got is not None and prev is not None and _off_object(dets, prev, got, a, b, hs, size_hs):
                    got, c.why = None, "nicht das getragene Objekt (Erkennung bewegt sich anderswo)"
                if verbose == 2:
                    print(f"    Markierung {t[c.i_prompt]:.2f} s bei {np.round(c.point).astype(int).tolist()}"
                          f"{' (gehalten)' if c.held else ''}: {c.why or 'Objekt'}")
                if got is not None:
                    if any(c is x for x in late):
                        start_of_late(got, views, t, g)
                        how = "verfolgt, erst nach dem Greifen markiert"
                    break
            if got is None:
                size = float(np.median([c.size for c in done])) if done and prev.shot == si else 0.8 * hs
                got, how = carry_from_hand(hands, views, si, a, b, g, r, size, prev.hand if prev else None), "nur über die Hand"
            if got is None:
                continue
            if g is not None and got.t_grasp is None:  # am Schnitt gegriffen: erste Maske = Ausgangsort
                got.t_grasp = g
                ok = np.isfinite(got.boxes).all(1)
                got.box_before = got.boxes[int(np.argmax(ok))].copy()
            done.append(got)
            if verbose:
                tg = "Schnitt" if got.t_grasp is None else f"{got.t_grasp:5.2f}"
                tr = "Schnitt" if got.t_release is None else f"{got.t_release:5.2f}"
                print(f"  Schritt {n + 1}, Einstellung {si + 1}: greifen {tg} s, ablegen {tr} s – {how}")
        if not done:
            print(f"  Schritt {n + 1} ({step[0]:.1f}–{step[1]:.1f} s): weder Hand noch Objekt zu sehen – entfällt")
            continue
        if done[-1].t_release is None:  # nach dem letzten Stück nichts mehr zu sehen: am Schnitt abgelegt
            last = done[-1]
            last.t_release = last.t_stop = float(t[ranges[last.shot][1] - 1])
            ok = np.isfinite(last.boxes).all(1)
            last.box_after = last.boxes[np.flatnonzero(ok)[-1]].copy() if ok.any() else last.box_before
        out += done
    return out


def _marks(hands, views, dets, prev: Carry | None, a: int, b: int, g: float | None, hsz, hs, size_hs) -> tuple[list, list]:
    """Markierungen je Stück: (vor dem Greifen in dieser Einstellung, schon in der Hand nach einem Schnitt). In der Hand: an den
    Händen, dann über die Objekterkennung (erst Masken, die sich bewegen, dann auch schon ruhende)."""
    t = hands[0].t
    held = []
    if g is None or g - t[a] < MIN_PIECE:
        for k, (p, hv) in enumerate(views):
            j = next((j for j in range(a, b) if hands[k].valid[j]), None)
            if hsz[k] is not None and j is not None and t[j] - t[a] < 2.0:
                held.append(Candidate(j, j, 0.5 * (p[j, THUMB_TIP] + p[j, INDEX_TIP]), j, held=True, hand=k))
        held.sort(key=lambda c: prev is not None and c.hand != prev.hand)
    if g is not None:
        return grasp_marks(hands, views, dets, a, b, g, hsz, size_hs), held
    by_obj = object_continuations(dets, prev, a, b, hs, size_hs, hand=prev.hand)
    still = [Candidate(**{**vars(c), "still_ok": True, "why": ""}) for c in by_obj[:1]]
    return [], held + by_obj + still
