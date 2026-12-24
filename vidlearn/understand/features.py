"""A2/A4: Merkmale je Bild (10 Hz) für das Verstehens-Netz und schwache Labels.

Eingaben liegen *vor* der Regelschicht: Handspur nach `choose_interacting_hand` (Haupthand je Einstellung + andere
Hand), Objekt-Spuren aus den YOLOE-Erkennungen (tracklets.py), Einstellungsgrenzen, DINOv2-Einbettung je Spur.
Je Bild: Merkmale beider Hände (H) und bis zu K Objekt-Plätze (O) mit den Spuren nächst der Hand (ids = Spurnummer).
Labels (nur fürs Training): "Hand hält" aus den annotierten Zeiten; "Objekt der Handlung" je Platz aus den
Tragephasen der Regel-Pipeline, soweit sie zur Annotation passen (Lehrer), sonst unbekannt (−1)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from vidlearn.understand.tracklets import Tracklet, build_tracklets

FEATURE_VERSION = 1
HZ = 10.0
K = 8  # Objekt-Plätze je Bild
TIPS = [4, 8, 12, 16, 20]
PALM = [0, 5, 9, 13, 17]
HAND_NAMES = ["valid", "v0.1", "v0.3", "v1.0", "aperture", "curl0", "curl1", "curl2", "curl3", "curl4", "size", "x", "y",
              "border"]  # fmt: skip
OBJ_NAMES = ["present", "observed", "dx", "dy", "d_grasp", "d_hull", "w", "h", "score", "move0.3", "move1.0",
             "co_move", "d_alt", "age", "left", "disp_start"]  # fmt: skip
CTX_NAMES = ["hand_dist", "since_cut", "until_cut", "cut", "n_obj"]
TEACHER_TOL = 1.5  # Regel-Tragephase gilt als Lehrer, wenn Greifen und Ablegen so nah an der Annotation liegen [s]
SRC_WINDOW = (-2.0, 1.0)  # "Objekt der Handlung": Ausgangsspur um das Greifen …
DST_WINDOW = (-1.0, 2.0)  # … und Zielspur um das Ablegen [s]


def hand_size_px(hand) -> float:
    px = hand.image_lm[..., :2] * [hand.width, hand.height]
    ok = hand.valid.astype(bool)
    return float(np.median(np.linalg.norm(px[ok, 9] - px[ok, 0], axis=1))) if ok.any() else 100.0


def _interp(t, v, ok):
    out = np.full(v.shape, np.nan)
    if ok.sum() >= 2:
        for j in range(v.shape[1]):
            out[:, j] = np.interp(t, t[ok], v[ok, j])
    return out


def _hand_block(t, img, world, ok, W, H, hs):
    px = img[..., :2] * [W, H]
    palm = px[:, PALM].mean(1)
    pal_i = _interp(t, palm, ok)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30
    cols = [ok.astype(float)]
    for w in (0.1, 0.3, 1.0):
        k = max(1, int(round(w / dt)))
        d = np.full(len(t), np.nan)
        d[k:] = np.linalg.norm(pal_i[k:] - pal_i[:-k], axis=1) / hs / (k * dt)
        cols.append(d)
    cols.append(np.where(ok, np.linalg.norm(world[:, 4] - world[:, 8], axis=1), np.nan))
    for tp in TIPS:
        cols.append(np.where(ok, np.linalg.norm(world[:, tp] - world[:, 0], axis=1), np.nan))
    cols.append(np.where(ok, np.linalg.norm(px[:, 9] - px[:, 0], axis=1) / hs, np.nan))
    cols.append(np.where(ok, palm[:, 0] / W, np.nan))
    cols.append(np.where(ok, palm[:, 1] / H, np.nan))
    border = (img[..., 0].min(1) < 0.02) | (img[..., 0].max(1) > 0.98) | (img[..., 1].min(1) < 0.02) | (img[..., 1].max(1) > 0.98)
    cols.append(np.where(ok, border, np.nan).astype(float))
    grasp = 0.5 * (px[:, 4] + px[:, 8])
    return np.stack(cols, 1), px, palm, grasp


def _hull_dist(pts: np.ndarray, L) -> float:
    import cv2

    hull = cv2.convexHull(np.asarray(pts[:, :2], np.float32))
    return max(0.0, -float(cv2.pointPolygonTest(hull, (float(L[0]), float(L[1])), True)))


def _edge_dist(p: np.ndarray, box: np.ndarray) -> float:
    dx = max(0.0, box[0] - p[0], p[0] - (box[0] + box[2]))
    dy = max(0.0, box[1] - p[1], p[1] - (box[1] + box[3]))
    return float(np.hypot(dx, dy))


def time_grid(t: np.ndarray, ranges: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """10-Hz-Raster je Einstellung: (Bild der Handspur, Einstellung, Schnitt-Merkmale: Zeit seit / bis zum Schnitt, Schnitt)."""
    grid, shot_of = [], []
    for si, (a, b) in enumerate(ranges):
        tg = np.arange(t[a], t[b - 1] + 1e-6, 1 / HZ)
        f = np.clip(np.searchsorted(t, tg), a, b - 1)
        f0 = np.clip(f - 1, a, b - 1)
        f = np.where(np.abs(t[f0] - tg) < np.abs(t[f] - tg), f0, f)
        grid += list(f); shot_of += [si] * len(f)  # fmt: skip
    fr, shot_of = np.array(grid, int), np.array(shot_of, int)
    since, until, cut = np.zeros(len(fr)), np.zeros(len(fr)), np.zeros(len(fr))
    for si, (a, b) in enumerate(ranges):
        m = shot_of == si
        if m.any():
            since[m] = t[fr[m]] - t[a]; until[m] = t[b - 1] - t[fr[m]]; cut[np.flatnonzero(m)[0]] = 1  # fmt: skip
    return fr, shot_of, np.stack([np.minimum(since, 3), np.minimum(until, 3), cut], 1)


def clip_features(hand, dets, ranges: list[tuple[int, int]]) -> dict:
    """Merkmale eines Clips auf einem 10-Hz-Raster je Einstellung. hand = Handspur nach choose_interacting_hand."""
    t = hand.t
    W, H = hand.width, hand.height
    hs = hand_size_px(hand)
    okm = hand.valid.astype(bool)
    oka = hand.alt_valid.astype(bool) & np.isfinite(hand.alt_image_lm[:, 0, 0]) & (hand.alt_image_lm[:, 0, 0] != 0)
    Hm, pxm, palm, grasp = _hand_block(t, hand.image_lm, hand.world_lm, okm, W, H, hs)
    Ha, pxa, palm_a, _ = _hand_block(t, hand.alt_image_lm, hand.alt_world_lm, oka, W, H, hs)
    tracks = build_tracklets(t, dets, ranges, hs)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30
    gap = max(1, int(round(1.0 / dt)))
    k3, k10 = max(1, int(round(0.3 / dt))), max(1, int(round(1.0 / dt)))
    fr, shot_of, cuts = time_grid(t, ranges)
    T = len(fr)
    O = np.zeros((T, K, len(OBJ_NAMES)), np.float32)
    ids = np.full((T, K), -1, int)
    by_shot = {}
    for i, tr in enumerate(tracks):
        by_shot.setdefault(tr.shot, []).append(i)
    last_g = None
    for n, f in enumerate(fr):
        g = grasp[f] if okm[f] else last_g
        if okm[f]:
            last_g = grasp[f]
        cand = []
        for i in by_shot.get(int(shot_of[n]), []):
            tr = tracks[i]
            if f < tr.frames[0] or f > tr.frames[-1]:
                continue
            box = tr.box_at(f, gap)
            if box is None:
                continue
            c = box[:2] + box[2:] / 2
            dist = _edge_dist(g, box) if g is not None else 1e9
            cand.append((dist, i, box, c))
        cand.sort(key=lambda x: x[0])
        for s, (dist, i, box, c) in enumerate(cand[:K]):
            tr = tracks[i]
            ids[n, s] = i
            row = O[n, s]
            row[0] = 1
            jj = int(np.searchsorted(tr.frames, f))
            row[1] = float(jj < len(tr.frames) and tr.frames[jj] == f)
            if g is not None:
                row[2:4] = (c - g) / hs
                row[4] = min(dist / hs, 5.0)
            row[5] = min(_hull_dist(pxm[f], c) / hs, 5.0) if okm[f] else 5.0
            row[6:8] = box[2:] / hs
            j = int(np.argmin(np.abs(tr.frames - f)))
            row[8] = tr.scores[j]
            for col, kk in ((9, k3), (10, k10)):
                b0 = tr.box_at(max(int(tr.frames[0]), f - kk), gap)
                if b0 is not None:
                    row[col] = min(np.linalg.norm(c - (b0[:2] + b0[2:] / 2)) / hs, 5.0)
            b0 = tr.box_at(max(int(tr.frames[0]), f - k3), gap)
            if b0 is not None and okm[f] and okm[max(0, f - k3)]:
                bd = c - (b0[:2] + b0[2:] / 2)
                pd = palm[f] - palm[max(0, f - k3)]
                row[11] = float(np.dot(bd, pd) / (np.linalg.norm(bd) * np.linalg.norm(pd) + (0.05 * hs) ** 2))
            row[12] = min(_hull_dist(pxa[f], c) / hs, 5.0) if oka[f] else 5.0
            row[13] = min((t[f] - t[tr.frames[0]]), 3.0)
            row[14] = min((t[tr.frames[-1]] - t[f]), 3.0)
            c0 = tr.boxes[0][:2] + tr.boxes[0][2:] / 2
            row[15] = min(np.linalg.norm(c - c0) / hs, 5.0)
    Hfeat = np.concatenate([Hm[fr], Ha[fr]], 1)
    hd = np.where(okm[fr] & oka[fr], np.linalg.norm(palm[fr] - palm_a[fr], axis=1) / hs, np.nan)
    C = np.column_stack([hd, cuts, (ids >= 0).sum(1)])
    return dict(t=t[fr], frames=fr, shot=shot_of, H=Hfeat.astype(np.float32), C=C.astype(np.float32), O=O, ids=ids,
                tracks=tracks, hand_size=hs, ranges=np.array(ranges))  # fmt: skip


def tracklet_embeddings(video, tracks: list[Tracklet], t: np.ndarray, n_crops: int = 4) -> np.ndarray | None:
    """DINOv2-Einbettung je Spur (Mittel über bis zu n_crops erkannte Bilder, gleichmäßig verteilt); None ohne Extra."""
    from vidlearn.video.appearance import AppearanceEncoder, encoder_available
    from vidlearn.video.hands import iter_frames

    if not tracks or not encoder_available():
        return None
    want: dict[int, list[tuple[int, np.ndarray]]] = {}
    for i, tr in enumerate(tracks):
        sel = np.unique(np.linspace(0, len(tr.frames) - 1, min(n_crops, len(tr.frames))).round().astype(int))
        for j in sel:
            want.setdefault(int(tr.frames[j]), []).append((i, tr.boxes[j]))
    crops, owner = [], []
    for idx, (fi, ti, rgb) in enumerate(iter_frames(video)):
        if idx in want:
            Hh, Ww = rgb.shape[:2]
            for i, b in want[idx]:
                x0, y0 = int(max(0, b[0])), int(max(0, b[1]))
                x1, y1 = int(min(Ww, b[0] + b[2])), int(min(Hh, b[1] + b[3]))
                if x1 - x0 >= 4 and y1 - y0 >= 4:
                    crops.append(rgb[y0:y1, x0:x1].copy()); owner.append(i)  # fmt: skip
        if idx >= max(want):
            break
    if not crops:
        return None
    enc = AppearanceEncoder()
    try:
        E = np.concatenate([enc.embed(crops[s : s + 64]) for s in range(0, len(crops), 64)])
    finally:
        enc.close()
    out = np.zeros((len(tracks), E.shape[1]), np.float32)
    owner = np.array(owner)
    for i in range(len(tracks)):
        if (owner == i).any():
            e = E[owner == i].mean(0)
            out[i] = e / (np.linalg.norm(e) + 1e-9)
    return out


def labels(feat: dict, ann_steps: list[tuple[float, float]], carries: list | None) -> dict:
    """Schwache Labels: y_hold je Bild (annotierte Tragezeit), y_obj je Platz (1 = Objekt der Handlung, 0 = nicht,
    −1 = unbekannt) aus Regel-Tragephasen, die zur Annotation passen; dazu je annotiertem Schritt Ausgangs- und Zielspur
    (src/dst, −1 = unbekannt)."""
    from vidlearn.understand.tracklets import _iou

    t, ids, tracks = feat["t"], feat["ids"], feat["tracks"]
    ann_steps = [(t[0] if g is None else g, t[-1] + 0.1 if r is None else r) for g, r in ann_steps]  # offene Schritte
    y_hold = np.zeros(len(t), np.float32)
    for g, r in ann_steps:
        y_hold[(t >= g) & (t < r)] = 1
    y_obj = np.zeros(ids.shape, np.float32)
    steps = []
    for g, r in ann_steps:
        teach = None
        for c in carries or []:
            if c.t_grasp is None or c.t_release is None:
                continue
            if abs(c.t_grasp - g) <= TEACHER_TOL and abs(c.t_release - r) <= TEACHER_TOL:
                teach = c
                break
        win = (t >= g + SRC_WINDOW[0]) & (t <= r + DST_WINDOW[1])
        if teach is None:
            y_obj[win] = np.where(ids[win] >= 0, -1, 0)
            steps.append((g, r, -1, -1))
            continue

        def best(box):
            if box is None:
                return -1
            sc = [(float(_iou(box[None], tr.boxes).max()), i) for i, tr in enumerate(tracks)]
            sc = [x for x in sc if x[0] >= 0.3]
            return max(sc)[1] if sc else -1

        src, dst = best(teach.box_before), best(teach.box_after)
        steps.append((g, r, src, dst))
        # Objekt der Handlung: Ausgangsspur um das Greifen, Zielspur um das Ablegen, getragene Spur (Maskenbox) dazwischen
        tb = teach.boxes if teach.boxes is not None else np.zeros((0, 4))
        tt = teach.t_track if teach.t_track is not None else np.zeros(0)
        for n in np.flatnonzero(win):
            for s in range(ids.shape[1]):
                i = ids[n, s]
                if i < 0:
                    continue
                pos = 0.0
                if i == src and g + SRC_WINDOW[0] <= t[n] <= g + SRC_WINDOW[1]:
                    pos = 1.0
                if i == dst and r + DST_WINDOW[0] <= t[n] <= r + DST_WINDOW[1]:
                    pos = 1.0
                if g <= t[n] <= r and len(tt):
                    j = int(np.argmin(np.abs(tt - t[n])))
                    if abs(tt[j] - t[n]) < 0.15 and np.isfinite(tb[j]).all():
                        tr = tracks[i]
                        bx = tr.box_at(int(feat["frames"][n]), 1 << 30)
                        if bx is not None and float(_iou(bx[None], tb[j][None])[0, 0]) >= 0.3:
                            pos = 1.0
                y_obj[n, s] = pos
    return dict(y_hold=y_hold, y_obj=y_obj, steps=steps)


def save_features(path: Path, feat: dict, emb: np.ndarray | None, meta: dict) -> None:
    """Zwischenspeicher <name>_netz.pkl (eigene Zwischenergebnisse, pickle)."""
    import pickle

    with open(path, "wb") as f:
        pickle.dump({"feat": feat, "emb": emb, "meta": meta, "version": FEATURE_VERSION}, f)


def load_features(path: Path, meta: dict) -> tuple[dict, np.ndarray | None] | None:
    import pickle

    if not Path(path).exists():
        return None
    with open(path, "rb") as f:
        d = pickle.load(f)
    if d.get("version") != FEATURE_VERSION or d.get("meta") != meta:
        return None
    return d["feat"], d["emb"]
