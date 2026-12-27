"""Bewegung der Kamera innerhalb einer Einstellung (Schwenk, Zoom, freie Hand).

Gegenstände bewegen sich nicht von selbst – aber im Bild wandern sie alle gemeinsam, sobald die Kamera schwenkt. Ohne diese Korrektur
hält die Verfolgung eine ruhende Dose für getragen (YT23) und eine am selben Platz liegende für eine neue. Geschätzt wird je
Einstellung alle 0,2 s die Ähnlichkeitsabbildung (Verschiebung, Drehung, Zoom) des Hintergrunds auf ein Bezugsbild: ORB-Merkmale
außerhalb der Hände, RANSAC (der Hintergrund stellt die Mehrheit). Erklärt "die Kamera steht" fast ebenso viele Merkmale, gilt das.
Eine Einstellung, in der sich nichts Nennenswertes bewegt, bekommt exakt die Einheitsabbildung – dort ändert sich nirgends etwas."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

VERSION = 1
STEP = 0.2  # Abstand der ausgewerteten Bilder [s]
WIDTH = 480  # Arbeitsbreite [px]
REPROJ = 2.5  # so genau muss ein Merkmal zur Abbildung passen [px bei WIDTH]
MIN_INLIERS = 25  # weniger passende Merkmale: keine Aussage, letzte Abbildung gilt weiter
MIN_FIELDS = 12  # so viele Bildfelder (1/12 der Breite) müssen die passenden Merkmale mindestens belegen
STILL_SHARE = 0.8  # erklärt "Kamera steht" mindestens so viel wie die beste Abbildung, steht sie
KEY_SHIFT = 0.15  # ab dieser Verschiebung gegen das Bezugsbild wird ein neues genommen (Anteil der Bildbreite)
TEXTURE = 6.0  # Bildfelder mit weniger Struktur (Streuung der Helligkeit) sagen nichts über eine Bewegung
MOVING = 0.02  # Einstellungen mit weniger Bewegung (größte Verschiebung der Bildecken / Bildbreite) gelten als ruhend


def _h(M: np.ndarray) -> np.ndarray:
    return np.vstack([M, [0.0, 0.0, 1.0]])


def similarity(pa: np.ndarray, pb: np.ndarray) -> tuple[np.ndarray | None, int]:
    """Abbildung (3×3) der Punkte pa auf pb und Zahl der passenden Punkte; Einheitsabbildung, wenn "steht" fast ebenso gut passt."""
    import cv2

    still = int((np.linalg.norm(pa - pb, axis=1) < REPROJ).sum())
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=REPROJ, maxIters=3000, confidence=0.999)
    n = int(inl.sum()) if M is not None and inl is not None else 0
    if still >= max(STILL_SHARE * n, MIN_INLIERS):
        return np.eye(3), still
    if n >= MIN_INLIERS:  # ein bewegter Gegenstand allein ist nicht der Hintergrund (Video_18: alle Merkmale auf dem Würfel)
        q = pa[inl.ravel().astype(bool)] // (WIDTH / 12)
        n = n if len(np.unique(q, axis=0)) >= MIN_FIELDS else 0
    if n < MIN_INLIERS or not 0.5 < np.hypot(M[0, 0], M[1, 0]) < 2.0:
        return None, n
    return _h(M), n


@dataclass
class CameraMotion:
    """M[i]: Abbildung der Bildpunkte von Bild i (Handspur) in das erste Bild seiner Einstellung; moving: je Einstellung."""

    M: np.ndarray  # (n, 3, 3)
    ranges: list[tuple[int, int]]
    moving: list[bool]
    shift: list[float]  # größte Verschiebung je Einstellung / Bildbreite

    def any(self) -> bool:
        return any(self.moving)

    def points(self, p: np.ndarray, i, j=None) -> np.ndarray:
        """Punkte (..., 2) aus Bild i in die Koordinaten von Bild j derselben Einstellung (None: erstes Bild). i: Zahl oder je Punkt."""
        T = self.M[i] if j is None else np.linalg.inv(self.M[j]) @ self.M[i]
        p = np.asarray(p, float)
        return np.einsum("...ab,...b->...a", T[..., :2, :2], p) + T[..., :2, 2]

    def back(self, b: np.ndarray, j) -> np.ndarray:
        """Boxen aus den Koordinaten des ersten Bildes in Bild j."""
        T = np.linalg.inv(self.M[j])
        s = np.hypot(T[..., 0, 0], T[..., 1, 0])[..., None]
        b = np.asarray(b, float)
        c = np.einsum("...ab,...b->...a", T[..., :2, :2], b[..., :2] + b[..., 2:] / 2) + T[..., :2, 2]
        return np.concatenate([c - b[..., 2:] * s / 2, b[..., 2:] * s], axis=-1)

    def split(self, ranges) -> "CameraMotion":
        """Dieselbe Bewegung für feiner geteilte Einstellungen (Wiederholungen, replay.py)."""
        own = [next(k for k, (a, b) in enumerate(self.ranges) if a <= r[0] < b) for r in ranges]
        return CameraMotion(self.M, [tuple(r) for r in ranges], [self.moving[k] for k in own], [self.shift[k] for k in own])

    def reversed(self) -> "CameraMotion":
        """Für den rückwärts angesehenen Clip (step_carries.Reversed)."""
        n = len(self.M)
        return CameraMotion(self.M[::-1].copy(), [(n - b, n - a) for a, b in self.ranges], self.moving, self.shift)

    def boxes(self, b: np.ndarray, i, j=None) -> np.ndarray:
        """Boxen (..., 4; x, y, w, h) ebenso: Mitte abgebildet, Größe mit dem Zoom."""
        b = np.asarray(b, float)
        T = self.M[i] if j is None else np.linalg.inv(self.M[j]) @ self.M[i]
        s = np.hypot(T[..., 0, 0], T[..., 1, 0])[..., None]
        c = self.points(b[..., :2] + b[..., 2:] / 2, i, j)
        return np.concatenate([c - b[..., 2:] * s / 2, b[..., 2:] * s], axis=-1)


def confirmed(ref: np.ndarray, img: np.ndarray, T: np.ndarray, mask: np.ndarray) -> bool:
    """Gegenprobe am Bild: Passt img, mit T auf ref gelegt, in der Mehrheit der strukturierten Bildfelder klar besser als unverschoben?
    Füllen Hand und Arm das Bild, bestimmen sie sonst die Abbildung, obwohl der Tisch ringsum ruht (Video_1 bis 5)."""
    import cv2

    h, w = ref.shape
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 1.0).astype(np.float32)  # noqa: E731
    a, b = blur(ref), blur(img)
    warp = lambda x: cv2.warpAffine(x, T[:2], (w, h))  # noqa: E731
    ok = (warp(np.full((h, w), 255, np.uint8)) > 250) & (warp(mask) > 250) & (mask > 250)
    b2 = warp(b)
    better = worse = 0
    for y in np.array_split(np.arange(h), 9):
        for x in np.array_split(np.arange(w), 12):
            sl = np.s_[y[0] : y[-1] + 1, x[0] : x[-1] + 1]
            o = ok[sl]
            if o.mean() < 0.6 or a[sl][o].std() < TEXTURE:
                continue
            e0, e1 = np.abs(a[sl] - b[sl])[o].mean(), np.abs(a[sl] - b2[sl])[o].mean()
            better += e1 < 0.7 * e0
            worse += e0 < 0.7 * e1 or e0 < 2.0  # (unverschoben schon gleich: Dieser Teil des Bildes ruht)
    return better >= 6 and better > 2 * worse


def still(n: int, ranges) -> CameraMotion:
    return CameraMotion(np.tile(np.eye(3), (n, 1, 1)), [tuple(r) for r in ranges], [False] * len(ranges), [0.0] * len(ranges))


def estimate(video, hand, ranges) -> CameraMotion:
    """Kamerabewegung je Einstellung (hand: HandTrack – Zeitachse und Hände, die ausgespart werden)."""
    import cv2

    from vidlearn.video.hands import iter_frames

    t, n = hand.t, len(hand)
    m = hand.meta
    out = still(n, ranges)
    dt = float(np.median(np.diff(t))) if n > 1 else 1.0
    every = max(int(round(STEP / dt)), 1)
    want = {i: si for si, (a, b) in enumerate(ranges) for i in {*range(a, b, every), b - 1} if b > a}
    orb = cv2.ORB_create(1500, fastThreshold=10)
    match = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    found: dict[int, dict[int, np.ndarray]] = {si: {} for si in range(len(ranges))}
    key = last = shot = None
    for i, (_, _, rgb) in enumerate(iter_frames(video, m.get("start", 0.0), m.get("end"), m.get("stride", 1))):
        if i not in want:
            continue
        si, f = want[i], WIDTH / rgb.shape[1]
        g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        mask = np.full(g.shape, 255, np.uint8)
        for lm, ok in ((hand.image_lm, hand.valid), (hand.alt_image_lm, hand.alt_valid)):
            if ok is not None and ok[i]:
                p = (lm[i, :, :2] * [g.shape[1], g.shape[0]]).astype(np.int32)
                cv2.fillConvexPoly(mask, cv2.convexHull(p), 0)
        kp, ds = orb.detectAndCompute(g, cv2.erode(mask, np.ones((15, 15), np.uint8)))
        now = (np.float32([k.pt for k in kp]).reshape(-1, 2), ds, g, mask)
        if si != shot:
            shot, key, last = si, (now, np.eye(3)), (now, np.eye(3))
            found[si][i] = np.eye(3)
            continue

        def to(ref):
            if ds is None or ref[0][1] is None:
                return None
            q = match.match(ds, ref[0][1])
            if len(q) < MIN_INLIERS:
                return None
            T, _ = similarity(now[0][[x.queryIdx for x in q]], ref[0][0][[x.trainIdx for x in q]])
            if T is None or np.array_equal(T, np.eye(3)):
                return None if T is None else ref[1]
            c = np.array([[0, 0, 1], [g.shape[1], 0, 1], [0, g.shape[0], 1], [g.shape[1], g.shape[0], 1.0]]).T
            if np.linalg.norm((T @ c - c)[:2], axis=0).max() >= 2 * REPROJ and not confirmed(ref[0][2], g, T, np.minimum(mask, ref[0][3])):
                return None
            return ref[1] @ T

        T = to(key)
        if T is None:
            T = to(last)
        if T is None:
            continue
        found[si][i] = T
        last = (now, T)
        c = np.array([g.shape[1] / 2, g.shape[0] / 2, 1.0])
        if np.linalg.norm((np.linalg.inv(key[1]) @ T @ c - c)[:2]) > KEY_SHIFT * WIDTH:
            key = last
    for si, (a, b) in enumerate(ranges):
        ks = sorted(found[si])
        if len(ks) < 2:
            continue
        Ms = np.stack([found[si][k] for k in ks])
        H = WIDTH * hand.height / hand.width
        corners = np.array([[0, 0, 1], [WIDTH, 0, 1], [0, H, 1], [WIDTH, H, 1.0]]).T
        out.shift[si] = float(np.max(np.linalg.norm((Ms @ corners - corners)[:, :2], axis=1)) / WIDTH)
        if out.shift[si] < MOVING:
            continue
        out.moving[si] = True
        S = np.diag([WIDTH / hand.width, WIDTH / hand.width, 1.0])  # Vollbild → Arbeitsbreite
        Ms = np.linalg.inv(S) @ Ms @ S
        for r in range(2):
            for c in range(3):
                out.M[a:b, r, c] = np.interp(np.arange(a, b), ks, Ms[:, r, c])
    return out


def load_or_estimate(video, hand, ranges, cache: Path | None, redo: bool = False) -> CameraMotion:
    """Mit Zwischenspeicher (<name>_kamerabewegung.npz)."""
    rng = np.array(ranges, int).reshape(-1, 2)
    if cache is not None and cache.exists() and not redo:
        z = np.load(cache)
        if int(z["version"]) == VERSION and len(z["M"]) == len(hand) and np.array_equal(z["ranges"], rng):
            return CameraMotion(z["M"], [tuple(map(int, r)) for r in rng], [bool(x) for x in z["moving"]], [float(x) for x in z["shift"]])
    cam = estimate(video, hand, ranges)
    if cache is not None:
        np.savez_compressed(cache, version=VERSION, M=cam.M, ranges=rng, moving=np.array(cam.moving), shift=np.array(cam.shift))
    return cam
