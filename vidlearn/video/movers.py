"""Umzüge: jeden erkannten Gegenstand einzeln verfolgen und festhalten, wann er seinen Platz wechselt.

Werden mehrere gleiche Gegenstände schnell hintereinander umgestellt (fünf Dosen in 3,5 s, YT23/YT24), sieht das Gremium nur *ein* langes
Halten: Die Pausen dazwischen sind kürzer als eine halbe Sekunde. Die Objekterkennung sieht die Exemplare aber in jedem Bild. Hier werden ihre
Kästen zu Spuren verkettet – alle gemeinsam zugeordnet, denn auf dem alten Platz der einen Dose steht gleich darauf die nächste – und aus
jeder Spur die Bewegungen zwischen zwei Ruhelagen gelesen. Das dauert je Clip etwa eine Sekunde, ohne GPU.

Bewegt hat sich ein Kasten nur, wenn beide Kanten in dieselbe Richtung gehen (`_common`): Schiebt sich ein Arm davor, wandert eine Kante, die andere
bleibt stehen. Was alle Kästen gemeinsam tun (Wackeln der Kamera), zählt nicht. Und nichts taucht aus dem Nichts am verlassenen Platz auf: Beginnt dort
gleich danach eine neue Spur, lag der Gegenstand noch da, und die alte war auf einen anderen gesprungen (YT26: Flugzeug hinter dem Arm).

`refine_steps` nutzt nur sichere Umzüge und nur, um Schritte des Gremiums zu *teilen*: Ziehen in einem Schritt nacheinander mehrere Gegenstände um und
bleibt jeder liegen, während der nächste bewegt wird, waren es mehrere Schritte. Dabei steht auch fest, welches Exemplar wohin kam (`Move.boxes`) –
step_carries.py braucht es nicht mehr zu suchen. Ob überhaupt gegriffen wurde, entscheidet weiterhin das Gremium."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.optimize import linear_sum_assignment

from vidlearn.video.inventory import SMALL, calm_boxes, ious

VERSION = 2  # Teil des Schlüssels von <name>_carries_netz.pkl
WEAK = 0.1  # Sicherheit, ab der eine Erkennung zu einer Spur gehören darf
# Spuren von Bild zu Bild: höchstens so weit (Gegenstandsgrößen), so verschieden groß (Logarithmus), nach so langer Lücke [s]
STEP, SIZE_LOG, GAP = 0.8, 0.6, 0.4
MIN_PIECE = 0.2  # kürzere Spurstücke sind Aussetzer der Erkennung [s]
HIDDEN, LOST = 20.0, 2.5  # Stücke verketten: am selben Platz (verdeckt) bzw. an anderer Stelle höchstens nach so langer Lücke [s]
SAME_PLACE = 0.3  # selber Platz: höchstens so weit auseinander [Größen]
NEW = 1.6  # Kosten, ein Spurstück lieber als neuen Gegenstand anzusehen
FAST, SLOW = 0.8, 0.35  # eine Bewegung erreicht mindestens FAST und reicht so weit, wie sie schneller als SLOW ist [Größen/s]
JOIN = 0.35  # kürzere Halte gehören zur selben Bewegung [s]
FAR = 0.3  # kürzere Wege sind Anstoßen oder Rauschen [Größen]
# sicherer Umzug (`Move.sure`): so lange verfolgt [s], so sicher erkannt, danach mindestens so lange still [s], so weit [Größen], so oft gesehen
SURE_LIFE, SURE_SCORE, SURE_REST, SURE_FAR, SURE_SEEN = 10.0, 0.4, 0.8, 0.4, 0.5
BEFORE, AFTER = 0.1, 0.4  # gegriffen wird kurz vor der Bewegung, losgelassen im Mittel so lange nach ihrem Ende [s]
BACK = 2.0  # so bald nach der Bewegung verrät eine neue Spur am alten Platz den Irrtum [s]
PAUSE = 0.2  # so lange ist die Hand zwischen zwei Umzügen mindestens leer – ohne Pause wäre es für den Roboter ein einziger Griff [s]
NEXT_TO = 1.0  # sichere Umzüge, die so dicht an eine schnelle Serie anschließen, gehören dazu [s]


@dataclass
class Move:
    """Ein Gegenstand wechselt den Platz."""

    shot: int
    who: tuple[int, int, float, float]  # Exemplar: (Einstellung, Nummer der Spur, zuerst, zuletzt gesehen [s]); gilt in dieser Einstellung
    t0: float  # Beginn und Ende der Bewegung
    t1: float
    dist: float  # Weg [Gegenstandsgrößen], beide Kanten gemeinsam
    before: float  # so lange lag er vorher bzw. liegt er nachher still [s]
    after: float
    enters: bool  # kommt erst in Bewegung ins Bild
    seen: float  # Anteil der Bilder der Bewegung, in denen er erkannt wurde
    score: float
    life: float  # so lange wurde er insgesamt erkannt [s]
    group: int | None  # Begriffsgruppe der Objekterkennung
    box_before: np.ndarray  # Kasten vorher (im Bild bei t0) und nachher (im Bild bei t1)
    box_after: np.ndarray
    frames: np.ndarray  # Bilder (Handspur), in denen er von kurz vor bis kurz nach der Bewegung erkannt wurde …
    boxes: np.ndarray  # … und seine Kästen darin

    @property
    def sure(self) -> bool:
        return (self.life >= SURE_LIFE and self.score >= SURE_SCORE and self.after >= SURE_REST and self.dist >= SURE_FAR
                and self.seen >= SURE_SEEN and (self.before >= 0.5 or self.enters))  # fmt: skip

    @property
    def step(self) -> tuple[float, float]:
        return self.t0 - BEFORE, self.t1 + AFTER


def _common(v: np.ndarray) -> np.ndarray:
    """Gemeinsame Bewegung der Kanten (…, x0 y0 x1 y1) je Achse: die kleinere, wenn beide in dieselbe Richtung gehen, sonst 0."""
    a, b = v[..., :2], v[..., 2:]
    return np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def _runs(m: np.ndarray) -> list[tuple[int, int]]:
    i = np.flatnonzero(m)
    return [(int(x[0]), int(x[-1])) for x in np.split(i, np.flatnonzero(np.diff(i) > 1) + 1)] if len(i) else []


def _per_frame(dets, box: np.ndarray, a: int, b: int, width: int) -> list[list[int]]:
    """Je Bild die Zeilen der Erkennungen, an jeder Stelle nur die sicherste; ohne Möbel und Personen."""
    size = np.sqrt(np.prod(dets.box[:, 2:], axis=1))
    rows = np.flatnonzero((dets.frame >= a) & (dets.frame < b) & (dets.score >= WEAK) & (size < SMALL * width))
    out: list[list[int]] = [[] for _ in range(b - a)]
    for i in rows[np.lexsort((-dets.score[rows], dets.frame[rows]))]:
        keep = out[dets.frame[i] - a]
        if not keep or ious(box[keep], box[i]).max() < 0.5:
            keep.append(int(i))
    return out


def _pieces(box: np.ndarray, per: list[list[int]], dt: float) -> list[dict]:
    """Erkennungen von Bild zu Bild zu Spurstücken verbinden: {"k": Bilder, "r": Zeilen, "c": Mitten, "s": Größen}."""
    out: list[dict] = []
    live: list[dict] = []
    gap = max(int(GAP / dt), 2)
    for k, rows in enumerate(per):
        live = [p for p in live if k - p["k"][-1] <= gap]
        if not rows:
            continue
        c, s = box[rows, :2] + box[rows, 2:] / 2, np.sqrt(np.prod(box[rows, 2:], axis=1))
        used = set()
        if live:
            at = np.array([p["c"][-1] + p["v"] * min(k - p["k"][-1], 5) for p in live])
            old = np.array([p["s"][-1] for p in live])
            far = np.linalg.norm(at[:, None] - c[None], axis=2) / np.sqrt(old[:, None] * s[None])
            log = np.abs(np.log(old[:, None] / s[None]))
            cost = np.where((far > STEP) | (log > SIZE_LOG), 99.0, far + 0.7 * log)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 99:
                    p = live[i]
                    p["v"] = 0.5 * p["v"] + 0.5 * (c[j] - p["c"][-1]) / (k - p["k"][-1])
                    for name, x in (("k", k), ("r", rows[j]), ("c", c[j]), ("s", s[j])):
                        p[name].append(x)
                    used.add(j)
        for j in range(len(rows)):
            if j not in used:
                live.append({"k": [k], "r": [rows[j]], "c": [c[j]], "s": [s[j]], "v": np.zeros(2)})
                out.append(live[-1])
    return [p for p in out if len(p["k"]) * dt >= MIN_PIECE]


def _chains(dets, box: np.ndarray, per: list[list[int]], dt: float) -> list[list[dict]]:
    """Spurstücke zu Gegenständen verketten, alle auf einmal: Jedes Stück setzt höchstens eines fort."""
    P = _pieces(box, per, dt)
    if not P:
        return []
    terms, groups = dets.meta["prompts"], dets.meta["groups"]
    of = np.array([next((g for g, names in enumerate(groups) if p in names), 0) for p in terms])
    share = np.array([np.bincount(of[dets.label[p["r"]]], minlength=len(groups)) / len(p["r"]) for p in P])
    first, last = np.array([p["k"][0] for p in P]), np.array([p["k"][-1] for p in P])
    c0, c1 = np.array([np.median(p["c"][:5], axis=0) for p in P]), np.array([np.median(p["c"][-5:], axis=0) for p in P])
    s0, s1 = np.array([np.median(p["s"][:5]) for p in P]), np.array([np.median(p["s"][-5:]) for p in P])
    gap = (first[None] - last[:, None]) * dt
    far = np.linalg.norm(c1[:, None] - c0[None], axis=2) / np.sqrt(s1[:, None] * s0[None])
    log = np.abs(np.log(s1[:, None] / s0[None]))
    other = 0.5 * np.abs(share[:, None] - share[None]).sum(2)  # heißt anders
    stay = 0.02 * np.minimum(gap, 5) + far + 0.5 * log + 0.2 * other
    move = 0.35 + 0.35 * gap + 0.1 * far + 0.7 * log + 0.5 * other
    cost = np.where((far < SAME_PLACE) & (gap < HIDDEN), stay, np.where((gap < LOST) & (far < np.maximum(5 * gap, 1) + 0.3) & (far < 8), move, 99.0))
    cost[(gap <= -0.15) | (log > 0.7) | np.eye(len(P), dtype=bool)] = 99.0
    follows = {int(i): int(j) for i, j in zip(*linear_sum_assignment(np.hstack([cost, np.full_like(cost, NEW)]))) if j < len(P) and cost[i, j] < 99}
    out = []
    for i in sorted(set(range(len(P))) - set(follows.values()), key=lambda i: first[i]):
        chain = [P[i]]
        while i in follows:
            i = follows[i]
            chain.append(P[i])
        out.append(chain)
    return out


def moves(dets, ranges, width: int) -> list[Move]:
    """Alle Bewegungen aller erkannten Gegenstände, zeitlich geordnet (auch unsichere; `Move.sure`)."""
    if dets is None or not len(dets.box):
        return []
    box, dt = calm_boxes(dets), float(np.median(np.diff(dets.t))) if len(dets.t) > 1 else 1 / 30
    of = {p: g for g, names in reversed(list(enumerate(dets.meta["groups"]))) for p in names}
    h, w, out = max(int(0.1 / dt), 1), max(int(0.12 / dt) | 1, 3), []
    for si, (a, b) in enumerate(ranges):
        things = []
        for chain in _chains(dets, box, _per_frame(dets, box, a, b, width), dt):
            k, u = np.unique(np.concatenate([p["k"] for p in chain]), return_index=True)
            rows = np.concatenate([p["r"] for p in chain])[u].astype(int)
            if len(k) * dt < 0.5:
                continue
            edges, f = np.c_[box[rows, :2], box[rows, :2] + box[rows, 2:]], np.arange(k[0], k[-1] + 1)
            e = np.stack([np.interp(f, k, edges[:, i]) for i in range(4)], axis=1)
            e = uniform_filter1d(median_filter(e, size=(w, 1), mode="nearest"), w, axis=0, mode="nearest")
            things.append((k, rows, e, float(np.median(np.sqrt(np.prod(box[rows, 2:], axis=1))))))
        speed = np.full((len(things), b - a, 4), np.nan)  # der Kanten [Pixel/s]
        for i, (k, _, e, _) in enumerate(things):
            n = np.arange(len(e))
            lo, hi = np.maximum(n - h, 0), np.minimum(n + h, len(e) - 1)
            speed[i, k[0] : k[-1] + 1] = (e[hi] - e[lo]) / np.maximum(hi - lo, 1)[:, None] / dt
        shake, some = np.zeros((b - a, 4)), (~np.isnan(speed[:, :, 0])).sum(0) >= 3
        if some.any():  # was mindestens drei Gegenstände gemeinsam tun, tut die Kamera
            m = np.nanmedian(speed[:, some], axis=0)
            shake[some] = np.tile((m[:, :2] + m[:, 2:]) / 2, 2)
        for i, (k, rows, e, size) in enumerate(things):
            v = speed[i, k[0] : k[-1] + 1] - shake[k[0] : k[-1] + 1]
            fast, way, n = np.linalg.norm(_common(v), axis=1) / size, np.cumsum(v * dt, axis=0), len(v)
            seen = np.zeros(n, bool)
            seen[k - k[0]] = True
            parts: list[tuple[int, int]] = []
            for x, y in _runs(fast > SLOW):
                if fast[x : y + 1].max() <= FAST:
                    continue
                if parts and (x - parts[-1][1]) * dt < JOIN:
                    parts[-1] = (parts[-1][0], y)
                else:
                    parts.append((x, y))
            for j, (x, y) in enumerate(parts):
                dist = float(np.linalg.norm(_common(way[y] - way[max(x - 1, 0)])) / size)
                if dist < FAR:
                    continue
                rest = int(0.5 / dt)
                at = [np.flatnonzero((k - k[0] >= max(x - rest, 0)) & (k - k[0] <= x)), np.flatnonzero((k - k[0] >= y) & (k - k[0] <= y + rest))]
                if not (len(at[0]) and len(at[1])):
                    continue
                part = (k - k[0] >= x - rest) & (k - k[0] <= y + rest)
                ends = [np.median(dets.box[rows[q]], axis=0) for q in at]
                if _still_there(things, i, box, np.median(box[rows[at[0]]], axis=0), k[0] + x, k[0] + y, dt):
                    continue
                out.append(Move(
                    si, (si, i, float(dets.t[a + k[0]]), float(dets.t[a + k[-1]])), float(dets.t[a + k[0] + x]), float(dets.t[a + k[0] + y]), dist,
                    (x - (parts[j - 1][1] if j else 0)) * dt, ((parts[j + 1][0] if j + 1 < len(parts) else n) - y) * dt, x * dt < 0.2,
                    float(seen[x : y + 1].mean()), float(np.median(dets.score[rows])), len(k) * dt,
                    of.get(dets.meta["prompts"][int(np.bincount(dets.label[rows]).argmax())]), *ends, a + k[part], dets.box[rows[part]].copy()))  # fmt: skip
    return sorted(out, key=lambda m: m.t0)


def _still_there(things: list[tuple], i: int, box: np.ndarray, left: np.ndarray, x: int, y: int, dt: float) -> bool:
    """Beginnt zwischen den Bildern x und y (oder kurz danach) am verlassenen Platz `left` eine neue Spur, ohne dass dort ein schon bekannter
    Gegenstand ankommt? Dann lag der Gegenstand i noch da."""
    for j, (k, rows, _, _) in enumerate(things):
        if j == i or not x < k[0] <= y + BACK / dt or ious(box[rows[:5]], left).max() <= 0.5:
            continue
        known = (q for m, q in enumerate(things) if m not in (i, j) and q[0][0] <= x)
        if not any(len(n := np.flatnonzero(np.abs(o - k[0]) * dt < 0.4)) and ious(box[r[n]], left).max() > 0.2 for o, r, _, _ in known):
            return True
    return False


def _overlap(a, b) -> float:
    return min(a[1], b[1]) - max(a[0], b[0])


def refine_steps(steps: list[dict], found: list[Move]) -> tuple[list[dict], list[int | None]]:
    """Schritte teilen, in denen nacheinander mehrere Gegenstände umziehen. Gibt (Schritte, Nummer des ursprünglichen Schritts je Schritt – None:
    Umzug direkt neben einer schnellen Serie, den das Gremium übersah) zurück. Neue Schritte tragen "umzug": Move."""
    sure: list[Move] = []
    for m in sorted((m for m in found if m.sure), key=lambda m: -m.dist):  # gleichzeitig zieht nur einer um: der mit dem weiteren Weg
        if all(_overlap((m.t0, m.t1), (o.t0, o.t1)) <= 0.35 * min(m.t1 - m.t0, o.t1 - o.t0) for o in sure):
            sure.append(m)
    sure.sort(key=lambda m: m.t0)
    inside: dict[int, list[Move]] = {}
    for m in sure:
        span = (m.t0 - BEFORE, m.t1 + 0.15)
        o = [_overlap(span, (s["t_grasp"], s["t_release"])) for s in steps]
        if o and max(o) > 0.3 * (span[1] - span[0]):
            inside.setdefault(int(np.argmax(o)), []).append(m)
    new: list[tuple[dict, int | None]] = []
    series: list[tuple[float, float]] = []
    used: list[Move] = []
    for k, s in enumerate(steps):
        own: list[Move] = []
        for m in inside.get(k, []):
            # Der vorige bleibt liegen, während dieser bewegt wird – sonst ist es derselbe Gegenstand nach einem Halt
            if own and (own[-1].who == m.who or own[-1].t1 + own[-1].after < m.t1):
                own[-1] = replace(own[-1], t1=m.t1, after=m.after, box_after=m.box_after, frames=np.r_[own[-1].frames, m.frames],
                                  boxes=np.r_[own[-1].boxes, m.boxes])  # fmt: skip
            else:
                own.append(m)
        if len(own) < 2:
            new.append((s, k))
            continue
        used += inside[k]
        series.append((own[0].step[0], own[-1].step[1]))
        new += [({**s, "t_grasp": m.step[0], "t_release": m.step[1], "umzug": m}, k) for m in own]
    more = bool(series)
    while more:
        more = False
        for m in sure:
            free = all(_overlap((m.t0, m.t1), (s["t_grasp"], s["t_release"])) <= 0.5 * (m.t1 - m.t0) for s, _ in new)
            if any(m is u for u in used) or not free or not any(_overlap(m.step, (a - NEXT_TO, b + NEXT_TO)) > 0 for a, b in series):
                continue
            used.append(m)
            series.append(m.step)
            new.append(({"t_grasp": m.step[0], "t_release": m.step[1], "umzug": m}, None))
            more = True
    new.sort(key=lambda x: x[0]["t_grasp"])
    out = [dict(s) for s, _ in new]
    for x, y in zip(out, out[1:]):  # eine Hand trägt eins nach dem anderen
        if x["t_release"] > y["t_grasp"] - PAUSE and ("umzug" in x or "umzug" in y):
            m = (min(x["t_release"], y["t_release"]) + max(y["t_grasp"], x["t_grasp"])) / 2
            x["t_release"], y["t_grasp"] = m - PAUSE / 2, m + PAUSE / 2
    for s in out:
        if "umzug" in s:
            s["t_grasp"], s["t_release"] = round(float(s["t_grasp"]), 3), round(float(s["t_release"]), 3)
    return out, [k for _, k in new]
