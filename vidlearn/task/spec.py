"""TaskSpec: roboterunabhängige Beschreibung dessen, was im Video passiert ("Verstehen").

    Objekte:      bewegtes Objekt (+ Bezugsobjekte in der Nähe des Ablageorts)
    Schrittfolge: greife Objekt i → lege es ab mit Zielrelation  frei | neben j | auf j
    Verweise:     Zeitpunkte im Video und Schrittindizes in der Roboterbahn (für die objektbezogene Datenvermehrung)

Die Schritte stammen aus den Greifphasen der Roboterbahn (diese folgen der Objekt-Zustandsfolge). Bezugsobjekte werden
nach dem Ablegen mit einem breiten Tisch-Vokabular erkannt (YOLOE, wenige Frames, Hand schon weg) – z. B. die
Computermaus, neben die eine Figur gestellt wird. Bei mehreren verfolgten Objekten (Prompt "a / b / c") kommen
Objekt je Schritt und "auf"-Relationen (Stapeln) aus der Objektverfolgung. Gespeichert als <name>_task.json neben
der Trajektorie.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SPEC_VERSION = 1
GOAL_TYPES = ("free", "next_to", "on")
GOAL_NAMES_DE = {"free": "frei", "next_to": "neben", "on": "auf"}

# Breites Vokabular für Gegenstände auf dem Tisch (nur zum Finden von Bezugsobjekten am Ablageort)
CONTEXT_PROMPT = (
    "computer mouse,keyboard,laptop,mobile phone,cup,mug,bowl,plate,box,book,bottle,can,glass,pen,remote control,"
    "toy,toy figure,cube,block,ball,container,basket,tray,lid,notebook,headphones,charger,wallet,keys,coaster,"
    # Unterlagen, auf die gestellt wird (fehlten bei Set B: Schneidebrett, Schwamm)
    "cutting board,chopping board,sponge,placemat,magazine,folder,napkin,towel"
)
REF_MIN_SCORE = 0.25  # schwächere Kontext-Erkennungen ignorieren
REF_MAX_GAP = 1.5  # Bezugsobjekt: Lücke zwischen den Boxen höchstens so viele Objektgrößen
# größere Boxen (Laptop, Tastatur, Tisch, Person) sind keine Bezugsobjekte – in robusten Handgrößen
# (object_states.hand_extent, ≈ 1,7–1,9 × das alte Maß): Wurzel der Fläche und größte Ausdehnung. Abgestimmt: Buch (TT1)
# 1,2–1,7 / 1,5–2,4 bleibt, Tastaturen 2,2–2,3 / 3,5–4,1 und Kopfhörer 2,5 / 3,9 (T3–T7) fallen heraus
REF_MAX_HANDS = 2.0
REF_MAX_DIM = 3.0
RAISED_MIN, LEVEL_MAX = 0.015, 0.008  # Ablegehöhe über der Greifhöhe [m]: ab RAISED_MIN "erhöht", |h| bis LEVEL_MAX "Tisch"
SUPPORT_MIN_SIZE = 1.3  # Unterlage: Box mindestens so viel größer als das Objekt (sonst: das Objekt selbst)
SUPPORT_MIN_SCORE = 0.15  # Mindest-Score einer Unterlage (Geometrie spricht dafür; T20: Verpackung als "mobile phone" 0,16–0,22)
# Unterlagen sind flach und breit (Schneidebrett, Teller, Buch, Heft: 1,4–2,2 × das Objekt) und fielen an den Schranken für
# Bezüge (REF_MAX_HANDS/REF_MAX_DIM, gegen Tastatur/Laptop als "neben"-Bezug) heraus – Set B: 6 von 14 "auf"-Ablagen.
# Für Unterlagen gilt stattdessen (`_rests_on`): höchstens SUPPORT_MAX_REL × das Objekt (Wurzel der Fläche; Tisch-/
# Laptop-Boxen über das ganze Bild sind 4–7 ×, Video_9: schwaches "toy" 4,4 ×), das Objekt ragt seitlich höchstens
# SUPPORT_OVERHANG Objektbreiten über sie hinaus (T6: Messer vor der Tastatur, links daneben), und eine übergroße
# Unterlage braucht den normalen Mindest-Score REF_MIN_SCORE
SUPPORT_MAX_REL = 3.0
SUPPORT_OVERHANG = 0.15
SAME_CAMERA_WINDOW = 10.0  # Bezug suchen: so viele Sekunden Bildmaterial derselben Kamera nach dem Ablegen [s]
STATIC_MAX = 3  # höchstens so viele nie bewegte Objekte (die Szene fasst höchstens 5 Würfel)


@dataclass
class SpecObject:
    name: str
    role: str = "moved"  # "moved" (wird bewegt) | "reference" (Bezugsobjekt am Ziel) | "static" (nie bewegt, sonst)
    size_m: float | None = None  # grob geschätzt über die Handgröße
    color_rgb: list | None = None  # mittlere Farbe (0–255), z. B. für Stellvertreter in der Simulation
    box: list | None = None  # Bildbox beim Ablegen [px] (Nachvollziehbarkeit)
    xy: list | None = None  # Lage auf dem Tisch im Roboterframe [m] (aus der Bildbox projiziert; bewegte: Startlage)
    half_size: list | None = None  # gemessene halbe Kantenlängen [hx, hy, hz] [m] (z. B. Unterlage), sonst unbekannt
    yaw: float | None = None  # Drehung um die Hochachse im Roboterframe [rad] (zu half_size)


@dataclass
class SpecStep:
    obj: int  # Index in TaskSpec.objects
    t_grasp: float | None
    t_release: float | None
    # goal: type free | next_to | on; ref = Index des Bezugsobjekts; ref_xy = dessen Lage, offset_xy = Ablagepunkt
    # minus Bezugsobjekt (Roboterframe [m]) – damit lässt sich "neben X" in einer neuen Szene relativ zu X setzen
    goal: dict = field(default_factory=lambda: {"type": "free", "ref": None, "offset_xy": None})
    traj_idx: list | None = None  # [Greifen, Loslassen] als Schrittindex in der Roboterbahn (Loslassen ggf. None)
    displacement_xy: list | None = None  # Ablage- minus Greifpunkt im Roboterframe [m]

    @property
    def goal_type(self) -> str:
        return self.goal.get("type", "free")


@dataclass
class TaskSpec:
    objects: list[SpecObject]
    steps: list[SpecStep]
    source: str = ""
    version: int = SPEC_VERSION
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> dict:
        return {"version": self.version, "source": self.source, "objects": [asdict(o) for o in self.objects],
                "steps": [asdict(s) for s in self.steps], "meta": self.meta}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> "TaskSpec":
        return cls([SpecObject(**o) for o in d.get("objects", [])], [SpecStep(**s) for s in d.get("steps", [])],
                   d.get("source", ""), int(d.get("version", SPEC_VERSION)), d.get("meta", {}))  # fmt: skip

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "TaskSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ------------------------------------------------------------------ Darstellung
    def goal_text(self, step: SpecStep) -> str:
        g = step.goal
        text = GOAL_NAMES_DE.get(g.get("type", "free"), "?")
        if g.get("ref") is not None:
            text += f" '{self.objects[g['ref']].name}'"
        return text

    def describe(self) -> str:
        if not self.steps:
            return "Keine Aufgabe erkannt (kein vollständiges Greifen + Ablegen)."
        lines = []
        for i, s in enumerate(self.steps):
            tg = f"{s.t_grasp:.2f} s" if s.t_grasp is not None else "?"
            tr = f"{s.t_release:.2f} s" if s.t_release is not None else "nicht abgelegt"
            lines.append(f"Schritt {i + 1}: '{self.objects[s.obj].name}' greifen ({tg}) -> ablegen {self.goal_text(s)} ({tr})")
        return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- Bildgeometrie
def _box_gap(a, b) -> float:
    """Abstand zwischen zwei Boxen (0 bei Überlappung) [px]."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = max(bx - (ax + aw), ax - (bx + bw), 0.0)
    dy = max(by - (ay + ah), ay - (by + bh), 0.0)
    return float(np.hypot(dx, dy))


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    return float(inter / max(aw * ah + bw * bh - inter, 1e-9))


def relation_from_boxes(obj_box, ref_box) -> str:
    """'on', wenn das Objekt im Bild auf dem Bezugsobjekt sitzt (überlappt waagrecht, Unterkante im oberen Teil des
    Bezugsobjekts, Oberkante darüber), sonst 'next_to'."""
    ox, oy, ow, oh = obj_box
    rx, ry, rw, rh = ref_box
    overlap = max(0.0, min(ox + ow, rx + rw) - max(ox, rx)) / max(min(ow, rw), 1e-9)
    bottom = oy + oh
    on = overlap >= 0.5 and oy < ry and ry - 0.3 * oh <= bottom <= ry + 0.6 * rh
    return "on" if on else "next_to"


def _supports(box, obj_box) -> bool:
    """Könnte `box` die Unterlage des Objekts sein? Deutlich größer, enthält die Mitte der Objekt-Unterkante, ragt
    unter dem Objekt hervor und ist breiter – eine etwas größere Box des Objekts selbst (Set B: "Tasse neben cup")
    hat dieselbe Unterkante und zählt nicht."""
    size, o_size = float(np.sqrt(box[2] * box[3])), float(np.sqrt(obj_box[2] * obj_box[3]))
    bx, by = obj_box[0] + obj_box[2] / 2, obj_box[1] + obj_box[3]
    inside = box[0] <= bx <= box[0] + box[2] and box[1] <= by <= box[1] + box[3]
    below = box[1] + box[3] >= by + 0.1 * obj_box[3]  # Unterlage reicht unter die Objekt-Unterkante
    wider = box[2] >= 1.2 * obj_box[2]
    return size >= SUPPORT_MIN_SIZE * o_size and inside and below and wider


def _rests_on(box, obj_box) -> bool:
    """Strenger als `_supports`, für die Wahl des Bezugs: die Unterlage ist höchstens SUPPORT_MAX_REL × so groß wie das
    Objekt, und das Objekt liegt waagerecht in ihr (Überstand ≤ SUPPORT_OVERHANG Objektbreiten je Seite) – ein großer
    Gegenstand *hinter* dem Objekt (Tastatur, Laptop in Schrägsicht) enthält zwar dessen Unterkante, aber selten das
    ganze Objekt."""
    if not _supports(box, obj_box):
        return False
    tol = SUPPORT_OVERHANG * obj_box[2]
    inside = obj_box[0] >= box[0] - tol and obj_box[0] + obj_box[2] <= box[0] + box[2] + tol
    return inside and np.sqrt(box[2] * box[3]) <= SUPPORT_MAX_REL * np.sqrt(obj_box[2] * obj_box[3])


def _below(box, obj_box) -> bool:
    """Liegt `box` im Bild wenigstens teilweise unter dem Objekt? Genügt als Unterlage, wenn das Video-Modell "darauf abgelegt" sah."""
    overlap = min(obj_box[0] + obj_box[2], box[0] + box[2]) - max(obj_box[0], box[0])
    bottom = obj_box[1] + obj_box[3]
    return overlap >= 0.3 * min(obj_box[2], box[2]) and box[1] <= bottom + 0.3 * obj_box[3] and box[1] + box[3] >= bottom


def choose_reference(obj_box, detections: list[list], max_size: float, on: bool | None = None,
                     exclude_labels=(), max_dim: float | None = None, twins: bool = False) -> dict | None:  # fmt: skip
    """Bezugsobjekt aus Kontext-Erkennungen mehrerer Frames wählen.

    detections: pro Frame eine Liste von (label, box, score). Ignoriert werden schwache, zu große (Laptop, Person)
    und mit dem Objekt selbst überlappende Erkennungen – außer Unterlagen (`_rests_on`: deutlich größer, enthält das
    Objekt waagerecht und seine Unterkante, ragt darunter hervor, breiter), für die statt max_size/max_dim
    SUPPORT_MAX_REL × Objektgröße gilt. Gruppiert über die Frames (IoU); gibt es eine Unterlage, wird sie gewählt und
    die Relation ist "auf", sonst die am häufigsten gesehene Gruppe mit der kleinsten Lücke zum Objekt (höchstens
    REF_MAX_GAP Objektgrößen). Andere Rangfolgen (Lücke, Score, Mittenabstand) änderten offline nichts (04.12.).
    on: Urteil des Video-Modells (understand/relation.py) – False: nicht auf etwas abgelegt, also keine Unterlage und nie "auf" (in
    Schrägsicht sieht *dahinter* oft wie *darauf* aus); True: gesucht ist, worauf es liegt – auch eine größere Unterlage bzw. ein Kasten
    teilweise darunter, sonst None; None (kein Urteil): Bildgeometrie. exclude_labels: Begriffe des bewegten Objekts selbst (dessen Erkennung unter einem
    dieser Namen ist kein Bezug). twins: ein gleichnamiger Gegenstand *daneben* ist doch ein Bezug (Dose neben Dose); nur als
    Unterlage bleibt er ausgeschlossen, dort ist es meist eine zu große Box des Objekts selbst."""
    exclude = {str(x).strip().lower() for x in exclude_labels}
    o_size = float(np.sqrt(obj_box[2] * obj_box[3]))
    oc = np.array([obj_box[0] + obj_box[2] / 2, obj_box[1] + obj_box[3] / 2])
    groups: list[dict] = []
    for frame in detections:
        for label, box, score in frame:
            own = str(label).strip().lower() in exclude
            if own and not twins:
                continue  # das bewegte Objekt selbst
            size = float(np.sqrt(box[2] * box[3]))
            c = np.array([box[0] + box[2] / 2, box[1] + box[3] / 2])
            support = on is not False and not own and (_supports if on else _rests_on)(box, obj_box)
            too_big = size > max_size or (max_dim is not None and max(box[2], box[3]) > max_dim)
            # eine Unterlage genügt mit schwächerer Erkennung – außer sie ist für einen Bezug zu groß
            min_score = SUPPORT_MIN_SCORE if (support and not too_big) else REF_MIN_SCORE
            if score < min_score or (too_big and not support):
                continue
            if not support and (_iou(box, obj_box) > 0.2 or np.linalg.norm(c - oc) < 0.6 * o_size):
                continue  # das Objekt selbst (unter anderem Namen erkannt)
            gap = _box_gap(box, obj_box) / o_size
            if gap > REF_MAX_GAP:
                continue
            g = next((g for g in groups if _iou(g["box"], box) > 0.3), None)
            if g is None:
                groups.append({"labels": {label: score}, "box": list(map(float, box)), "score": score, "gap": gap, "n": 1,
                               "support": support})  # fmt: skip
            else:
                g["labels"][label] = max(g["labels"].get(label, 0.0), score)
                g["n"] += 1
                g["support"] = g["support"] or support
                if score > g["score"]:
                    g.update(box=list(map(float, box)), score=score, gap=gap)
    if not groups:
        return None
    pool = [g for g in groups if g["support"] and _rests_on(g["box"], obj_box)] or [g for g in groups if g["support"]]
    if on and not pool:
        pool = [g for g in groups if _below(g["box"], obj_box)]
        if not pool:
            return None
    best = min(pool or groups, key=lambda g: (-g["n"], g["gap"]))
    label = max(best["labels"], key=best["labels"].get)
    relation = "on" if best["support"] or on else "next_to" if on is False else relation_from_boxes(obj_box, best["box"])
    return {"label": label, "box": best["box"], "score": float(best["score"]), "gap": float(best["gap"]),
            "relation": relation}  # fmt: skip


# ---------------------------------------------------------------------------------------------- aus der Pipeline
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    from vidlearn.video.retarget import _runs as runs

    return runs(np.asarray(mask, bool))


def _rest_box_after(obj, t_rel: float, window: float = 1.0):
    """Mittlere Box des Objekts, während es nach dem Ablegen ruht."""
    m = (obj.t >= t_rel) & (obj.t <= t_rel + window)
    if obj.state is not None:
        m &= obj.state >= 0
    if not m.any():
        i = min(int(np.searchsorted(obj.t, t_rel)), len(obj) - 1)
        return obj.boxes[i].astype(float)
    return np.median(obj.boxes[m], axis=0)


def _hand_away_times(track, box, t_rel: float, t_end: float, n: int = 3, ok_time=None) -> list[float]:
    """Bis zu n Zeitpunkte nach dem Ablegen, an denen die Hand nicht mehr am Objekt ist (freie Sicht). ok_time(t):
    nur Bilder derselben Kamera wie das Ablegen (Bildboxen und Projektion sind nur dort vergleichbar – TT1: die Tasse
    wurde 0,4 s vor einem Schnitt abgelegt, das Buch wurde in der Nahaufnahme gemessen und landete 24 cm daneben);
    dann die ersten SAME_CAMERA_WINDOW s dieser Kamera, auch in einer späteren Einstellung derselben Kamera (nach einem
    Ablegen kurz vor dem Schnitt ist die Hand in den ersten Sekunden oft noch am Objekt)."""
    x, y, w, h = box
    if ok_time is None:
        cand = np.linspace(t_rel + 0.3, min(t_end, t_rel + 3.0), 12)
    else:
        ts = track.t[(track.t >= t_rel + 0.3) & (track.t <= t_end)]
        ts = np.array([t for t in ts if ok_time(float(t))])
        dt = float(np.median(np.diff(track.t))) if len(track.t) > 1 else 1 / 30
        ts = ts[: max(1, int(round(SAME_CAMERA_WINDOW / dt)))]
        cand = ts[np.linspace(0, len(ts) - 1, min(12, len(ts))).astype(int)] if len(ts) else []
    out = []
    for t in cand:
        i = min(int(np.searchsorted(track.t, t)), len(track) - 1)
        if track.valid[i]:
            pts = track.image_lm[i, :, :2] * [track.width, track.height]
            near = ((pts[:, 0] > x - 0.3 * w) & (pts[:, 0] < x + 1.3 * w) & (pts[:, 1] > y - 0.3 * h) & (pts[:, 1] < y + 1.3 * h))
            if near.any():
                continue
        out.append(float(t))
    if len(out) > n:
        out = [out[int(round(k))] for k in np.linspace(0, len(out) - 1, n)]
    return out


def _sizes(track, obj_px: float) -> float | None:
    """Objektgröße [m] grob über die Hand: Objekt-px / Hand-px × metrische Handgröße (MediaPipe-Weltlandmarks)."""
    from vidlearn.video.hands import MIDDLE_MCP, WRIST

    v = track.valid
    if v.sum() < 3:
        return None
    px = np.linalg.norm((track.image_lm[v][:, MIDDLE_MCP, :2] - track.image_lm[v][:, WRIST, :2]) * [track.width, track.height], axis=1)
    m = np.linalg.norm(track.world_lm[v][:, MIDDLE_MCP] - track.world_lm[v][:, WRIST], axis=1)
    return float(obj_px / np.median(px) * np.median(m))


def _project(res, t: float, box) -> list | None:
    """Mitte einer Bildbox zum Zeitpunkt t → Lage auf dem Tisch im Roboterframe (wie die Roboterbahn, siehe
    retarget.image_to_robot)."""
    from vidlearn.video.retarget import image_to_robot

    frame = getattr(res.retarget, "frame", None)
    if frame is None or box is None:
        return None
    if frame.get("layout") is not None:  # Gegenstände stehen in dieser Szene auf ihrem Fußpunkt
        return _project_footprint(res, t, box)
    i = min(int(np.searchsorted(res.track.t, t)), len(res.track) - 1)
    xy = image_to_robot(frame, i, (box[0] + box[2] / 2, box[1] + box[3] / 2))
    return None if xy is None else [round(float(v), 3) for v in xy]


def _project_footprint(res, t: float, box) -> list | None:
    """Mitte der Standfläche eines ruhenden Objekts aus seiner Bildbox (retarget.footprint). Bei flacher Kamera liegt die Boxmitte
    eines hohen Objekts weit über dem Tisch – ihre Projektion verrutscht (TT1-Tasse: 6 cm)."""
    from vidlearn.video.retarget import footprint, image_to_robot

    frame = getattr(res.retarget, "frame", None)
    if frame is None or box is None:
        return None
    i = min(int(np.searchsorted(res.track.t, t)), len(res.track) - 1)
    c = footprint(lambda uv: image_to_robot(frame, i, uv, 0.0), box)
    return None if c is None else [round(float(v), 3) for v in c]


def _mean_color(video, t: float, box) -> list | None:
    from vidlearn.video.objects import _read_frame

    rgb = _read_frame(video, t)
    if rgb is None:
        return None
    x, y, w, h = [int(round(v)) for v in box]
    crop = rgb[max(0, y + h // 4) : y + 3 * h // 4, max(0, x + w // 4) : x + 3 * w // 4]
    return [int(v) for v in np.median(crop.reshape(-1, 3), axis=0)] if crop.size else None


def _static_objects(res, video, detector, tracks, objects: list) -> list:
    """Nie bewegte Objekte im Anfangszustand der Szene: Kontext-Erkennung auf bis zu 3 Bildern der ersten Einstellung
    ohne Hand; ohne die bewegten Objekte (Begriffe, Boxen), zu große (Tastatur, Person) und zu kleine Boxen, Boxen um
    ein bewegtes Objekt (flache Unterlagen lassen sich nicht als Würfel darstellen) und schon bekannte Bezugsobjekte."""
    from vidlearn.video.object_states import hand_extent, hand_size
    from vidlearn.video.objects import _read_frame

    tr = res.track
    a, b = (getattr(res, "ranges", None) or [(0, len(tr))])[0]
    free = [i for i in range(a, b) if not tr.valid[i]]
    idx = [free[int(round(k))] for k in np.linspace(0, len(free) - 1, min(3, len(free)))] if free else [a]
    hs = hand_extent(tr)  # Größenschranken: robust gegen Verkürzung
    cands = []
    for i in idx:
        t0 = float(tr.t[i])
        rgb = _read_frame(video, t0)
        if rgb is None:
            continue
        moved = [trk.boxes[min(i, len(trk) - 1)] for trk in tracks if trk is not None]
        for d in detector.detect(rgb):
            box = [float(v) for v in d.box]
            sz = float(np.sqrt(box[2] * box[3]))
            # (gleicher Begriff wie ein bewegtes Objekt ist erlaubt – TT1: zweite Tasse; ausgeschlossen wird über die Lage)
            if d.score < REF_MIN_SCORE or not (0.3 * hs <= sz <= REF_MAX_HANDS * hs) or max(box[2], box[3]) > REF_MAX_DIM * hs:
                continue
            if any(_iou(box, mb) > 0.2 or _supports(box, mb) for mb in moved):
                continue
            cands.append((float(d.score), d.label, box, t0))
    keep: list = []
    for c in sorted(cands, key=lambda c: -c[0]):
        if not any(_iou(c[2], k[2]) > 0.4 for k in keep):
            keep.append(c)
    known = [np.asarray(o.xy, float) for o in objects if o.xy is not None]  # bewegte (Startlage) und Bezugsobjekte
    out = []
    for _, label, box, t0 in keep:
        xy = _project_footprint(res, t0, box)
        if xy is None or any(np.linalg.norm(np.asarray(xy) - k) < 0.05 for k in known):
            continue
        out.append(SpecObject(name=label, role="static", box=[round(v, 1) for v in box], xy=xy))
        known.append(np.asarray(xy, float))
        if len(out) >= STATIC_MAX:
            break
    return out


def add_named(frame: list, named: list, own) -> list:
    """Kontext-Erkennungen eines Bildes um die des Drehbuchs ergänzen. Beide werden getrennt gesucht: Zusammen verdrängt der Begriff des
    bewegten Gegenstands den der Unterlage darunter (T13: Verpackung als "puzzle cube" statt "remote control"). An derselben Stelle zählt der
    sicherere Name, der des bewegten Gegenstands selbst (own) aber nur, wo sonst nichts erkannt wurde."""
    out, own = list(frame), {str(x).strip().lower() for x in own}
    for label, box, score in named:
        k = next((i for i, d in enumerate(frame) if _iou(d[1], box) > 0.5), None)
        if k is None:
            out.append((label, box, score))
        elif score > out[k][2] and str(label).strip().lower() not in own:
            out[k] = (label, box, score)
    return out


def spec_from_result(res, video: str | Path | None = None, detector=None, prompt: str | None = None,
                     context_extra=None, static: bool = False, twins: tuple = ()) -> TaskSpec:  # fmt: skip
    """TaskSpec aus einem PipelineResult. Mit `video` + `detector` (OpenVocabDetector) werden Bezugsobjekte am
    Ablageort gesucht, sonst gilt jede Ablage als 'frei'. Der Detektor bekommt dabei das Kontext-Vokabular, erweitert um
    `context_extra` (z. B. Unterlagen und Bezüge, die das lokale Bild-Sprach-Modell genannt hat). twins: Begriffe
    der gegriffenen Gegenstände laut Drehbuch – auch sie können Bezug sein (Stein neben Stein, siehe choose_reference)."""
    traj = res.retarget.trajectory
    acts = traj.actions
    st = traj.extras.get("source_time")
    runs = _runs(acts[:, 7] > 0.5)
    obj = res.obj
    prompt = prompt or (obj.meta.get("prompt") if obj is not None else None) or "object"
    multi = obj is not None and obj.obj_state is not None and bool(obj.meta.get("steps"))
    if multi:  # mehrere verfolgte Objekte: Namen aus der Objektgruppe
        objects = [SpecObject(name=o["name"], role="moved") for o in obj.meta["objects"]]
        tracks = [obj.single(i) for i in range(obj.n_objects)]
        infos = [s for s in obj.meta["steps"] if s.get("t_grasp") is not None]
    else:
        objects = [SpecObject(name=prompt.split("/")[0].split(",")[0].strip(), role="moved")]
        tracks, infos = [obj], []
    n_moved = len(objects)
    notes = []
    t_end = float(res.track.t[-1])

    def info_for(tg):
        return min(infos, key=lambda s: abs(s["t_grasp"] - tg)) if infos and tg is not None else None

    if obj is not None and runs:
        for i, tri in enumerate(tracks):
            first = next((s for s, _ in runs if st is not None and np.isfinite(st[s])
                          and (not multi or (info_for(float(st[s])) or {}).get("obj") == i)), None)  # fmt: skip
            if first is None:
                continue
            t_g0 = float(st[first])
            b0 = tri.boxes[min(int(np.searchsorted(tri.t, t_g0)), len(tri) - 1)]
            objects[i].xy = _project(res, t_g0, b0)
            objects[i].size_m = (round(s, 3) if (s := _sizes(res.track, float(np.sqrt(b0[2] * b0[3])))) else None)
            if video is not None:
                try:
                    objects[i].color_rgb = _mean_color(video, max(float(tri.t[0]), t_g0 - 0.3), b0)
                except Exception:  # Farbe ist nur Zusatzinformation
                    pass

    use_context = video is not None and detector is not None and obj is not None
    if use_context:
        vocab = [t.strip() for t in CONTEXT_PROMPT.split(",")]
        vocab += [t.strip().lower() for t in context_extra or [] if t and t.strip() and t.strip().lower() not in vocab]
        vocab = list(dict.fromkeys(vocab))
        detector.set_prompts(vocab)
    from vidlearn.video.detector import prompt_groups

    groups_p = prompt_groups(prompt) if prompt else []

    def own_terms(i: int) -> set:
        """Begriffe des bewegten Objekts i (seine Prompt-Gruppe + Name) – dessen Erkennung ist kein Bezug."""
        g = (obj.meta["objects"][i].get("group") if multi and i < len(obj.meta.get("objects", [])) else 0) if obj else 0
        terms = set(groups_p[g]) if g is not None and 0 <= g < len(groups_p) else set()
        return {t.lower() for t in terms} | {objects[i].name.lower()}
    def same_camera(t_ref: float):
        """Zeitfilter: Einstellungen derselben Kamera(gruppe) wie t_ref, nicht übersprungen (None: ohne Schnitte)."""
        ranges = getattr(res, "ranges", None)
        if not ranges or len(ranges) < 2:
            return None
        groups = getattr(res, "groups", None) or list(range(len(ranges)))
        skip = getattr(res, "skip", None) or set()
        starts = np.array([float(res.track.t[a]) for a, _ in ranges])

        def shot(t):
            return max(0, int(np.searchsorted(starts, t, side="right")) - 1)

        g = groups[shot(t_ref)]
        return lambda t: groups[shot(t)] == g and shot(t) not in skip

    steps = []
    for s, e in runs:
        tg = float(st[s]) if st is not None and np.isfinite(st[s]) else None
        tr = float(st[e]) if st is not None and e < len(acts) and np.isfinite(st[e]) else None
        disp = None
        if e < len(acts):
            disp = [round(float(v), 3) for v in acts[min(e, len(acts) - 1), :2] - acts[s, :2]]
        goal = {"type": "free", "ref": None, "offset_xy": None}
        info = info_for(tg) if multi else None
        on = None  # Urteil des Video-Modells (pipeline.learned_relations)
        if tr is not None and obj is not None and obj.meta.get("placed_on"):
            t, seen = min(obj.meta["placed_on"], key=lambda x: abs(x[0] - tr))
            on = seen if abs(t - tr) <= 1.0 else None
        oi = int(info["obj"]) if info else 0
        if info and info.get("on") is not None and tr is not None:  # gestapelt (aus der Objektverfolgung)
            ref = info["on"]
            if ref < 0:  # Unterlage ist kein bewegtes Objekt
                objects.append(SpecObject(name="object", role="reference"))
                ref = len(objects) - 1
            steps.append(SpecStep(oi, tg, tr, {"type": "on", "ref": int(ref), "offset_xy": [0.0, 0.0]},
                                  [int(s), int(e) if e < len(acts) else None], disp))  # fmt: skip
            continue
        if use_context and tr is not None:
            box = _rest_box_after(tracks[oi], tr)
            times = _hand_away_times(res.track, box, tr, t_end, ok_time=same_camera(tr))
            if times:
                from vidlearn.video.object_states import hand_extent, hand_size
                from vidlearn.video.objects import _read_frame

                frames, images = [], []
                for t in times:
                    rgb = _read_frame(video, t)
                    if rgb is not None:
                        frames.append([(d.label, d.box, d.score) for d in detector.detect(rgb)])
                        images.append(rgb)
                if twins and images:
                    detector.set_prompts(list(twins))
                    found = [[(d.label, d.box, d.score) for d in detector.detect(rgb)] for rgb in images]
                    detector.set_prompts(vocab)
                    frames = [add_named(f, more, own_terms(oi)) for f, more in zip(frames, found)]
                from vidlearn.video.retarget import placed_height

                h_up = placed_height(getattr(res.retarget, "frame", None), res.track.t, tg, tr) if tg is not None else None
                # (die Ablegehöhe aus der Handbahn, h_up, ist Rauschen – "auf" −9,5…+1,9 cm, "neben" −7,7…+8,5 cm – und nur Zusatzinfo)
                he = hand_extent(res.track, same_camera(tr))  # in der Kamera des Ablegens
                ref = choose_reference(box, frames, REF_MAX_HANDS * he, on, own_terms(oi), max_dim=REF_MAX_DIM * he,
                                       twins=bool(twins))  # fmt: skip
                if ref is not None:
                    # ein anderes verfolgtes Objekt? (dann darauf verweisen statt ein neues Bezugsobjekt anzulegen)
                    same = [j for j, trj in enumerate(tracks) if j != oi and trj is not None
                            and _iou(trj.boxes[min(int(np.searchsorted(trj.t, tr)), len(trj) - 1)], ref["box"]) > 0.3]  # fmt: skip
                    if same and not on and any(s2.get("obj") == same[0] and s2.get("t_grasp") is not None and s2["t_grasp"] > tr
                                    for s2 in infos):  # fmt: skip
                        ref = None  # Bezugsobjekt wird später selbst bewegt – taugt nicht als Bezug: "frei"
                    elif same:
                        ref_idx = same[0]
                    else:
                        objects.append(SpecObject(name=ref["label"], role="reference", box=[round(v, 1) for v in ref["box"]]))
                        ref_idx = len(objects) - 1
                if ref is not None:
                    goal = {"type": ref["relation"], "ref": ref_idx, "offset_xy": None, "ref_xy": None,
                            "gap_sizes": round(ref["gap"], 2), "ref_t": round(float(times[0]), 3),
                            "placed_height": None if h_up is None else round(float(h_up), 3),
                            "ref_box": [round(float(v), 1) for v in ref["box"]]}  # fmt: skip
                    ref_xy = _project(res, times[0], ref["box"])
                    if ref_xy is not None and e < len(acts):
                        goal["ref_xy"] = ref_xy
                        goal["offset_xy"] = [round(float(v), 3) for v in acts[e, :2] - np.asarray(ref_xy)]
                        if objects[ref_idx].xy is None:
                            objects[ref_idx].xy = ref_xy
                    else:
                        notes.append(f"Lage des Bezugsobjekts '{objects[ref_idx].name}' nicht bestimmbar.")
            else:
                notes.append(f"Nach dem Ablegen bei {tr:.1f} s keine freie Sicht – Bezugsobjekt nicht gesucht.")
        if on and goal["type"] != "on":  # auf etwas abgelegt, das nicht erkannt wurde
            objects.append(SpecObject(name="object", role="reference"))
            goal = {"type": "on", "ref": len(objects) - 1, "offset_xy": None}
        if on is not None:
            goal["learned"] = True
        steps.append(SpecStep(oi, tg, tr, goal, [int(s), int(e) if e < len(acts) else None], disp))
    if not use_context:
        notes.append("Ohne Kontext-Erkennung (kein Video/Detektor) – Ablage als 'frei' angenommen.")
    elif static:  # nie bewegte Objekte im Anfangszustand (für die Szene)
        objects += _static_objects(res, video, detector, tracks, objects)
    meta = {"task_hint": res.cfg.task, "sim_success": bool(res.sim.success) if res.sim is not None else None,
            "notes": notes, "prompt": prompt, "moved_objects": n_moved,
            "object_groups": [o.get("group") for o in obj.meta["objects"]] if multi else None}  # fmt: skip
    return TaskSpec(objects, steps, str(traj.meta.get("source", video or "")), SPEC_VERSION, meta)
