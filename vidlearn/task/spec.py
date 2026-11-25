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
    "toy,toy figure,cube,block,ball,container,basket,tray,lid,notebook,headphones,charger,wallet,keys,coaster"
)
REF_MIN_SCORE = 0.25  # schwächere Kontext-Erkennungen ignorieren
REF_MAX_GAP = 1.5  # Bezugsobjekt: Lücke zwischen den Boxen höchstens so viele Objektgrößen
REF_MAX_HANDS = 2.5  # größere Boxen (Laptop, Tisch, Person) sind keine Bezugsobjekte – in Handgrößen


@dataclass
class SpecObject:
    name: str
    role: str = "moved"  # "moved" (wird bewegt) | "reference" (Bezugsobjekt am Ziel)
    size_m: float | None = None  # grob geschätzt über die Handgröße
    color_rgb: list | None = None  # mittlere Farbe (0–255), z. B. für Stellvertreter in der Simulation
    box: list | None = None  # Bildbox beim Ablegen [px] (Nachvollziehbarkeit)


@dataclass
class SpecStep:
    obj: int  # Index in TaskSpec.objects
    t_grasp: float | None
    t_release: float | None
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


def choose_reference(obj_box, detections: list[list], max_size: float) -> dict | None:
    """Bezugsobjekt aus Kontext-Erkennungen mehrerer Frames wählen.

    detections: pro Frame eine Liste von (label, box, score). Ignoriert werden schwache, zu große (Laptop, Person)
    und mit dem Objekt selbst überlappende Erkennungen. Gruppiert über die Frames (IoU), gewählt wird die am
    häufigsten gesehene Gruppe mit der kleinsten Lücke zum Objekt (höchstens REF_MAX_GAP Objektgrößen)."""
    o_size = float(np.sqrt(obj_box[2] * obj_box[3]))
    oc = np.array([obj_box[0] + obj_box[2] / 2, obj_box[1] + obj_box[3] / 2])
    groups: list[dict] = []
    for frame in detections:
        for label, box, score in frame:
            size = float(np.sqrt(box[2] * box[3]))
            c = np.array([box[0] + box[2] / 2, box[1] + box[3] / 2])
            if score < REF_MIN_SCORE or size > max_size:
                continue
            if _iou(box, obj_box) > 0.2 or np.linalg.norm(c - oc) < 0.6 * o_size:
                continue  # das Objekt selbst (unter anderem Namen erkannt)
            gap = _box_gap(box, obj_box) / o_size
            if gap > REF_MAX_GAP:
                continue
            g = next((g for g in groups if _iou(g["box"], box) > 0.3), None)
            if g is None:
                groups.append({"labels": {label: score}, "box": list(map(float, box)), "score": score, "gap": gap, "n": 1})
            else:
                g["labels"][label] = max(g["labels"].get(label, 0.0), score)
                g["n"] += 1
                if score > g["score"]:
                    g.update(box=list(map(float, box)), score=score, gap=gap)
    if not groups:
        return None
    best = min(groups, key=lambda g: (-g["n"], g["gap"]))
    label = max(best["labels"], key=best["labels"].get)
    return {"label": label, "box": best["box"], "score": float(best["score"]), "gap": float(best["gap"]),
            "relation": relation_from_boxes(obj_box, best["box"])}  # fmt: skip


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


def _hand_away_times(track, box, t_rel: float, t_end: float, n: int = 3) -> list[float]:
    """Bis zu n Zeitpunkte nach dem Ablegen, an denen die Hand nicht mehr am Objekt ist (freie Sicht)."""
    x, y, w, h = box
    cand = np.linspace(t_rel + 0.3, min(t_end, t_rel + 3.0), 12)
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


def _table_offset(res, t_rel: float, obj_box, ref_box) -> list | None:
    """Versatz Bezugsobjekt − Objekt in der Tischebene im Roboterframe [m]. Die Ebene geht durch den Greifpunkt der
    Hand beim Ablegen (metrische Tiefe aus der Handgröße, wie die Roboterbahn), Orientierung aus der Kamerageometrie."""
    from vidlearn.video.geometry import Intrinsics, cam_to_table_rotation, lift_track

    track, cfg = res.track, res.cfg
    i = min(int(np.searchsorted(track.t, t_rel)), len(track) - 1)
    si = 0
    if res.ranges:
        si = next((k for k, (a, b) in enumerate(res.ranges) if a <= i < b), 0)
    cam = res.cameras[si] if res.cameras else None
    if cam is not None:
        K = cam.K
        R = cam.rotation @ (np.diag([-1.0, 1.0, 1.0]) if cfg.mirror else np.eye(3))
    else:
        K = Intrinsics.from_fov(track.width, track.height, cfg.fov_deg)
        R = cam_to_table_rotation(cfg.pitch_deg, cfg.mirror)
    a, b = res.ranges[si] if res.ranges else (0, len(track))
    valid = np.flatnonzero(track.valid[a:b]) + a
    if len(valid) == 0:
        return None
    j = int(valid[np.argmin(np.abs(valid - i))])
    lifted = lift_track(track, K)
    xh = lifted.grasp_cam[j]
    if not np.all(np.isfinite(xh)):
        return None
    n = R.T @ np.array([0.0, 0.0, 1.0])  # Tisch-"oben" im Kameraframe

    def hit(box):
        u, v = box[0] + box[2] / 2, box[1] + box[3] / 2
        d = np.array([(u - K.cx) / K.fx, (v - K.cy) / K.fy, 1.0])
        return d * float(n @ xh) / float(n @ d)

    scale = float(res.retarget.trajectory.meta.get("retarget", {}).get("scale_used", 1.0))
    off = (R @ (hit(ref_box) - hit(obj_box)))[:2] * scale
    return [round(float(v), 3) for v in off]


def _mean_color(video, t: float, box) -> list | None:
    from vidlearn.video.objects import _read_frame

    rgb = _read_frame(video, t)
    if rgb is None:
        return None
    x, y, w, h = [int(round(v)) for v in box]
    crop = rgb[max(0, y + h // 4) : y + 3 * h // 4, max(0, x + w // 4) : x + 3 * w // 4]
    return [int(v) for v in np.median(crop.reshape(-1, 3), axis=0)] if crop.size else None


def spec_from_result(res, video: str | Path | None = None, detector=None, prompt: str | None = None) -> TaskSpec:
    """TaskSpec aus einem PipelineResult. Mit `video` + `detector` (OpenVocabDetector) werden Bezugsobjekte am
    Ablageort gesucht, sonst gilt jede Ablage als 'frei'. Der Detektor bekommt dabei das Kontext-Vokabular."""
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
            objects[i].size_m = (round(s, 3) if (s := _sizes(res.track, float(np.sqrt(b0[2] * b0[3])))) else None)
            if video is not None:
                try:
                    objects[i].color_rgb = _mean_color(video, max(float(tri.t[0]), t_g0 - 0.3), b0)
                except Exception:  # Farbe ist nur Zusatzinformation
                    pass

    use_context = video is not None and detector is not None and obj is not None
    if use_context:
        detector.set_prompts([s.strip() for s in CONTEXT_PROMPT.split(",")])
    steps = []
    for s, e in runs:
        tg = float(st[s]) if st is not None and np.isfinite(st[s]) else None
        tr = float(st[e]) if st is not None and e < len(acts) and np.isfinite(st[e]) else None
        disp = None
        if e < len(acts):
            disp = [round(float(v), 3) for v in acts[min(e, len(acts) - 1), :2] - acts[s, :2]]
        goal = {"type": "free", "ref": None, "offset_xy": None}
        info = info_for(tg) if multi else None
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
            times = _hand_away_times(res.track, box, tr, t_end)
            if times:
                from vidlearn.video.object_states import hand_size
                from vidlearn.video.objects import _read_frame

                frames = []
                for t in times:
                    rgb = _read_frame(video, t)
                    if rgb is not None:
                        frames.append([(d.label, d.box, d.score) for d in detector.detect(rgb)])
                ref = choose_reference(box, frames, REF_MAX_HANDS * hand_size(res.track))
                if ref is not None:
                    # ein anderes verfolgtes Objekt? (dann darauf verweisen statt ein neues Bezugsobjekt anzulegen)
                    same = [j for j, trj in enumerate(tracks) if j != oi and trj is not None
                            and _iou(trj.boxes[min(int(np.searchsorted(trj.t, tr)), len(trj) - 1)], ref["box"]) > 0.3]  # fmt: skip
                    if same and any(s2.get("obj") == same[0] and s2.get("t_grasp") is not None and s2["t_grasp"] > tr
                                    for s2 in infos):  # fmt: skip
                        ref = None  # Bezugsobjekt wird später selbst bewegt – taugt nicht als Bezug: "frei"
                    elif same:
                        ref_idx = same[0]
                    else:
                        objects.append(SpecObject(name=ref["label"], role="reference", box=[round(v, 1) for v in ref["box"]]))
                        ref_idx = len(objects) - 1
                if ref is not None:
                    goal = {"type": ref["relation"], "ref": ref_idx, "offset_xy": None,
                            "gap_sizes": round(ref["gap"], 2)}  # fmt: skip
                    try:
                        goal["offset_xy"] = _table_offset(res, tr, box, ref["box"])
                    except Exception as ex:  # Versatz ist nur Zusatzinformation
                        notes.append(f"Versatz zum Bezugsobjekt nicht bestimmbar: {ex}")
            else:
                notes.append(f"Nach dem Ablegen bei {tr:.1f} s keine freie Sicht – Bezugsobjekt nicht gesucht.")
        steps.append(SpecStep(oi, tg, tr, goal, [int(s), int(e) if e < len(acts) else None], disp))
    if not use_context:
        notes.append("Ohne Kontext-Erkennung (kein Video/Detektor) – Ablage als 'frei' angenommen.")
    meta = {"task_hint": res.cfg.task, "sim_success": bool(res.sim.success) if res.sim is not None else None,
            "notes": notes, "prompt": prompt, "moved_objects": n_moved,
            "object_groups": [o.get("group") for o in obj.meta["objects"]] if multi else None}  # fmt: skip
    return TaskSpec(objects, steps, str(traj.meta.get("source", video or "")), SPEC_VERSION, meta)
