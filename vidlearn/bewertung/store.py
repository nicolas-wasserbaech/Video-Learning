"""Clips, erkannte Schritte und Korrekturen für die Prüfoberfläche.

Eine Korrektur sagt nicht nur "falsch", sondern was richtig ist: wann gegriffen und abgelegt wurde, welcher Gegenstand es war und wohin er
kam. Aus einem geprüften Clip werden so Labels für jedes Bild (training_clips) – viel mehr Lernsignal je Klick als eine Note.

Dateien: data/bewertung/<clip>.json (Korrekturen), data/bewertung/ausgabe/ (Auswertungen aus der Oberfläche). Die Annotationen des Nutzers
(*.xml) werden nur gelesen. Die zurückgehaltene YouTube-Testhälfte (teilung.json) ist gesperrt: Wer sie ansieht oder daraus lernt, kann mit
ihr nicht mehr messen, wie gut das System auf fremden Videos ist."""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from vidlearn.paths import DATA_DIR, ROOT

VERSION = 1
HOME = DATA_DIR / "bewertung"
OUT = HOME / "ausgabe"
NEW_VIDEOS = ROOT / "Bewertungs_Videos"
YOUTUBE = ROOT / "YouTube_Videos"
SUFFIXES = (".mp4", ".mov", ".m4v", ".webm", ".mkv")
GOALS = ("frei", "neben", "auf")
TOL = 1.0  # so weit darf eine Zeit danebenliegen, bevor sie als Fehler zählt (wie in den Berichten) [s]
# Gruppe → (Überschrift, Ordner der Videos, Ordner mit vorhandenen Auswertungen – der erste mit Ergebnis gilt)
GROUPS = {
    "neu": ("Neue Videos", NEW_VIDEOS, ()),
    "reserve": ("YouTube, noch ohne Annotation", YOUTUBE / "reserve", ()),
    "yt": ("YouTube, annotiert", YOUTUBE, ("eval_mass_yt", "eval_kam_yt")),
    "train": ("Eigene Trainingsclips", ROOT / "Trainings_Videos", ("eval_mass_ohne/train", "eval_kam_ohne/train")),
    "test": ("Eigene Clips T1–T23", ROOT / "Test_Videos", ("eval_mass_ohne/test", "eval_kam_ohne/test")),
    "setb": ("Eigene Clips TT1–TT16", ROOT / "Test_Videos_2", ("eval_mass_ohne/setb", "eval_kam_ohne/setb")),
}
# Diese Zeiten stehen schon in den Annotationen und gehen von dort ins Training
ANNOTATED = {"yt": YOUTUBE / "Annotations_dev.xml", "train": ROOT / "Trainings_Videos" / "Annotations.xml",
             "test": ROOT / "Test_Videos" / "Test_Annotations.xml", "setb": ROOT / "Test_Videos_2" / "Test_Annotations_2.xml"}  # fmt: skip


@dataclass(frozen=True)
class Clip:
    key: str  # "gruppe:name"
    group: str
    name: str
    video: Path


def locked_clips() -> list[Path]:
    """Videos der zurückgehaltenen YouTube-Testhälfte: alles im Ordner, was nicht ausdrücklich zur Entwicklung gehört."""
    if not YOUTUBE.exists():
        return []
    split = YOUTUBE / "teilung.json"
    dev = {Path(n).stem for n in json.loads(split.read_text(encoding="utf-8")).get("entwicklung", [])} if split.exists() else set()
    return [p for p in sorted(YOUTUBE.iterdir()) if p.suffix.lower() in SUFFIXES and p.stem not in dev]


def list_clips() -> dict[str, Clip]:
    locked, out = set(locked_clips()), {}
    for group, (_, folder, _) in GROUPS.items():
        if folder.exists():
            for p in sorted(folder.iterdir(), key=lambda p: [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", p.stem)]):
                if p.suffix.lower() in SUFFIXES and p not in locked:
                    out[f"{group}:{p.stem}"] = Clip(f"{group}:{p.stem}", group, p.stem, p)
    return out


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def is_locked(path: Path) -> bool:
    """Ist die Datei (auch unter anderem Namen) ein Clip der Testhälfte? Verglichen wird nur die Prüfsumme."""
    size = path.stat().st_size
    same = [p for p in locked_clips() if p.stat().st_size == size]
    return bool(same) and _digest(path) in {_digest(p) for p in same}


# ------------------------------------------------------------------------------------------------ Was erkannt wurde
def result_stem(clip: Clip) -> Path | None:
    """Pfad ohne Endung der jüngsten Auswertung: die aus der Oberfläche zuerst, sonst die der letzten Messung."""
    stem = f"{clip.group}_{clip.name}"
    if (OUT / f"{stem}_task.json").exists():
        return OUT / stem
    for folder in GROUPS[clip.group][2]:
        hits = [p for p in (DATA_DIR / folder).glob("*_task.json") if clip.name == p.stem[:-5] or clip.name.startswith(p.stem[:-5] + "_")]
        if hits:
            best = max(hits, key=lambda p: len(p.stem))
            return best.with_name(best.stem[:-5])
    return None


def detected(clip: Clip) -> dict | None:
    """{"schritte": [...], "stand"}: Schritte der TaskSpec im Format der Korrekturen."""
    stem = result_stem(clip)
    if stem is None:
        return None
    task = stem.with_name(f"{stem.name}_task.json")
    d = json.loads(task.read_text(encoding="utf-8"))
    names = [o["name"] for o in d["objects"]]
    steps = []
    for s in d["steps"]:
        goal = s.get("goal") or {}
        ref = goal.get("ref")
        steps.append({"t_grasp": _r(s["t_grasp"]), "t_release": _r(s["t_release"]), "gegenstand": names[s["obj"]], "nr": int(s["obj"]),
                      "ziel": {"free": "frei", "next_to": "neben", "on": "auf"}.get(goal.get("type"), "frei"),
                      "bezug": names[ref] if ref is not None and 0 <= ref < len(names) else ""})  # fmt: skip
    return {"schritte": steps, "stand": time.strftime("%d.%m.%Y %H:%M", time.localtime(task.stat().st_mtime))}


def _r(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 2)


def boxes(clip: Clip, hz: float = 12.0) -> dict | None:
    """Kästen der verfolgten Gegenstände für die Anzeige: {"t", "b": je Zeitpunkt je Gegenstand [x, y, w, h, getragen] oder null, "fps", …}."""
    stem = result_stem(clip)
    f = None if stem is None else stem.with_name(f"{stem.name}_object.npz")
    if f is None or not f.exists():
        return None
    with np.load(f) as d:
        t, w, h, fps = d["t"], int(d["width"]), int(d["height"]), float(d["fps"])
        many = "obj_boxes" in d.files
        bx = d["obj_boxes"] if many else d["boxes"][:, None]
        st = d["obj_state"] if many else (d["state"][:, None] if "state" in d.files else np.zeros((len(t), 1)))
    keep = np.arange(0, len(t), max(1, int(round(fps / hz))))
    bx = bx[keep] / np.array([w, h, w, h])
    rows = [[None if not np.isfinite(b).all() or b[2] <= 0 else [*(round(float(v), 4) for v in b), int(s == -1)] for b, s in zip(B, S)]
            for B, S in zip(bx, st[keep])]  # fmt: skip
    return {"t": [round(float(x), 3) for x in t[keep]], "b": rows, "fps": fps, "breite": w, "hoehe": h}


@lru_cache(maxsize=8)
def _annotations(path: Path, mtime: float) -> dict:
    from vidlearn.video.evaluation import load_annotations

    return load_annotations(path)


def annotated(clip: Clip) -> list[dict] | None:
    """Schritte aus der Annotation des Nutzers (nur lesen) im Format der Korrekturen."""
    f = ANNOTATED.get(clip.group)
    if f is None or not f.exists():
        return None
    anns = _annotations(f, f.stat().st_mtime)
    hits = [n for n in anns if clip.name == n or clip.name.startswith(n + "_")]
    out = []
    for s in anns[max(hits, key=len)].steps if hits else []:
        if s.grasp is None or s.release is None:
            continue
        word, _, ref = (s.goal or "").split(",")[0].strip().partition(" ")
        goal = "auf" if word.lower() in ("auf", "in") else ("neben" if word.lower() in ("neben", "vor", "hinter", "links", "rechts") else "frei")
        out.append({"t_grasp": _r(s.grasp), "t_release": _r(s.release), "gegenstand": s.label or "", "ziel": goal, "bezug": ref if goal != "frei" else ""})
    return out or None


# ------------------------------------------------------------------------------------------------ Korrekturen
def rating_file(clip: Clip) -> Path:
    return HOME / f"{clip.group}_{clip.name}.json"


def load_rating(clip: Clip) -> dict | None:
    f = rating_file(clip)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def _point(p) -> dict | None:
    if not isinstance(p, dict):
        return None
    x, y, t = (float(p[k]) for k in ("x", "y", "t"))
    if not (0 <= x <= 1 and 0 <= y <= 1 and np.isfinite(t)):
        raise ValueError("Bildpunkt liegt außerhalb des Bildes")
    return {"x": round(x, 4), "y": round(y, 4), "t": round(t, 3)}


def clean(data: dict) -> dict:
    """Eingaben der Oberfläche prüfen und auf die bekannten Felder beschränken."""
    steps = []
    for s in data.get("schritte") or []:
        g, r = (None if s.get(k) is None else round(float(s[k]), 3) for k in ("t_grasp", "t_release"))
        if g is None or r is None or not (np.isfinite(g) and np.isfinite(r)) or r <= g:
            raise ValueError("Jeder Schritt braucht ein Greifen und ein späteres Ablegen")
        goal = s.get("ziel") if s.get("ziel") in GOALS else "frei"
        steps.append({"t_grasp": g, "t_release": r, "gegenstand": str(s.get("gegenstand") or "")[:80], "ziel": goal,
                      "bezug": "" if goal == "frei" else str(s.get("bezug") or "")[:80],
                      "von": int(s["von"]) if isinstance(s.get("von"), int) else None,
                      "greifpunkt": _point(s.get("greifpunkt")), "ablagepunkt": _point(s.get("ablagepunkt"))})  # fmt: skip
    steps.sort(key=lambda s: s["t_grasp"])
    table = data.get("tisch") or {}
    return {"version": VERSION, "schritte": steps, "fertig": bool(data.get("fertig")), "notiz": str(data.get("notiz") or "")[:2000],
            "tisch": {"kante": [_point(p) for p in (table.get("kante") or [])[:2]],
                      "person": table.get("person") if table.get("person") in ("unten", "oben", "links", "rechts") else None},
            "simulation": [str(x)[:40] for x in (data.get("simulation") or [])][:12]}  # fmt: skip


def save_rating(clip: Clip, data: dict) -> dict:
    """Korrektur speichern. Was die Maschine beim ersten Prüfen gesehen hat, bleibt dabei stehen – daran misst sich, ob sie dazulernt."""
    new = clean(data)
    old = load_rating(clip) or {}
    det = detected(clip)
    new["erkannt"] = old.get("erkannt") or (det["schritte"] if det else [])
    new["clip"], new["geaendert"] = clip.key, time.strftime("%Y-%m-%dT%H:%M:%S")
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = rating_file(clip).with_suffix(".tmp")
    tmp.write_text(json.dumps(new, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(rating_file(clip))
    return new


def match_steps(truth: list[dict], found: list[dict]) -> dict[int, int]:
    """Richtiger Schritt → erkannter Schritt mit der größten zeitlichen Überlappung, jeder höchstens einmal."""
    pairs = sorted(((min(a["t_release"], b["t_release"]) - max(a["t_grasp"], b["t_grasp"]), i, j) for i, a in enumerate(truth)
                    for j, b in enumerate(found) if b["t_grasp"] is not None and b["t_release"] is not None), reverse=True)  # fmt: skip
    out: dict[int, int] = {}
    for ov, i, j in pairs:
        if ov > 0 and i not in out and j not in out.values():
            out[i] = j
    return out


def mistakes(rating: dict) -> dict[str, int]:
    """Was der Mensch berichtigen musste, nach Fehlerart gezählt."""
    truth, found = rating["schritte"], rating.get("erkannt") or []
    m = match_steps(truth, found)
    out = {"Schritte": len(truth), "nicht erkannt": len(truth) - len(m), "zu viel erkannt": len(found) - len(m), "Greifen > 1 s daneben": 0,
           "Ablegen > 1 s daneben": 0, "falsches Ziel": 0}  # fmt: skip
    for i, j in m.items():
        a, b = truth[i], found[j]
        out["Greifen > 1 s daneben"] += abs(a["t_grasp"] - b["t_grasp"]) > TOL
        out["Ablegen > 1 s daneben"] += abs(a["t_release"] - b["t_release"]) > TOL
        out["falsches Ziel"] += a["ziel"] != b["ziel"]
    return out


def found_steps(truth: list[dict], found: list[dict]) -> int:
    """So viele richtige Schritte wurden gefunden (Greifen und Ablegen je höchstens 1 s daneben)."""
    return sum(max(abs(truth[i]["t_grasp"] - found[j]["t_grasp"]), abs(truth[i]["t_release"] - found[j]["t_release"])) <= TOL
               for i, j in match_steps(truth, found).items())  # fmt: skip


def finished() -> list[tuple[Clip, dict]]:
    """Fertig geprüfte Clips mit ihrer Korrektur."""
    out = []
    for c in list_clips().values():
        r = load_rating(c)
        if r and r["fertig"]:
            out.append((c, r))
    return out


# ------------------------------------------------------------------------------------------------ Lernen
def training_clips() -> list[dict]:
    """Geprüfte Clips als Trainingsclips der beiden Agenten (Format von understand.train._load). Clips, deren Zeiten schon annotiert sind,
    lernt das Netz aus der Annotation; sie fehlen hier."""
    import pickle

    from vidlearn.understand.apply import new_clip
    from vidlearn.understand.features import labels
    from vidlearn.video.hands import HandTrack
    from vidlearn.video.shots import shot_ranges

    out = []
    for c, r in finished():
        stem = OUT / f"{c.group}_{c.name}"
        looks, hand = stem.with_name(f"{stem.name}_blicke.pkl"), stem.with_name(f"{stem.name}_hands.npz")
        if c.group in ANNOTATED or not r["schritte"] or not looks.exists() or not hand.exists():
            continue
        track = HandTrack.load(hand)
        cuts = [float(x) for x in track.meta.get("cuts") or []]
        edges = [float(track.t[0]), *cuts, float(track.t[-1])]
        seen = pickle.load(open(looks, "rb"))  # eigene Datei (apply.looks)
        clip = new_clip(track.t, shot_ranges(list(zip(edges[:-1], edges[1:])), track.t), {w: seen[w] for w in ("qwen", "handlung")})
        clip["feat"]["tracks"], clip["feat"]["frames"] = [], np.arange(len(clip["feat"]["t"]))
        steps = [(s["t_grasp"], s["t_release"]) for s in r["schritte"]]
        clip.update(key=f"{c.group}:{c.name}", set=c.group, name=c.name, stem=c.name, ann=steps, lab=labels(clip["feat"], steps, None))
        out.append(clip)
    return out
