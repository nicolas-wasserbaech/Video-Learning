"""Clips, erkannte Schritte und Annotationen für die Oberfläche.

Neue Videos lassen sich hier von Grund auf annotieren, ausgewertete berichtigen: wann gegriffen und abgelegt wurde, welcher Gegenstand es war
und wohin er kam. Aus einem fertigen Clip werden Labels für jedes Bild (training_clips) – viel mehr Lernsignal je Klick als eine Note.

Dateien: data/bewertung/<clip>.json (alles, was eingetragen wurde), data/bewertung/ausgabe/ (Auswertungen aus der Oberfläche) und, sobald ein
Clip fertig ist, Annotations.xml neben den Videos: dieselbe Excel-Tabelle wie die von Hand gepflegten, load_annotations liest sie. Nur für
Ordner ohne eigene Annotation; die Tabellen des Nutzers (ANNOTATED) werden nur gelesen. Die zurückgehaltene YouTube-Testhälfte (teilung.json)
ist gesperrt: Wer sie ansieht oder daraus lernt, kann mit ihr nicht mehr messen, wie gut das System auf fremden Videos ist."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from vidlearn.paths import DATA_DIR, ROOT

VERSION = 2
HOME = DATA_DIR / "bewertung"
OUT = HOME / "ausgabe"
NEW_VIDEOS = ROOT / "Bewertungs_Videos"
YOUTUBE = ROOT / "YouTube_Videos"
SUFFIXES = (".mp4", ".mov", ".m4v", ".webm", ".mkv")
GOALS = ("frei", "neben", "auf")
TIMES = ("t_grasp", "t_release")
MAX_CUTS = 500
TOL = 1.0  # so weit darf eine Zeit danebenliegen, bevor sie als Fehler zählt (wie in den Berichten) [s]
# Gruppe → (Überschrift, Ordner der Videos, Ordner mit vorhandenen Auswertungen – der erste mit Ergebnis gilt)
GROUPS = {
    "neu": ("Neue Videos", NEW_VIDEOS, ()),
    "reserve": ("YouTube, noch nicht annotiert", YOUTUBE / "reserve", ()),
    "yt": ("YouTube, annotiert", YOUTUBE, ("eval_rel2_yt", "eval_mass_yt")),
    "train": ("Eigene Trainingsclips", ROOT / "Trainings_Videos", ("eval_rel2_ohne/train", "eval_mass_ohne/train")),
    "test": ("Eigene Clips T1–T23", ROOT / "Test_Videos", ("eval_rel2_ohne/test", "eval_mass_ohne/test")),
    "setb": ("Eigene Clips TT1–TT16", ROOT / "Test_Videos_2", ("eval_rel2_ohne/setb", "eval_mass_ohne/setb")),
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


def _natural(name: str) -> list:
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", name)]


def list_clips() -> dict[str, Clip]:
    locked, out = set(locked_clips()), {}
    for group, (_, folder, _) in GROUPS.items():
        if folder.exists():
            for p in sorted(folder.iterdir(), key=lambda p: _natural(p.stem)):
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
    """Schritte aus der Annotation des Nutzers (nur lesen) im Format der Oberfläche."""
    f = ANNOTATED.get(clip.group)
    if f is None or not f.exists():
        return None
    anns = _annotations(f, f.stat().st_mtime)
    hits = [n for n in anns if clip.name == n or clip.name.startswith(n + "_")]
    out = []
    for s in anns[max(hits, key=len)].steps if hits else []:
        if s.grasp is None and s.release is None:
            continue
        goals = []
        for part in (s.goal or "").split(","):
            word, _, ref = part.strip().partition(" ")
            goal = "auf" if word.lower() in ("auf", "in") else ("neben" if word.lower() in ("neben", "vor", "hinter", "links", "rechts") else "frei")
            goals.append((goal, ref if goal != "frei" else ""))
        times = {"t_grasp": _r(s.grasp), "t_release": _r(s.release)}
        more = [{"ziel": z, "bezug": b} for z, b in goals[1:] if z != "frei"]
        out.append({**times, "unsichtbar": [k for k in TIMES if times[k] is None], "gegenstand": s.label or "",
                    "ziel": goals[0][0], "bezug": goals[0][1], "dazu": more[0] if more else None})  # fmt: skip
    return out or None


@lru_cache(maxsize=64)
def _scenes(video: Path, mtime: float) -> tuple[float, ...]:
    from vidlearn.video.shots import detect_shots

    return tuple(round(a, 2) for a, _ in detect_shots(video)[1:])


def cuts(clip: Clip) -> list[float]:
    """Vorschlag für die Schnitte [s]: aus der Auswertung, sonst neu gesucht (nur Prozessor, einige Sekunden)."""
    stem = result_stem(clip)
    hand = None if stem is None else stem.with_name(f"{stem.name}_hands.npz")
    if hand is not None and hand.exists():
        from vidlearn.video.hands import HandTrack

        return [round(float(x), 2) for x in HandTrack.load(hand).meta.get("cuts") or []]
    return list(_scenes(clip.video, clip.video.stat().st_mtime))


def known_names() -> list[str]:
    """Bisher verwendete Namen von Gegenständen, häufige zuerst – damit dasselbe Ding überall gleich heißt."""
    n: Counter = Counter()
    for f in ANNOTATED.values():
        if f.exists():
            n.update(s.label.split(",")[0].strip() for a in _annotations(f, f.stat().st_mtime).values() for s in a.steps if s.label)
    for r in _ratings().values():
        n.update(x for s in r["schritte"] for x in (s["gegenstand"], s["bezug"]))
    return [k for k, _ in n.most_common(200) if k]


# ------------------------------------------------------------------------------------------------ Annotieren und berichtigen
def rating_file(clip: Clip) -> Path:
    return HOME / f"{clip.group}_{clip.name}.json"


def load_rating(clip: Clip) -> dict | None:
    f = rating_file(clip)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def _ratings(group: str | None = None) -> dict[str, dict]:
    """Alles Eingetragene nach Clip-Schlüssel, auch wenn das Video inzwischen woanders liegt."""
    out = {}
    for f in sorted(HOME.glob("*.json")) if HOME.exists() else []:
        r = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(r, dict) and "clip" in r and (group is None or r["clip"].startswith(group + ":")):
            out[r["clip"]] = r
    return out


def _point(p) -> dict | None:
    if not isinstance(p, dict):
        return None
    x, y, t = (float(p[k]) for k in ("x", "y", "t"))
    if not (0 <= x <= 1 and 0 <= y <= 1 and np.isfinite(t)):
        raise ValueError("Bildpunkt liegt außerhalb des Bildes")
    return {"x": round(x, 4), "y": round(y, 4), "t": round(t, 3)}


def clean(data: dict) -> dict:
    """Eingaben der Oberfläche prüfen und auf die bekannten Felder beschränken. Eine Zeit darf fehlen, solange noch annotiert wird; ist der
    Augenblick im Video nicht zu sehen (Schnitt, Ende), steht sie in "unsichtbar". Fertig wird ein Clip erst ohne Lücken (gaps)."""
    steps = []
    for s in data.get("schritte") or []:
        g, r = (None if s.get(k) is None else round(float(s[k]), 3) for k in TIMES)
        if (g is None and r is None) or not all(x is None or np.isfinite(x) for x in (g, r)) or (None not in (g, r) and r <= g):
            raise ValueError("Jeder Schritt braucht ein Greifen und ein späteres Ablegen")
        goal, more = s.get("ziel") if s.get("ziel") in GOALS else "frei", s.get("dazu")
        hidden = [k for k, x in zip(TIMES, (g, r)) if x is None and k in (s.get("unsichtbar") or [])]
        steps.append({"t_grasp": g, "t_release": r, "unsichtbar": hidden, "gegenstand": str(s.get("gegenstand") or "")[:80], "ziel": goal,
                      "bezug": "" if goal == "frei" else str(s.get("bezug") or "")[:80],
                      "dazu": {"ziel": more["ziel"], "bezug": str(more.get("bezug") or "")[:80]}
                      if goal != "frei" and isinstance(more, dict) and more.get("ziel") in GOALS[1:] else None,
                      "von": int(s["von"]) if isinstance(s.get("von"), int) else None,
                      "greifpunkt": _point(s.get("greifpunkt")), "ablagepunkt": _point(s.get("ablagepunkt"))})  # fmt: skip
    steps.sort(key=lambda s: s["t_grasp"] if s["t_grasp"] is not None else s["t_release"])
    if data.get("fertig") and (g := gaps(steps)):
        raise ValueError("Noch nicht vollständig: " + ", ".join(g[:3]))
    table, cut = data.get("tisch") or {}, data.get("schnitte")
    cut = None if cut is None else sorted({round(float(x), 2) for x in cut[:MAX_CUTS] if np.isfinite(float(x)) and float(x) > 0})
    return {"version": VERSION, "schritte": steps, "schnitte": cut, "fertig": bool(data.get("fertig")), "notiz": str(data.get("notiz") or "")[:2000],
            "tisch": {"kante": [_point(p) for p in (table.get("kante") or [])[:2]],
                      "person": table.get("person") if table.get("person") in ("unten", "oben", "links", "rechts") else None},
            "simulation": [str(x)[:40] for x in (data.get("simulation") or [])][:12]}  # fmt: skip


def gaps(steps: list[dict]) -> list[str]:
    """Was zu einer vollständigen Annotation noch fehlt (seite.html, luecken() prüft dasselbe)."""
    if not steps:
        return ["kein Schritt eingetragen"]
    out = []
    for i, s in enumerate(steps, 1):
        out += [f"Schritt {i}: {n} fehlt" for k, n in zip(TIMES, ("Greifen", "Loslassen")) if s[k] is None and k not in s["unsichtbar"]]
        if not s["gegenstand"]:
            out.append(f"Schritt {i}: Gegenstand fehlt")
        if s["t_release"] is not None:  # wohin er kam, ist sonst nicht zu sehen
            out += [f"Schritt {i}: {z['ziel']} was?" for z in (s, s["dazu"]) if z and z["ziel"] != "frei" and not z["bezug"]]
    return out


def save_rating(clip: Clip, data: dict) -> dict:
    """Speichern, bei fertigen Clips auch in die Annotationstabelle. Was die Maschine zuerst gesehen hat, bleibt dabei stehen – daran misst sich,
    ob sie dazulernt; None = noch nicht ausgewertet."""
    new = clean(data)
    old = load_rating(clip) or {}
    det = detected(clip)
    new["erkannt"] = old["erkannt"] if old.get("erkannt") is not None else (det["schritte"] if det else None)
    new["clip"], new["geaendert"] = clip.key, time.strftime("%Y-%m-%dT%H:%M:%S")
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = rating_file(clip).with_suffix(".tmp")
    tmp.write_text(json.dumps(new, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(rating_file(clip))
    return {**new, "hinweis": write_table(clip.group)}


# ------------------------------------------------------------------------------------------------ Annotationstabelle
_TABLE_LOCK = threading.Lock()


def table_file(group: str) -> Path | None:
    """Tabelle, die die Oberfläche für diese Gruppe schreibt; None, wo der Nutzer seine eigene pflegt."""
    return None if group in ANNOTATED else GROUPS[group][1] / "Annotations.xml"


def to_annotation(name: str, r: dict):
    from vidlearn.video.evaluation import Annotation, AnnStep

    def goal(s) -> str:
        if s["t_release"] is None:
            return ""
        return ", ".join("frei" if z["ziel"] == "frei" else f"{z['ziel']} {z['bezug'].replace(',', ' ')}" for z in (s, s["dazu"]) if z)

    steps = [AnnStep(s["t_grasp"], s["t_release"], goal(s), s["gegenstand"]) for s in r["schritte"]]
    return Annotation(name, steps[0].grasp, steps[0].release, steps[0].label, steps[0].goal, steps,
                      None if r["schnitte"] is None else len(r["schnitte"]), r["notiz"] or None)  # fmt: skip


def write_table(group: str) -> str | None:
    """Fertige Clips der Gruppe als Annotations.xml neben die Videos schreiben. Zeilen, die jemand selbst ergänzt hat, bleiben erhalten; wurde die
    Datei von außen geändert, liegt der alte Stand als Annotations_vorher_<Zeit>.xml daneben. Gibt einen Hinweis zurück, wenn es nicht ging."""
    from vidlearn.video.evaluation import annotation_table, load_annotations

    f, rated = table_file(group), {k.split(":", 1)[1]: r for k, r in _ratings(group).items()}
    if f is None or not rated:
        return None
    with _TABLE_LOCK:
        marks = HOME / "tabellen" / f"{group}.txt"  # Prüfsumme dessen, was zuletzt von hier geschrieben wurde
        rows = {n: to_annotation(n, r) for n, r in rated.items() if r["fertig"]}
        try:
            if f.exists():
                rows |= {n: a for n, a in load_annotations(f).items() if n not in rated}
            elif not rows:
                return None
            text = annotation_table(rows[n] for n in sorted(rows, key=_natural)).encode("utf-8")
            if f.exists() and f.read_bytes() == text:
                return None
            if f.exists() and (not marks.exists() or marks.read_text() != _digest(f)):
                shutil.copy2(f, f.with_name(f"Annotations_vorher_{time.strftime('%Y%m%d_%H%M%S')}.xml"))
            tmp = f.with_name(f".{f.name}.teil")
            tmp.write_bytes(text)
            tmp.replace(f)
        except (OSError, ValueError, SyntaxError) as e:  # in Excel geöffnet bzw. dort unlesbar geändert
            why = "Ist sie in Excel geöffnet?" if isinstance(e, OSError) else f"Sie ist nicht lesbar ({e})."
            return f"Gespeichert, aber die Tabelle {f.name} ließ sich nicht aktualisieren. {why}"
        marks.parent.mkdir(parents=True, exist_ok=True)
        marks.write_text(_digest(f))
    return None


def match_steps(truth: list[dict], found: list[dict]) -> dict[int, int]:
    """Richtiger Schritt → erkannter Schritt mit der größten zeitlichen Überlappung, jeder höchstens einmal."""
    g, r = (lambda s: -np.inf if s["t_grasp"] is None else s["t_grasp"]), (lambda s: np.inf if s["t_release"] is None else s["t_release"])
    pairs = sorted(((min(r(a), r(b)) - max(g(a), g(b)), i, j) for i, a in enumerate(truth) for j, b in enumerate(found)
                    if b["t_grasp"] is not None and b["t_release"] is not None), reverse=True)  # fmt: skip
    out: dict[int, int] = {}
    for ov, i, j in pairs:
        if ov > 0 and i not in out and j not in out.values():
            out[i] = j
    return out


def mistakes(rating: dict) -> dict[str, int]:
    """Was die Maschine falsch hatte, nach Fehlerart gezählt; leer, solange sie den Clip nicht ausgewertet hat."""
    if rating.get("erkannt") is None:
        return {}
    truth, found = rating["schritte"], rating["erkannt"]
    m = match_steps(truth, found)
    out = {"Schritte": len(truth), "nicht erkannt": len(truth) - len(m), "zu viel erkannt": len(found) - len(m), "Greifen > 1 s daneben": 0,
           "Ablegen > 1 s daneben": 0, "falsches Ziel": 0}  # fmt: skip
    for i, j in m.items():
        a, b = truth[i], found[j]
        out["Greifen > 1 s daneben"] += a["t_grasp"] is not None and abs(a["t_grasp"] - b["t_grasp"]) > TOL
        if a["t_release"] is not None:
            out["Ablegen > 1 s daneben"] += abs(a["t_release"] - b["t_release"]) > TOL
            out["falsches Ziel"] += b["ziel"] not in {z["ziel"] for z in (a, a.get("dazu")) if z}
    return out


def finished() -> list[tuple[Clip, dict]]:
    """Fertig annotierte bzw. geprüfte Clips mit dem, was eingetragen wurde."""
    out = []
    for c in list_clips().values():
        r = load_rating(c)
        if r and r["fertig"]:
            out.append((c, r))
    return out


# ------------------------------------------------------------------------------------------------ Lernen
def learnable(clip: Clip) -> bool:
    """Bringt dieser fertige Clip dem Netz etwas Neues? Was der Nutzer selbst annotiert hat, lernt es schon aus dessen Tabelle."""
    return clip.group not in ANNOTATED


def looked_at(clip: Clip) -> bool:
    """Hat die Maschine den Clip schon angesehen (Eindrücke der Agenten und Handspur aus der Oberfläche)? Ohne das kann sie nicht daraus lernen."""
    return all((OUT / f"{clip.group}_{clip.name}{e}").exists() for e in ("_blicke.pkl", "_hands.npz"))


def training_clips() -> list[dict]:
    """Fertige Clips als Trainingsclips der beiden Agenten (Format von understand.train._load). Clips, deren Zeiten schon annotiert sind,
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
        if not learnable(c) or not looked_at(c):
            continue
        track = HandTrack.load(hand)
        cuts = [float(x) for x in track.meta.get("cuts") or []]
        edges = [float(track.t[0]), *cuts, float(track.t[-1])]
        seen = pickle.load(open(looks, "rb"))  # eigene Datei (apply.looks)
        clip = new_clip(track.t, shot_ranges(list(zip(edges[:-1], edges[1:])), track.t), {w: seen[w] for w in ("qwen", "handlung")})
        clip["feat"]["tracks"], clip["feat"]["frames"] = [], np.arange(len(clip["feat"]["t"]))
        steps = [(s["t_grasp"], s["t_release"]) for s in r["schritte"]]
        words = {"frei": "free", "neben": "next_to", "auf": "on"}
        clip["goals"] = [{words[z["ziel"]] for z in (s, s["dazu"]) if z} for s in r["schritte"]]
        clip.update(key=f"{c.group}:{c.name}", set=c.group, name=c.name, stem=c.name, ann=steps, lab=labels(clip["feat"], steps, None))
        out.append(clip)
    return out
