"""Drehbuch: erst das ganze Video ansehen und festhalten, *welche Gegenstände in welcher Reihenfolge* gegriffen werden – danach
Hand und Objekte suchen und verfolgen (Idee des Nutzers, 26.12.).

Wann gegriffen und abgelegt wird, weiß das Gremium schon aus dem ganzen Video (understand/apply.py). Hier sieht das lokale
Bild-Sprach-Modell zu jedem dieser Schritte drei Bilder (kurz vor dem Greifen, unterwegs, kurz nach dem Ablegen) und nennt den
bewegten Gegenstand. Daraus entstehen die Begriffe für die Objekterkennung.

Vorher sollte das Modell alle bewegten Objekte eines Clips auf einmal aufzählen (vlm.name_objects). Bei vielen Schritten geriet es
ins Wiederholen, die Antwort war unlesbar, und gesucht wurde ersatzweise ein Zauberwürfel – so in 8 von 15 YouTube-Clips.

Der Antwortanfang ist vorgegeben (JSON), sonst umschreibt das Modell statt zu benennen; Beispielwörter in der Frage tauchen in den
Antworten auf ("mug", "plate"), deshalb nennt sie keine. Alles läuft lokal (video/vlm.py)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

STORY_VERSION = 1
BEFORE, AFTER = 0.4, 0.5  # Bilder vor dem Greifen bzw. nach dem Ablegen [s]
CROP_HALF = 0.3  # Ausschnitt um die Bewegung [längste Bildseite]
MAX_TERMS = 5  # Begriffe je Gegenstand
QUESTION = (
    "Three moments of a video: image 1 just before a hand picks up an object, image 2 while the hand carries it, image 3 after it was "
    'put down. What is the object that the hand moves? Reply with JSON with the keys "color" and "object" (the name of this kind of '
    "object in one or two words)."
)
PREFIX = '{"color": "'
NO_OBJECT = {"hand", "arm", "finger", "fingers", "person", "table", "none", "nothing", "object", "unknown", "thing", ""}


def step_frames(video: str | Path, steps: list[tuple[float, float]], side: int = 1280) -> list[list[np.ndarray]]:
    """Je Schritt (Greifen, Ablegen) drei RGB-Bilder: davor, unterwegs, danach (fehlt eines am Videoende, die übrigen)."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    out = []
    for g, r in steps:
        ims = []
        for t in (g - BEFORE, 0.5 * (g + r), r + AFTER):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0.0) * 1000)
            ok, im = cap.read()
            if ok:
                s = min(1.0, side / max(im.shape[:2]))
                im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
                ims.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        out.append(ims)
    cap.release()
    return out


def read_name(text: str) -> tuple[str, str] | None:
    """Fortsetzung von PREFIX (z. B. 'red", "object": "mug"}') → (Farbe, Gegenstand); None ohne brauchbaren Namen."""
    m = re.search(r'"object"\s*:\s*"([^"]+)', text)
    noun = " ".join(re.sub(r"[^a-z' -]", " ", m.group(1).lower()).split()) if m else ""
    color = " ".join(re.sub(r"[^a-z -]", " ", text.split('"')[0].lower()).split())
    color = "" if color in ("none", "unknown", "transparent", "multicolored", "multi-colored") else color
    if color and noun.startswith(color + " "):
        noun = noun[len(color) + 1 :]
    return None if noun in NO_OBJECT else (color, noun)


def tell(video: str | Path, steps: list[tuple[float, float]], ask) -> list[dict]:
    """Gegenstand je Schritt: {"t_grasp", "t_release", "names": [[Farbe, Name, Sicherheit], …]}, sicherste Antwort zuerst. Gefragt wird mit
    dem ganzen Bild und mit dem Ausschnitt um die Bewegung. ask(Bilderlisten, Frage, Antwortanfang) → [(Text, Sicherheit)]."""
    from vidlearn.understand.watch import motion_crop

    frames = step_frames(video, steps)
    use = [k for k, f in enumerate(frames) if len(f) >= 2]
    full = ask([frames[k] for k in use], QUESTION, PREFIX) if use else []
    near = ask([motion_crop(frames[k], CROP_HALF) for k in use], QUESTION, PREFIX) if use else []
    out = [{"t_grasp": float(g), "t_release": float(r), "names": []} for g, r in steps]
    for k, a, b in zip(use, full, near):
        got = [(read_name(text), float(p)) for text, p in (a, b)]
        out[k]["names"] = [[n[0], n[1], round(p, 3)] for n, p in sorted(got, key=lambda x: -x[1]) if n is not None]
    return out


def _full(color: str, noun: str) -> str:
    return f"{color} {noun}".strip()


def prompt_from_story(story: list[dict], known: str | None = None) -> tuple[str | None, list[int | None]]:
    """(Prompt für die Objekterkennung, Begriffsgruppe je Schritt). Schritte mit gleichem Namen teilen sich eine Gruppe; die zweite
    Antwort eines Schritts liefert Umschreibungen. Der Name ohne Farbe kommt nur dazu, wenn er zu genau einer Gruppe gehört. known: Prompt der Aufzählung für den ganzen Clip
    (vlm.prompt_from_answer) – dessen Umschreibungen ergänzen eine Gruppe, die denselben Gegenstand nennt."""
    groups: list[dict] = []
    owner: list[int | None] = []
    for s in story:
        if not s["names"]:
            owner.append(None)
            continue
        c, n, _ = s["names"][0]
        name = _full(c, n)
        k = next((i for i, g in enumerate(groups) if g["name"].rstrip("s") == name.rstrip("s")), None)  # (Mehrzahl = dasselbe)
        if k is None:
            k = len(groups)
            groups.append({"name": name, "terms": [name], "nouns": [n]})
        g = groups[k]
        for c2, n2, _ in s["names"][1:]:
            if c2 and c and c2 != c and n2 != n:
                continue  # andere Farbe und anderer Name = ein anderer Gegenstand im Bild (TT4: "green mug" zu "blue box")
            g["terms"] += [_full(c2, n2)] if c2 == c else []
            g["nouns"].append(n2)
        owner.append(k)
    if not groups:
        return None, owner
    names = {g["name"] for g in groups}
    extra = [[x.strip() for x in part.split(",") if x.strip()] for part in (known or "").split("/")]
    parts = []
    for i, g in enumerate(groups):
        terms = [g["name"]] + [t for t in g["terms"] if t not in names]
        others = {n for j, h in enumerate(groups) if j != i for n in h["nouns"]}
        own = [n for n in g["nouns"] if n not in others]
        terms += own + [x for part in extra if set(part) & set(own) for x in part if x not in others]
        parts.append(",".join(list(dict.fromkeys(terms))[:MAX_TERMS]))
    return " / ".join(parts), owner


def storyboard(video: str | Path, steps: list[tuple[float, float]], cache: Path | None = None, vlm=None, redo: bool = False) -> list[dict] | None:
    """Drehbuch eines Videos (tell), zwischengespeichert als <name>_drehbuch.json; None ohne lokales Bild-Sprach-Modell."""
    from vidlearn.video.vlm import DEFAULT_VLM, LocalVLM, vlm_available

    key = {"version": STORY_VERSION, "model": DEFAULT_VLM, "schritte": [[round(float(g), 3), round(float(r), 3)] for g, r in steps]}
    if cache is not None and cache.exists() and not redo:
        data = json.loads(cache.read_text(encoding="utf-8"))
        if all(data.get(k) == v for k, v in key.items()):
            return data["drehbuch"]
    if vlm is None and not vlm_available():
        return None
    own = vlm is None
    vlm = vlm or LocalVLM()
    try:
        story = tell(video, steps, vlm.complete)
    finally:
        if own:
            vlm.close()
    if cache is not None:
        cache.write_text(json.dumps({**key, "drehbuch": story}, indent=1, ensure_ascii=False), encoding="utf-8")
    return story
