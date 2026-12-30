"""Gelernte Relation: Wurde der Gegenstand *auf* etwas abgelegt oder frei bzw. neben etwas? (Statt der Regeln über Kästen im Bild.)

Das Video-Modell V-JEPA 2 hat das Ablegen ohnehin angesehen (action.py, Blicke "lang" und "kurz") und kennt aus dem Vortraining Handlungen wie
"etwas auf etwas stellen", "neben etwas legen", "stapeln". Hier lernt ein kleines Modell aus den annotierten Schritten, was seine 174
Handlungsklassen rund um das Ablegen bedeuten – Bildgeometrie, Masken und Schwellen sind nicht beteiligt, bewegte Kamera und Schrägsicht stören
deshalb kaum. Gemessen an ungesehenen Clips (30.12., gegen die Kästen-Regel): eigene 81 → 86 von 89 richtig (auf / nicht auf), YouTube
59 → 67 von 93 (beides nicht gesichert).

Das Modell ist eine Kernel-Regression (linear + RBF) mit geschlossener Lösung: Aus rund 230 Schritten lernt sie in Sekundenbruchteilen. Deshalb
liegen keine fertigen Gewichte, sondern die Beispiele im Modellordner (relation.pkl), und für jeden Clip wird ohne ihn selbst gelernt: für Set B
ohne ganz Set B, für YouTube ohne die Clips derselben Serie. So bleibt jede Auswertung ehrlich.

Welcher Gegenstand der Bezug ist, bestimmt weiter task/spec.py aus der Objekterkennung."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from vidlearn.understand import action

FILE = "relation.pkl"
CLASSES = ("free", "next_to", "on")
WINDOWS = (("lang", -0.8, 0.8), ("kurz", -0.6, 0.1), ("kurz", 0.1, 0.8))  # Blick, Zeit um das Ablegen [s]
RIDGE = 1.0
SHIFTS = (-0.4, -0.2, 0.0, 0.2, 0.4)  # gelernt und geurteilt wird an mehreren Zeiten um das Ablegen [s]: Die Ablegezeit ist nicht genauer
ANNOTATIONS = {"train": "Trainings_Videos/Annotations.xml", "test": "Test_Videos/Test_Annotations.xml",
               "setb": "Test_Videos_2/Test_Annotations_2.xml", "yt": "YouTube_Videos/Annotations_dev.xml"}  # fmt: skip
GOAL_FIX = {("TT6", 0): "auf Buch", ("TT16", 1): "neben Tasse, neben Teller"}  # vom Nutzer bestätigte Schreibfehler (Annotationen bleiben)


def features(looks: dict, t_release: float) -> np.ndarray:
    """Was V-JEPA 2 rund um das Ablegen sah: log-Wahrscheinlichkeit der Handlungsklassen je Fenster. looks: {Blick: {"t", "p"}}."""
    out = []
    for name, lo, hi in WINDOWS:
        t, p = np.asarray(looks[name]["t"], float), np.asarray(looks[name]["p"], float)
        k = (t >= t_release + lo) & (t <= t_release + hi)
        if not k.any():
            k = np.arange(len(t)) == int(np.abs(t - t_release).argmin())
        out.append(np.log(p[k].mean(0) + 1e-4))
    return np.concatenate(out).astype(np.float32)


def label(goals) -> int:
    """Klasse eines Ziels ({"on"}, {"next_to", "on"} …): auf vor neben vor frei."""
    return 2 if "on" in goals else 1 if "next_to" in goals else 0


def family(sset: str, stem: str) -> str:
    """Clips, die einander zu ähnlich sind, um einander zu beurteilen: Set B als Ganzes (fremdes Material), YouTube-Clips einer Serie."""
    return "setb" if sset == "setb" else "yt:" + re.sub(r"^YT\d+_", "", stem) if sset == "yt" else f"{sset}:{stem}"


def seen_release(steps: list, found: list) -> dict[int, float]:
    """{Schritt: Ablegezeit, die das Gremium fand}, soweit beide Zeiten auf 1 s stimmen. Gelernt wird an diesen Zeiten: In der Anwendung gibt
    es nur sie, und der Eindruck 0,3 s neben der annotierten Zeit ist schon ein etwas anderer."""
    from vidlearn.understand.train import match

    return {i: found[j][1] for i, j in match(steps, found).items()
            if None not in steps[i] and max(abs(a - b) for a, b in zip(steps[i], found[j])) <= 1}  # fmt: skip


def collect(clips: list[dict], found: dict | None = None) -> dict:
    """Beispiele aus annotierten (und geprüften) Clips: {"X", "y", "family"}. clips wie train._load; geprüfte Clips bringen ihre Ziele in
    "goals" mit (eine Menge je Schritt), die Ziele der übrigen stehen in den Annotationen. found: {(Set, Clip): Schritte des Gremiums}."""
    from vidlearn.video.evaluation import load_annotations, parse_goals

    anns = {s: load_annotations(Path(p)) for s, p in ANNOTATIONS.items() if Path(p).exists()}
    X, y, fam = [], [], []
    for c in clips:
        s, stem = c["set"], c["stem"]
        looks = (c.get("looks") or {}).get("handlung") or action.load_looks(s, stem)
        if not looks:
            continue
        if c.get("goals") is not None:
            steps, goals = [tuple(a) for a in c["ann"]], c["goals"]
        else:
            name = max((n for n in anns.get(s, {}) if stem == n or stem.startswith(n + "_")), key=len, default=None)
            if name is None:
                continue
            steps = [(q.grasp, q.release) for q in anns[s][name].steps]
            goals = [parse_goals(GOAL_FIX.get((name, i), q.goal)) for i, q in enumerate(anns[s][name].steps)]
        when = seen_release(steps, (found or {}).get((s, stem), []))
        for i, ((_, r), g) in enumerate(zip(steps, goals)):
            if r is not None and g:
                X += [features(looks, when.get(i, r) + d) for d in SHIFTS]
                y += [label(g)] * len(SHIFTS)
                fam += [family(s, stem)] * len(SHIFTS)
    return {"X": np.stack(X), "y": np.array(y), "family": np.array(fam)}


def scores(table: dict, Z: np.ndarray, without: str | None = None) -> np.ndarray:
    """Punkte je Klasse (CLASSES) für die Merkmale Z, gelernt aus der Tabelle ohne die Familie `without`."""
    use = table["family"] != without
    X, y = table["X"][use].astype(float), table["y"][use]
    mu, sd = X.mean(0), X.std(0) + 0.3
    A, B, d = (X - mu) / sd, (np.atleast_2d(Z) - mu) / sd, X.shape[1]
    kern = lambda P, Q: P @ Q.T / d + np.exp(-((P**2).sum(1)[:, None] + (Q**2).sum(1)[None] - 2 * P @ Q.T) / (2 * d))  # noqa: E731
    w = np.sqrt(len(y) / (len(CLASSES) * np.maximum(np.bincount(y, minlength=len(CLASSES)), 1)))[y]  # seltene Klassen zählen mehr
    return kern(B, A) @ np.linalg.solve(kern(A, A) + RIDGE * len(SHIFTS) * np.diag(1 / w), np.eye(len(CLASSES))[y] * 2 - 1)


def placed_on(table: dict, looks: dict, times, without: str | None = None) -> list[bool]:
    """Je Ablegezeit: wurde *auf* etwas abgelegt?"""
    if not len(times):
        return []
    Z = np.stack([features(looks, t + d) for t in times for d in SHIFTS])
    return [bool(k == 2) for k in scores(table, Z, without).reshape(len(times), len(SHIFTS), -1).mean(1).argmax(1)]
