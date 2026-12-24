"""Mehrere unabhängige Beobachter (Idee des Nutzers, 24.12.): Wo sich verschiedene Verfahren einig sind, wurde die Stelle
verstanden; wo nicht, wird zurückgespult (inputs.py) – und bleibt es unklar, gilt sie als "nicht verstanden".

Beobachter, je mit Schritten (Greifen, Ablegen) und "hält" je Bild:
  regeln    greifzentrierte Verfolgung (SAM + Hände + YOLOE), heutige Pipeline
  tracker   älterer Zustands-Tracker (YOLOE-Orte + Hände)
  hand      Verstehens-Netz auf Händen und Objekt-Spuren
  zuschauer Verstehens-Netz nur auf den Blicken des Bild-Sprach-Modells (watch.py)
Die ersten drei teilen sich Hand- und Objekterkennung, der Zuschauer teilt mit ihnen nichts. Deshalb ist er bei jeder
Einigung Pflicht: Drei gleichartige Verfahren irren gemeinsam (3 × dasselbe Netz: "zwei einig" nur zu 33 % richtig).

  agree_labels  Einigkeit als Lehrer: Bild-Labels für unannotierte Clips, wo sich alle nötigen Beobachter einig sind
  confirm       welche anderen Beobachter bestätigen einen Schritt (beide Zeiten auf TOL)
  clip_status   je Schritt sicher/unsicher, je Clip verstanden/nicht verstanden"""
from __future__ import annotations

import numpy as np

TOL = 1.0  # zwei Beobachter meinen denselben Schritt, wenn Greifen und Ablegen je so nah liegen [s]
OBSERVERS = ("regeln", "tracker", "hand", "zuschauer")
TRACKER_DIRS = {"train": "data/from_video_nolabels", "test": "data/from_video_test_nolabels", "setb": "data/from_video_setb_nolabels",
                "yt": "data/eval_agenten/yt_zustaende", "reserve": "data/eval_agenten/yt_zustaende"}  # fmt: skip
SURE_HOLD, SURE_FREE = 0.7, 0.3  # so sicher muss der Zuschauer für ein Lehrer-Label sein
# Strengestufen (auf den eigenen Clips geprüft): so viele der drei anderen müssen "hält" bestätigen
LEVELS = {"mehrheit": 2, "alle": 3}


def near(a, b, tol: float = TOL) -> bool:
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


def clean(steps) -> list[list[float]]:
    """Nur Schritte mit beiden Zeiten."""
    return [[float(g), float(r)] for g, r in steps or [] if g is not None and r is not None and np.isfinite(g) and np.isfinite(r)]


# ------------------------------------------------------------------------------------------------ Einigkeit als Lehrer
def agree_labels(zuschauer: np.ndarray, others: list[np.ndarray], level: str = "mehrheit") -> np.ndarray:
    """y_hold je Bild: 1, wo der Zuschauer sicher "hält" sagt und LEVELS[level] der anderen zustimmen; 0, wo er sicher
    "frei" sagt und kein anderer widerspricht; sonst −1 (unbekannt, geht nicht in den Verlust ein)."""
    votes = np.sum([np.asarray(o) > 0.5 for o in others], 0)
    y = np.full(len(zuschauer), -1, np.float32)
    y[(zuschauer > SURE_HOLD) & (votes >= min(LEVELS[level], len(others)))] = 1
    y[(zuschauer < SURE_FREE) & (votes == 0)] = 0
    return y


# ------------------------------------------------------------------------------------------------ sicher / nicht verstanden
def confirm(step, others: dict[str, list]) -> list[str]:
    """Namen der Beobachter, die denselben Schritt sehen."""
    return [n for n, st in others.items() if any(near(step, s) for s in st)]


def clip_status(steps, others: dict[str, list], need: int, must: tuple[str, ...] = ()) -> dict:
    """Urteil über die Schritte eines Verfahrens. Schritt sicher: mindestens need andere bestätigen ihn, darunter alle aus
    must. Clip verstanden: es gibt Schritte, alle sind sicher, und keine zwei anderen Beobachter sind sich über einen
    weiteren Schritt einig, der hier fehlt."""
    steps = [list(s) for s in steps or []]
    rows = []
    for s in steps:
        who = confirm(s, others) if len(clean([s])) else []
        rows.append({"t_grasp": s[0], "t_release": s[1], "bestaetigt": who,
                     "sicher": len(who) >= need and all(m in who for m in must)})  # fmt: skip
    missing = []
    names = list(others)
    for i, a in enumerate(names):
        for s in others[a]:
            if any(near(s, x) for x in clean(steps)) or any(near(s, m) for m in missing):
                continue
            if any(near(s, x) for b in names[i + 1 :] for x in others[b]):
                missing.append(s)
    return {"schritte": rows, "uebersehen": missing, "verstanden": bool(rows) and all(r["sicher"] for r in rows) and not missing}


def understood(status: dict | None, name: str) -> bool:
    """Darf der Roboter aus diesem Clip lernen? Ohne Urteil: nein (nicht geprüft = nicht verstanden)."""
    s = (status or {}).get("clips", {}).get(name)
    return bool(s and s["verstanden"])
