"""Eingabe-Fassungen des Verstehens-Netzes: Hände/Objekte (bisher), der Zuschauer (Qwen, watch.py) oder beides.

  hand          wie bisher: Handspur, Objekt-Spuren, Aussehen
  plus          dazu die ersten beiden Blicke des Zuschauers (ganz, nah)
  nur           nur die ersten Blicke + Schnittmarken – teilt keine Eingabe mit "hand" (unabhängiger Beobachter)
  plus_dicht    dazu auch der Zurückspul-Blick (fein) über den ganzen Clip
  nur_dicht     nur der Zuschauer mit allen Blicken
  plus_gezielt  Zurückspul-Blick nur an den UNCLEAR_SHARE unklarsten Stellen (wo sich die Beobachter uneinig sind)
  plus_zufall   Gegenprobe: gleich viel zurückgespult, an zufälligen Stellen (dieselbe Maske, zeitlich verschoben)

Wo nicht zurückgespult wurde, fehlen die Werte (nach der Normierung 0) und eine eigene Spalte sagt das dem Netz. Die
Fassungen sind vorab festgelegt, nicht auf Ergebnisse abgestimmt."""
from __future__ import annotations

import copy
import zlib

import numpy as np

from vidlearn.understand.watch import FIRST, REWIND, load_watch

UNCLEAR_SHARE = 0.3  # Anteil der Zeit, der zurückgespult wird
UNCLEAR_PAD = 0.5  # um jede unklare Stelle mit zurückspulen [s]
# Fassung → (Hände/Objekte behalten?, Zurückspulen: None | "alles" | "gezielt" | "zufall")
VARIANTS = {"hand": (True, None), "plus": (True, None), "nur": (False, None), "plus_dicht": (True, "alles"),
            "nur_dicht": (False, "alles"), "plus_gezielt": (True, "gezielt"), "plus_zufall": (True, "zufall")}  # fmt: skip


def _at(t, look: dict) -> np.ndarray:
    """Blick auf dem Merkmalsraster."""
    return np.interp(t, look["t"], np.asarray(look["p"], float))


def disagreement(observers: list[np.ndarray]) -> np.ndarray:
    """Uneinigkeit je Bild: mittlerer paarweiser Abstand der Aussagen "hält" (0…1). Ein unentschlossener Beobachter
    (0,5) ist mit jedem halb uneinig – Unsicherheit und Widerspruch zählen damit im selben Maß."""
    X = np.stack(observers)
    n = len(X)
    return sum(np.abs(X[i] - X[j]) for i in range(n) for j in range(i)) / max(n * (n - 1) / 2, 1)


def unclear_mask(t: np.ndarray, observers: list[np.ndarray], share: float = UNCLEAR_SHARE) -> np.ndarray:
    """Die share unklarsten Bilder (Uneinigkeit, auf ±UNCLEAR_PAD ausgeweitet)."""
    u = disagreement(observers)
    k = int(round(UNCLEAR_PAD / max(float(np.median(np.diff(t))) if len(t) > 1 else 0.1, 1e-6)))
    u = np.lib.stride_tricks.sliding_window_view(np.pad(u, k, mode="edge"), 2 * k + 1).max(1)
    m = np.zeros(len(t), bool)
    m[np.argsort(-u, kind="stable")[: int(round(share * len(t)))]] = True
    return m


def rewind_mask(t, looks: dict, rule_hold: np.ndarray | None, mode: str, key: str = "") -> np.ndarray:
    if mode == "alles":
        return np.ones(len(t), bool)
    obs = [_at(t, looks[n]) for n in FIRST] + ([rule_hold] if rule_hold is not None else [])
    m = unclear_mask(t, obs)
    if mode == "zufall":
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        m = np.roll(m, int(rng.integers(len(t) // 4, max(3 * len(t) // 4, len(t) // 4 + 1))))
    return m


def watch_features(t, looks: dict, mask: np.ndarray | None) -> np.ndarray:
    """Merkmale des Zuschauers je Bild: ganz, nah, Mittel, vorhanden; mit mask dazu fein und zurückgespult."""
    a, b = (_at(t, looks[n]) for n in FIRST)
    cols = [a, b, (a + b) / 2, np.ones(len(t))]
    if mask is not None:
        cols += [np.where(mask, _at(t, looks[n]), np.nan) for n in REWIND] + [mask.astype(float)]
    return np.stack(cols, 1).astype(np.float32)


def hold_state(steps, t) -> np.ndarray:
    """0/1 je Bild aus Schritten (Greifen, Ablegen); offene Enden reichen bis zum Rand."""
    out = np.zeros(len(t))
    for g, r in steps or []:
        g = -np.inf if g is None or np.isnan(g) else g
        r = np.inf if r is None or np.isnan(r) else r
        out[(t >= g) & (t <= r)] = 1
    return out


def with_inputs(c: dict, variant: str, rule: list | None = None, looks: dict | None = None) -> dict:
    """Clip (train._load) mit den Eingaben der Fassung; rule = Schritte der Regeln (für die unklaren Stellen)."""
    keep, rewind = VARIANTS[variant]
    if variant == "hand":
        return c
    looks = looks if looks is not None else load_watch(c["set"], c["stem"])
    need = FIRST + (REWIND if rewind else ())
    missing = [n for n in need if n not in (looks or {})]
    if missing:
        raise SystemExit(f"Blicke fehlen für {c['key']}: {', '.join(missing)} – erst scripts/watch_videos.py")
    c = copy.copy(c)
    f = c["feat"] = dict(c["feat"])
    t = f["t"]
    mask = rewind_mask(t, looks, hold_state(rule, t) if rule is not None else None, rewind, c["key"]) if rewind else None
    X = watch_features(t, looks, mask)
    f["H"] = np.concatenate([f["H"], X], 1).astype(np.float32) if keep else X
    if not keep:
        f["ids"] = np.full_like(f["ids"], -1)
        c["emb"] = None
    return c
