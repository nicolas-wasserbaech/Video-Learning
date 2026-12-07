"""Ensemble-Warnsignal: Uneinigkeit mehrerer Policies als Maß dafür, wie neu eine Lage für sie ist.

Je Lauf gibt es drei Fähigkeits-Policies (Trainings-Seeds s0–s2, gleiche Daten). Weichen ihre Pläne für dieselbe Lage
stark voneinander ab, liegt die Lage außerhalb dessen, was die Daten festlegen. Dazu kommt eine Eingangsprüfung: wie
weit ein Merkmal außerhalb des in den Trainingsdaten gesehenen Bereichs liegt (0,1–99,9 %-Quantil, in Standard-
abweichungen; hätte den Einzelwürfel-Fehler der Merkmale v2 – Ausdehnung 0, −6,7 σ – direkt mit Namen gemeldet). Ein
fester Abstand zum Mittelwert taugt dafür nicht: die Trainingsdaten selbst reichen bei obj_dyaw bis 15 σ, bei obj_z bis
10 σ (lange Ausläufer), normale Szenen lägen dann ständig „außerhalb“.

Nur Messung: Die ausgeführte Policy plant genau wie ohne Signal (gleiches Startrauschen aus ihrem Generator); die
anderen Policies bekommen dieselben Merkmale und **dasselbe Startrauschen**, damit nur die Uneinigkeit der Modelle zählt,
nicht die der Stichprobe. Was der Roboter bei einer Warnung tun soll, ist nicht festgeschrieben (learn-not-hardcode).
Grenze: Die Seeds unterscheiden sich nur in Startgewichten und Datenreihenfolge – sie können gemeinsam sicher falsch
liegen; die Uneinigkeit unterschätzt Neuheit eher, deshalb die Eingangsprüfung dazu.

    chunk_disagreement   paarweiser Abstand der geplanten Positionen [cm], Greifer- und Gierwinkel-Uneinigkeit
    feature_range        gesehener Bereich je Merkmal (Quantile), wird beim Training in der Policy gespeichert
    feature_z            größte Überschreitung dieses Bereichs in σ + Merkmalsname
    EnsembleMonitor      misst je Neuplanung, fasst je Episode zusammen
    auc, calibrate, warn_stats, signal_report   Auswertung: sagt das Signal Fehlschläge voraus?
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vidlearn.learn.features import feature_names, wrap

WARN_QUANTILE = 0.95  # Schwelle = dieses Quantil des Signals in gelungenen Episoden auf Zufallsszenen (Fehlalarme ≈ 5 %)
RANGE_Q = 0.001  # gesehener Merkmalsbereich = [RANGE_Q, 1 − RANGE_Q]-Quantil der Trainingsmerkmale
OOD_SIGMA = 1.0  # Eingangsprüfung im Bericht: Merkmal mehr als so viele σ außerhalb des gesehenen Bereichs
SCORES = ("d_first", "d_max", "d_mean", "d_p90", "rel_max", "grip", "z_max")  # Kennzahlen je Episode (d_first: erste
# Planung, bevor etwas passiert ist – die übrigen schließen auch die Zeit nach einem Fehler ein)


def chunk_disagreement(chunks: np.ndarray) -> tuple[float, float, float, float]:
    """chunks (M, k, 5) der M Policies für dieselbe Lage (relativ zum TCP, wie Policy.predict) → (mittlerer paarweiser
    Positionsabstand [cm], Anteil der Zeilen ohne einstimmigen Greifer, mittlerer paarweiser Gierwinkel-Unterschied [°],
    mittlere Planweite [cm] = Abstand der letzten Zeile vom TCP)."""
    c = np.asarray(chunks, float)
    m = len(c)
    pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
    if not pairs:
        return 0.0, 0.0, 0.0, float(100 * np.linalg.norm(c[0, -1, :3]))
    d = np.mean([np.linalg.norm(c[i, :, :3] - c[j, :, :3], axis=-1).mean() for i, j in pairs])
    yaw = np.mean([np.abs(wrap(c[i, :, 3] - c[j, :, 3])).mean() for i, j in pairs])
    closed = c[:, :, 4] > 0.5
    grip = float(np.mean(closed.any(0) != closed.all(0)))
    ext = float(np.mean(np.linalg.norm(c[:, -1, :3], axis=-1)))
    return float(100 * d), grip, float(np.degrees(yaw)), 100 * ext


def feature_range(x: np.ndarray, q: float = RANGE_Q) -> list:
    """Gesehener Bereich je Merkmal: [[unteres Quantil …], [oberes Quantil …]] (JSON-fähig, für Policy.meta)."""
    lo, hi = np.quantile(np.asarray(x, np.float64), [q, 1 - q], axis=0)
    return [lo.astype(float).tolist(), hi.astype(float).tolist()]


def feature_z(policy, feats: np.ndarray, x_range=None) -> tuple[float, str]:
    """Größte Überschreitung des gesehenen Merkmalsbereichs (x_range, sonst policy.meta["x_range"]) in Standard-
    abweichungen der Trainingsdaten (0 = innerhalb) und der Name des Merkmals. Ohne bekannten Bereich: größter Betrag
    der normierten Merkmale (Abstand zum Mittelwert)."""
    f = np.asarray(feats, float)
    rng = x_range if x_range is not None else (policy.meta or {}).get("x_range")
    if rng is not None:
        lo, hi = np.asarray(rng[0], float), np.asarray(rng[1], float)
        z = np.maximum(0.0, np.maximum(f - hi, lo - f)) / policy.x_std
    else:
        z = np.abs((f - policy.x_mean) / policy.x_std)
    i = int(np.argmax(z))
    names = feature_names(policy.cfg.features)
    return float(z[i]), names[i] if i < len(names) else str(i)


class EnsembleMonitor:
    """Neben der ausgeführten Policy die übrigen Policies desselben Laufs befragen (gleiche Merkmale, gleiches
    Startrauschen) und ihre Uneinigkeit über die ersten k geplanten Schritte (Standard: exec_steps) festhalten."""

    def __init__(self, others: list, k: int | None = None, x_range=None):
        self.others = list(others)
        self.k = k
        self.x_range = x_range  # gesehener Merkmalsbereich, falls die Policy ihn nicht mitbringt (ältere Dateien)
        self.reset()

    def reset(self) -> None:
        self.d, self.grip, self.yaw, self.ext, self.z, self.t = [], [], [], [], [], []
        self.z_feat = None

    def plan(self, policy, features, generator, t: int) -> np.ndarray:
        """Chunk der ausgeführten Policy (genau wie policy.predict(f, generator)) und nebenbei die Messung.
        features(version) → Merkmalsvektor der aktuellen Lage in der Merkmalsversion einer Policy."""
        feats = {}

        def f_of(pol):
            v = pol.cfg.features
            if v not in feats:
                feats[v] = features(v)
            return feats[v]

        noise = policy.draw_noise(1, generator)
        chunk = policy.predict(f_of(policy)[None], noise=noise)[0]
        chunks = [chunk]
        for q in self.others:
            same = q.cfg.head == policy.cfg.head and q.cfg.horizon == policy.cfg.horizon
            chunks.append(q.predict(f_of(q)[None], noise=noise if same else None)[0])
        k = self.k or policy.cfg.exec_steps
        h = min(len(c) for c in chunks)
        d, grip, yaw, ext = chunk_disagreement(np.stack([c[: min(k, h)] for c in chunks]))
        z, name = feature_z(policy, f_of(policy), self.x_range)
        if not self.z or z > max(self.z):
            self.z_feat = name
        self.d.append(d)
        self.grip.append(grip)
        self.yaw.append(yaw)
        self.ext.append(ext)
        self.z.append(z)
        self.t.append(int(t))
        return chunk

    def summary(self) -> dict:
        """Kennzahlen der Episode (d in cm) und die Verläufe (gerundet) für spätere Auswertungen."""
        if not self.d:
            return {"n": 0}
        d, ext = np.asarray(self.d), np.asarray(self.ext)
        rel = d / (ext + 1.0)  # Uneinigkeit relativ zur Planweite (+1 cm, damit Stillstand nicht explodiert)
        return {"n": len(d), "d_mean": round(float(d.mean()), 3), "d_max": round(float(d.max()), 3),
                "d_p90": round(float(np.quantile(d, 0.9)), 3), "d_first": round(float(d[0]), 3),
                "rel_max": round(float(rel.max()), 3), "grip": round(float(np.mean(self.grip)), 3),
                "yaw": round(float(np.mean(self.yaw)), 2), "z_max": round(float(max(self.z)), 2), "z_feat": self.z_feat,
                "series": {"t": self.t, "d": [round(float(x), 2) for x in d], "ext": [round(float(x), 1) for x in ext],
                           "z": [round(float(x), 1) for x in self.z]}}  # fmt: skip


def load_monitor(acting_path: str | Path, paths: list, range_path: str | Path | None = None) -> EnsembleMonitor | None:
    """Monitor mit allen Policies aus `paths` außer der ausgeführten (Vergleich über den aufgelösten Pfad).
    range_path: JSON {"lo": […], "hi": […]} mit dem gesehenen Merkmalsbereich für Policies ohne meta["x_range"]."""
    import json

    from vidlearn.learn.policy import Policy

    me = Path(acting_path).resolve()
    others = [Policy.load(p) for p in paths if Path(p).resolve() != me]
    rng = None
    if range_path:
        d = json.loads(Path(range_path).read_text(encoding="utf-8"))
        rng = [d["lo"], d["hi"]]
    return EnsembleMonitor(others, x_range=rng) if others else None


# ---------------------------------------------------------------------------------------------- Auswertung
def auc(scores, positives) -> float | None:
    """Fläche unter der ROC-Kurve: Wahrscheinlichkeit, dass ein zufälliges positives Beispiel (Fehlschlag) einen
    höheren Wert hat als ein negatives (Bindungen zählen halb). None, wenn eine Klasse fehlt."""
    s, p = np.asarray(scores, float), np.asarray(positives, bool)
    if p.all() or not p.any():
        return None
    a, b = s[p], s[~p]
    gt = (a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()
    return float(gt / (len(a) * len(b)))


def _score(ep: dict, key: str) -> float | None:
    w = ep.get("warn") or {}
    return w.get(key) if w.get("n") else None


def calibrate(episodes: list[dict], key: str = "d_max", q: float = WARN_QUANTILE) -> float | None:
    """Schwelle aus gelungenen Episoden (Zufallsszenen = Trainingsverteilung): q-Quantil des Signals."""
    vals = [_score(e, key) for e in episodes if e.get("success")]
    vals = [v for v in vals if v is not None]
    return float(np.quantile(vals, q)) if vals else None


def warn_stats(episodes: list[dict], thr: float, key: str = "d_max") -> dict:
    """Warnung = Signal über der Schwelle. Anteil gewarnter Episoden, Fehlschlagrate mit/ohne Warnung, Anteil der
    Fehlschläge mit Warnung (Trefferquote) und Anteil der Warnungen mit Fehlschlag (Genauigkeit)."""
    rows = [(_score(e, key), bool(e.get("success"))) for e in episodes]
    rows = [(s, ok) for s, ok in rows if s is not None]
    if not rows:
        return {"n": 0}
    s = np.array([r[0] for r in rows])
    fail = ~np.array([r[1] for r in rows])
    w = s > thr
    rate = lambda m: float(fail[m].mean()) if m.any() else None  # noqa: E731
    return {"n": len(rows), "warned": float(w.mean()), "fail_warned": rate(w), "fail_unwarned": rate(~w),
            "recall": float(w[fail].mean()) if fail.any() else None,
            "precision": float(fail[w].mean()) if w.any() else None}  # fmt: skip


def signal_report(calib: list[dict], groups: dict[str, list[dict]], thresholds: dict | None = None) -> tuple[list[str], dict]:
    """Abschnitt für den Bericht. calib = Episoden auf Zufallsszenen (für die Schwellen, falls `thresholds` fehlt),
    groups = Name → Episoden, auf denen das Signal geprüft wird. Gibt (Markdown-Zeilen, Schwellen) zurück."""
    thr = dict(thresholds or {})
    for key in SCORES:
        if key not in thr and calib:
            thr[key] = calibrate(calib, key)
    pct = lambda v: "–" if v is None else f"{100 * v:.0f} %"  # noqa: E731
    num = lambda v: "–" if v is None else f"{v:.2f}"  # noqa: E731
    lines = ["## Warnsignal (Uneinigkeit der Policies, Eingangsprüfung)", "",
             "Nur Messung, das Verhalten ist unverändert. Uneinigkeit d = mittlerer paarweiser Abstand der geplanten "
             "Positionen der drei Policies über die nächsten 8 Schritte (gleiche Merkmale, gleiches Startrauschen) in cm; "
             "rel = d / (Planweite + 1 cm); Greifer = Anteil der Schritte ohne einstimmigen Greifer; z = größte "
             "Überschreitung des in den Trainingsdaten gesehenen Merkmalsbereichs in σ (Eingangsprüfung). AUC: Wahrscheinlichkeit, dass ein Fehlschlag einen höheren Wert "
             "hat als ein Erfolg (0,5 = kein Zusammenhang). Schwelle: "
             f"{WARN_QUANTILE:.0%}-Quantil in gelungenen Episoden auf Zufallsszenen.", "",
             "| Episoden | n | Erfolg | " + " | ".join(f"AUC {k}" for k in SCORES) + " |",
             "|---|---|---|" + "---|" * len(SCORES)]  # fmt: skip
    for name, eps in groups.items():
        eps = [e for e in eps if (e.get("warn") or {}).get("n")]
        if not eps:
            continue
        aucs = []
        for k in SCORES:
            pairs = [(e["warn"][k], not e["success"]) for e in eps if e["warn"].get(k) is not None]
            aucs.append(auc([v for v, _ in pairs], [f for _, f in pairs]) if pairs else None)
        fail = [not e["success"] for e in eps]
        lines.append(f"| {name} | {len(eps)} | {pct(1 - np.mean(fail))} | " + " | ".join(num(a) for a in aucs) + " |")
    lines += ["", "| Episoden | Signal | Schwelle | gewarnt | Fehlschläge mit Warnung | ohne Warnung | "
                  "Fehlschläge gewarnt | Warnungen mit Fehlschlag |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, eps in groups.items():
        for key in ("rel_max", "d_max", "z_max"):
            if thr.get(key) is None:
                continue
            st = warn_stats(eps, thr[key], key)
            if not st.get("n"):
                continue
            lines.append(f"| {name} | {key} | {thr[key]:.2f} | {pct(st['warned'])} | {pct(st['fail_warned'])} | "
                         f"{pct(st['fail_unwarned'])} | {pct(st['recall'])} | {pct(st['precision'])} |")  # fmt: skip
    ood = [e["warn"] for eps in groups.values() for e in eps if (e.get("warn") or {}).get("z_max", 0) > OOD_SIGMA]
    if ood:
        from collections import Counter

        top = Counter(w["z_feat"] for w in ood).most_common(5)
        lines += ["", f"Eingangsprüfung: {len(ood)} Episoden mit einem Merkmal mehr als {OOD_SIGMA:.0f} σ außerhalb des "
                  "gesehenen Bereichs; häufigste Merkmale: "
                  + ", ".join(f"{n} ({c})" for n, c in top)]  # fmt: skip
    return lines, thr
