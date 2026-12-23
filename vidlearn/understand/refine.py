"""Zweiter Blick: eine zweite Netzstufe korrigiert die Schritte des ersten Durchgangs.

Der erste Durchgang (UnderstandNet) liefert je Bild p(Hand hält) und daraus dekodierte Schritte. Erst mit dieser
Vermutung lassen sich Fragen stellen, die er selbst nicht beantworten konnte: Liegt der Gegenstand nach dem vermuteten
Schritt bleibend woanders? Gehören zwei kurze Schritte zusammen (kurze Lücke, dieselbe Spur)? Sind sich die Seeds
einig? Diese Antworten sind *Eingaben* der zweiten Stufe, keine Regeln – was sie daraus macht, lernt sie. Sie gibt eine
Korrektur auf den Logit des ersten Durchgangs aus und beginnt bei null (= erster Durchgang unverändert).

Gegen Selbstbestätigung: Trainiert wird nur mit Vorhersagen von Modellen, die den jeweiligen Clip nicht kannten
(innere Faltungen, train.first_pass) – so sieht die zweite Stufe die Fehler, die der erste Durchgang auf neuen Clips
wirklich macht.

Gemessen 23.12.: kein Gewinn (36,7 von 61 Clips wie der erste Durchgang, data/eval/zweitblick_mit_20261223_182527.md) –
dieselben Merkmale noch einmal zu verrechnen reicht nicht, ein zweiter Blick braucht neue Bildinformation. Option."""
from __future__ import annotations

import numpy as np

from vidlearn.understand.decode import decode_steps, segments, viterbi_hold

VERDICTS = ("keine Spur", "Schnitt im Schritt", "keine Ruhelage", "nicht verschoben", "Plätze belegt", "ok")
VARIANTS = {"ausgabe": ("out",), "nachpruefung": ("out", "check"), "voll": ("out", "check", "feat")}
MAIN = "voll"  # vorab festgelegte Hauptfassung; die anderen zeigen, woher ein Gewinn kommt
SMOOTH_W = 0.15  # Gewicht der Glättung gegen zerstückelte Schritte (gekappter Unterschied benachbarter Logits)
SMOOTH_CAP = 4.0
MAX_S = 3.0  # Zeitabstände werden hier gekappt [s]


def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def _displacement(feat: dict, step: dict) -> float:
    """Verschiebung Ruhelage vorher → nachher in Objektgrößen (−1 = nicht messbar), höchstens 5."""
    from vidlearn.understand.selfsup import REST_AFTER, REST_BEFORE, rest_box

    g, r = step["t_grasp"], step["t_release"]
    b0 = rest_box(feat, step["src"], g + REST_BEFORE[0], g + REST_BEFORE[1], "before")
    b1 = rest_box(feat, step["dst"], r + REST_AFTER[0], r + REST_AFTER[1], "after")
    if b0 is None or b1 is None:
        return -1.0
    size = 0.5 * (np.sqrt(b0[2] * b0[3]) + np.sqrt(b1[2] * b1[3]))
    return float(min(np.linalg.norm(b1[:2] + b1[2:] / 2 - b0[:2] - b0[2:] / 2) / max(size, 1.0), 5.0))


def output_features(t: np.ndarray, ph: np.ndarray, po: np.ndarray, params: dict) -> np.ndarray:
    """Was der erste Durchgang meint: ph (Seeds, T), po (Seeds, T, K) → (T, F)."""
    p = ph.mean(0)
    st = np.zeros(len(t), np.float32)
    for g, r in segments(t, viterbi_hold(p, params["switch"]), params["min_carry"], params["min_gap"]):
        st[(t >= g) & (t <= r)] = 1
    votes = np.mean([viterbi_hold(q, params["switch"]) for q in ph], 0)
    ch = np.flatnonzero(np.diff(st)) + 1
    b = np.r_[0, ch, len(t)]
    since, until, length = (np.zeros(len(t)) for _ in range(3))
    for a, e in zip(b[:-1], b[1:]):
        since[a:e] = t[a:e] - t[a]; until[a:e] = t[e - 1] - t[a:e]; length[a:e] = t[e - 1] - t[a]  # fmt: skip
    return np.stack([_logit(p) / 3, p, ph.std(0) * 4, st, votes, np.minimum(since, MAX_S) / MAX_S,
                     np.minimum(until, MAX_S) / MAX_S, np.minimum(length, 10) / 5, po.mean(0).max(1)], 1).astype(np.float32)  # fmt: skip


def check_features(feat: dict, steps: list[dict]) -> np.ndarray:
    """Nachprüfung der vermuteten Schritte (T, F): im Schritt Befund + Verschiebung, in der Lücke zwischen zwei Schritten
    Länge, gleiche Spur und Befund des zusammengelegten Schritts."""
    from vidlearn.understand.selfsup import relocation

    t = feat["t"]
    n = len(VERDICTS)
    X = np.zeros((len(t), n + 1 + 4), np.float32)
    for s in steps:
        m = (t >= s["t_grasp"]) & (t <= s["t_release"])
        X[m, VERDICTS.index(relocation(feat, s)[1])] = 1
        X[m, n] = _displacement(feat, s) / 2
    for a, b in zip(steps[:-1], steps[1:]):
        m = (t > a["t_release"]) & (t < b["t_grasp"])
        both = {"t_grasp": a["t_grasp"], "t_release": b["t_release"], "src": a["src"], "dst": b["dst"]}
        X[m, n + 1] = 1
        X[m, n + 2] = min(b["t_grasp"] - a["t_release"], 5.0) / 2
        X[m, n + 3] = float(a["dst"] >= 0 and a["dst"] == b["src"])
        X[m, n + 4] = float(relocation(feat, both)[0])
    return X


def second_inputs(c: dict, pred: tuple[np.ndarray, np.ndarray], params: dict) -> dict[str, np.ndarray]:
    """Alle Eingabeblöcke der zweiten Stufe für einen Clip; pred = (ph (Seeds, T), po (Seeds, T, K))."""
    f = c["feat"]
    ph, po = pred
    p, q = ph.mean(0), po.mean(0)
    steps = decode_steps(f["t"], p, q, f["ids"], params)
    slot = np.where(f["ids"] >= 0, q, -1).argmax(1)  # Platz des vermuteten Objekts
    obj = f["O"][np.arange(len(slot)), slot] * (f["ids"].max(1) >= 0)[:, None]
    return {"out": output_features(f["t"], ph, po, params), "check": check_features(f, steps),
            "feat": np.concatenate([f["H"], f["C"], obj], 1).astype(np.float32), "logit": _logit(p).astype(np.float32)}  # fmt: skip


def _net(f_in: int, d: int = 32, dils=(1, 2, 4, 8, 16, 32), p: float = 0.3):
    import torch.nn as nn

    from vidlearn.understand.model import Block

    head = nn.Conv1d(d, 1, 1)
    nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)  # Start: erster Durchgang unverändert  # fmt: skip
    return nn.Sequential(nn.Conv1d(f_in, d, 1), *[Block(d, dl, p) for dl in dils], head)


def _stack(xs: list[dict], blocks) -> list[np.ndarray]:
    return [np.concatenate([x[b] for b in blocks], 1) for x in xs]


def train_refine(inputs: list[dict], y: list[np.ndarray], blocks, epochs: int, seed: int, dev: str):
    """Zweite Stufe trainieren. inputs aus second_inputs (Vorhersagen ungesehen!), y = y_hold (−1 = unbekannt)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    X = _stack(inputs, blocks)
    A = np.concatenate(X)
    mu, sd = np.nanmean(A, 0), np.nanstd(A, 0) + 1e-3
    T = max(len(x) for x in X)
    Z = torch.zeros(len(X), X[0].shape[1], T)
    L = torch.zeros(len(X), T)
    Y = torch.full((len(X), T), -1.0)
    for i, x in enumerate(X):
        Z[i, :, : len(x)] = torch.tensor(np.clip(np.nan_to_num((x - mu) / sd), -6, 6).T, dtype=torch.float32)
        L[i, : len(x)] = torch.tensor(inputs[i]["logit"])
        Y[i, : len(x)] = torch.tensor(y[i], dtype=torch.float32)
    Z, L, Y = Z.to(dev), L.to(dev), Y.to(dev)
    net = _net(Z.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=3e-2)
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(X), device=dev).split(8):
            lg = L[b] + net(Z[b] + 0.05 * torch.randn_like(Z[b]))[:, 0]
            m = Y[b] >= 0
            loss = F.binary_cross_entropy_with_logits(lg[m], Y[b][m])
            mm = m[:, 1:] & m[:, :-1]
            loss = loss + SMOOTH_W * (lg[:, 1:] - lg[:, :-1])[mm].abs().clamp(max=SMOOTH_CAP).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()  # fmt: skip
    net.eval()
    return net, mu, sd, blocks


def predict_refine(models, x: dict, dev: str) -> np.ndarray:
    """p(Hand hält) je Bild nach dem zweiten Blick (Mittel über die Seeds)."""
    import torch

    out = []
    with torch.no_grad():
        for net, mu, sd, blocks in models:
            X = np.concatenate([x[b] for b in blocks], 1)
            z = torch.tensor(np.clip(np.nan_to_num((X - mu) / sd), -6, 6).T[None], dtype=torch.float32, device=dev)
            out.append(torch.sigmoid(torch.tensor(x["logit"], device=dev) + net(z)[0, 0]).cpu().numpy())
    return np.mean(out, 0)
