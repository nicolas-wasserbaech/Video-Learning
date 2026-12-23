"""Weiß das Netz, wo es falsch liegt? Unsicherheit des ersten Durchgangs gegen seine echten Fehler (ungesehene Clips).

Nur wenn die Unsicherheit Fehler anzeigt, lohnt gezieltes Nachsehen (feiner abtasten, rückwärts verfolgen). Geprüft auf
drei Ebenen – Zeitpunkte (Greifen/Ablegen > 1 s daneben), Schritte (überzählig) und Clips (Anzahl oder Zeiten falsch) –
jeweils als AUC (0,5 = Zufall, 1 = zeigt jeden Fehler an). Dazu: Haben übersehene Schritte überhaupt eine Spur im Signal?"""
from __future__ import annotations

import numpy as np

from vidlearn.understand.decode import decode_steps

TOL = 1.0


def auc(score, bad) -> float:
    s, b = np.asarray(score, float), np.asarray(bad, bool)
    if b.all() or not b.any():
        return float("nan")
    d = s[b][:, None] - s[~b][None]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def _near(p, t, q, half):
    m = np.abs(t - q) <= half
    return p[..., m] if m.any() else p[..., [int(np.argmin(np.abs(t - q)))]]


def clip_signals(c: dict, pred, params: dict) -> dict:
    """Je Clip: Zeitpunkte, Schritte und übersehene Schritte mit Unsicherheitsmaßen und Fehlermarke."""
    from vidlearn.understand.train import match

    t, ids = c["feat"]["t"], c["feat"]["ids"]
    ph, po = pred
    p = ph.mean(0)
    ent = 1 - np.abs(2 * p - 1)
    steps = decode_steps(t, p, po.mean(0), ids, params)
    det = [[s["t_grasp"], s["t_release"]] for s in steps]
    seeds = [[[s["t_grasp"], s["t_release"]] for s in decode_steps(t, q, o, ids, params)] for q, o in zip(ph, po)]
    m = match(c["ann"], det)
    inv = {j: i for i, j in m.items()}
    times, segs = [], []
    for j, d in enumerate(det):
        for k in (0, 1):
            spread = np.mean([min([abs(x[k] - d[k]) for x in sd], default=3.0) for sd in seeds])
            if j in inv:
                times.append(dict(k=k, bad=abs(d[k] - c["ann"][inv[j]][k]) > TOL, uneinig=float(_near(ph, t, d[k], 0.5).std(0).mean()),
                                  unklar=float(_near(ent, t, d[k], 1.0).mean()), streuung=float(min(spread, 3.0))))  # fmt: skip
        ins = (t >= d[0]) & (t <= d[1])
        votes = np.mean([any(min(x[1], d[1]) - max(x[0], d[0]) > 0.5 * (d[1] - d[0]) for x in sd) for sd in seeds])
        segs.append(dict(bad=j not in inv, uneinig=float(ph[:, ins].std(0).mean()), unklar=float(ent[ins].mean()),
                         streuung=float(1 - votes), kurz=float(-(d[1] - d[0]))))  # fmt: skip
    miss = [dict(pmax=float(p[(t >= a[0]) & (t <= a[1])].max(initial=0)),
                 seeds=int(sum(any(min(x[1], a[1]) - max(x[0], a[0]) > 0 for x in sd) for sd in seeds)))
            for i, a in enumerate(c["ann"]) if i not in m]  # fmt: skip
    ok = len(det) == len(c["ann"]) and all(abs(det[m[i]][k] - a[k]) <= TOL if i in m else False
                                           for i, a in enumerate(c["ann"]) for k in (0, 1))  # fmt: skip
    clip = dict(bad=not ok, uneinig=float(ph.std(0).mean()), unklar=float(ent.mean()),
                streuung=float(np.mean([len(sd) != len(det) for sd in seeds]) + (np.mean([x["streuung"] for x in times])
                                                                                 if times else 3.0)))  # fmt: skip
    # Falsche Bilder (ohne ±0,5 s um annotierte Wechsel) gegen Unsicherheit je Bild
    st = np.zeros(len(t), bool)
    for g, r in det:
        st |= (t >= g) & (t <= r)
    y = c["lab"]["y_hold"] > 0.5
    far = np.min([np.abs(t - x) for a in c["ann"] for x in a], 0) > 0.5
    return dict(times=times, segs=segs, miss=miss, clip=clip, frame_bad=(st != y) & far, frame_unc=ent + ph.std(0))


def capture(sig: list[dict], share: float) -> float:
    """Anteil der falschen Bilder, die in den unsichersten share der Bilder (über alle Clips) liegen."""
    b = np.concatenate([s["frame_bad"] for s in sig]); u = np.concatenate([s["frame_unc"] for s in sig])  # fmt: skip
    return float(b[u >= np.quantile(u, 1 - share)].sum() / max(b.sum(), 1))


def evaluate(sig: list[dict]) -> dict:
    out = {}
    for name in ("times", "segs"):
        rows = [r for s in sig for r in s[name]]
        out[name] = dict(n=len(rows), bad=int(sum(r["bad"] for r in rows)),
                         auc={k: auc([r[k] for r in rows], [r["bad"] for r in rows]) for k in rows[0] if k not in ("bad", "k")})
    rows = [s["clip"] for s in sig]
    out["clip"] = dict(n=len(rows), bad=int(sum(r["bad"] for r in rows)),
                       auc={k: auc([r[k] for r in rows], [r["bad"] for r in rows]) for k in rows[0] if k != "bad"})
    out["miss"] = [m for s in sig for m in s["miss"]]
    out["capture"] = {q: capture(sig, q) for q in (0.1, 0.2, 0.3)}
    return out
