"""Zweiter Blick messen: erster Durchgang (zwischengespeichert) → Unsicherheitsprüfung + zweite Netzstufe.

first_pass rechnet je Wiederholung (andere Faltungen und Seeds) die ungesehenen Vorhersagen des ersten Durchgangs –
für die Testclips *und* für die Trainingsclips (innere Faltungen, gleich viele Seeds) – und speichert sie. Varianten der
zweiten Stufe und die Unsicherheitsprüfung laufen danach in Minuten aus dem Speicher. Mehrere Wiederholungen, weil ein
einzelner Lauf um etwa ±3 von 61 Clips streut; verglichen wird gepaart (gleiche Faltungen, gleicher erster Durchgang)."""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np

from vidlearn.understand import refine, uncertainty
from vidlearn.understand.decode import decode_steps
from vidlearn.understand.features import FEATURE_VERSION
from vidlearn.understand.train import (INNER_FOLDS, OE_DIRS, RULE_DIRS, _load, choose_params, make_splits, predict_seeds,
                                       rule_steps, score, summarize, train_model)  # fmt: skip

FIRST_VERSION = 1
SHARES = (0.1, 0.2, 0.3)


def _file(modus, rep, i) -> Path:
    return Path("data/understand") / modus / "erstblick" / f"w{rep}_{i}.pkl"


def _splits(clips, folds, rep):
    rng = np.random.default_rng(rep)
    return make_splits(clips, folds, rng), rng


def _key(tr, te, folds, seeds, epochs) -> tuple:
    lab = [(c["key"], tuple(map(tuple, c["ann"]))) for c in tr + te]
    return (FIRST_VERSION, FEATURE_VERSION, folds, seeds, epochs, tuple(lab), len(tr))


def _cached(f: Path, key) -> dict | None:
    if f.exists():
        d = pickle.load(open(f, "rb"))
        if d["key"] == key:
            return d
    return None


def first_pass(modus: str, folds: int, seeds: int, epochs: int, reps: list[int]) -> None:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    clips = _load(modus)
    for rep in reps:
        splits, rng = _splits(clips, folds, rep)
        for i, (title, mode, tr, te) in enumerate(splits):
            f, key = _file(modus, rep, i), _key(tr, te, folds, seeds, epochs)
            idx = rng.permutation(len(tr))
            if _cached(f, key):
                continue
            t0 = time.time()
            inner = {}
            for k in range(INNER_FOLDS):
                fit = [tr[j] for n, j in enumerate(idx) if n % INNER_FOLDS != k]
                ms = [train_model(fit, epochs, 1000 * rep + 100 + 10 * k + s, dev) for s in range(seeds)]
                inner.update({tr[j]["key"]: predict_seeds(ms, tr[j], dev) for n, j in enumerate(idx) if n % INNER_FOLDS == k})
            ms = [train_model(tr, epochs, 1000 * rep + s, dev) for s in range(seeds)]
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            pickle.dump({"key": key, "inner": inner, "test": {c["key"]: predict_seeds(ms, c, dev) for c in te}}, open(tmp, "wb"))
            tmp.replace(f)
            print(f"  Wiederholung {rep}, {title}: {time.time() - t0:.0f} s", flush=True)


def _mean(pred):
    return pred[0].mean(0), pred[1].mean(0)


def _steps(c, p, q, params):
    return decode_steps(c["feat"]["t"], p, q, c["feat"]["ids"], params)


def _score(c, st):
    return score(c["ann"], [[s["t_grasp"], s["t_release"]] for s in st], c["lab"]["steps"], [(s["src"], s["dst"]) for s in st])


def refine_split(tr, te, first, seeds, epochs, dev, variants, seed0) -> tuple[dict, dict, dict]:
    """Zweite Stufe für eine Faltung. Gibt (Erstdurchgang-Parameter, je Fassung {clip: p}, je Fassung Parameter)."""
    inner, test = first["inner"], first["test"]
    p1 = choose_params(tr, {k: _mean(v) for k, v in inner.items()})
    X = {c["key"]: refine.second_inputs(c, inner[c["key"]], p1) for c in tr}
    Xt = {c["key"]: refine.second_inputs(c, test[c["key"]], p1) for c in te}
    y = {c["key"]: c["lab"]["y_hold"] for c in tr}
    idx = np.random.default_rng(seed0).permutation(len(tr))
    preds, params = {}, {}
    for v in variants:
        blocks = refine.VARIANTS[v]

        def fit(cl, s):
            return refine.train_refine([X[c["key"]] for c in cl], [y[c["key"]] for c in cl], blocks, epochs, s, dev)

        unseen = {}
        for k in range(INNER_FOLDS):  # Dekodier-Parameter der zweiten Stufe wieder aus ungesehenen Vorhersagen
            m = [fit([tr[j] for n, j in enumerate(idx) if n % INNER_FOLDS != k], seed0 + 100 + k)]
            for n, j in enumerate(idx):
                if n % INNER_FOLDS == k:
                    ck = tr[j]["key"]
                    unseen[ck] = (refine.predict_refine(m, X[ck], dev), inner[ck][1].mean(0))
        params[v] = choose_params(tr, unseen)
        ms = [fit(tr, seed0 + s) for s in range(seeds)]
        preds[v] = {c["key"]: refine.predict_refine(ms, Xt[c["key"]], dev) for c in te}
    return p1, preds, params


def evaluate(modus: str, folds: int, seeds: int, epochs: int, reps: list[int], epochs2: int = 80) -> Path:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    clips = _load(modus)
    variants = list(refine.VARIANTS)
    rows: dict = {}  # (Auswertung, Verfahren, Wiederholung) -> {Clip: Wertung}
    sig: dict = {}  # (Auswertung, Wiederholung) -> [Signale]
    pars = []
    t0 = time.time()
    for rep in reps:
        splits, _ = _splits(clips, folds, rep)
        for i, (title, mode, tr, te) in enumerate(splits):
            first = _cached(_file(modus, rep, i), _key(tr, te, folds, seeds, epochs))
            if first is None:
                raise SystemExit(f"Erster Durchgang fehlt (Wiederholung {rep}, {title}) – erst 'erstblick' laufen lassen.")
            p1, preds, params = refine_split(tr, te, first, seeds, epochs2, dev, variants, 7000 + 1000 * rep + 10 * i)
            for c in te:
                k = c["key"]
                p, q = _mean(first["test"][k])
                rows.setdefault((mode, "erster", rep), {})[k] = _score(c, _steps(c, p, q, p1))
                for v in variants:
                    rows.setdefault((mode, v, rep), {})[k] = _score(c, _steps(c, preds[v][k], q, params[v]))
                for lab, dirs in (("regeln", RULE_DIRS[modus]), ("oeffnen", OE_DIRS[modus])):
                    rs = rule_steps(c, dirs)
                    if rs is not None:
                        rows.setdefault((mode, lab, rep), {})[k] = score(c["ann"], rs)
                sig.setdefault((mode, rep), []).append(uncertainty.clip_signals(c, first["test"][k], p1))
            pars.append((rep, title, p1, params[refine.MAIN]))
            print(f"  Wiederholung {rep}, {title}: {p1} -> {params[refine.MAIN]} ({time.time() - t0:.0f} s)", flush=True)
    return report(modus, clips, rows, sig, pars, reps, folds, seeds, epochs, epochs2)


NAMES = {"erster": "Netz, erster Durchgang", "ausgabe": "zweiter Blick: nur eigene Ausgabe",
         "nachpruefung": "zweiter Blick: + Nachprüfung", "voll": "**zweiter Blick: + Nachprüfung + Merkmale**",
         "regeln": "Regeln", "oeffnen": "Regeln + öffnen"}  # fmt: skip


def _fmt(xs, pct=False) -> str:
    f = 100 if pct else 1
    d = 0 if pct else 1
    m = f * np.mean(xs)
    return f"{m:.{d}f}" + (f" ({f * min(xs):.0f}–{f * max(xs):.0f})" if max(xs) > min(xs) else "")


def _sign_test(a: list[float], b: list[float]) -> tuple[int, int, float]:
    """Clips, in denen b besser/schlechter als a ist, und zweiseitiger Vorzeichentest."""
    from math import comb

    up = sum(y > x for x, y in zip(a, b)); dn = sum(y < x for x, y in zip(a, b))  # fmt: skip
    n = up + dn
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(up, dn) + 1)) / 2**n) if n else 1.0
    return up, dn, p


def report(modus, clips, rows, sig, pars, reps, folds, seeds, epochs, epochs2) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    L = [f"# Zweiter Blick ({modus} Labels, {len(reps)} Wiederholungen × {folds} Faltungen, {seeds} Seeds, {epochs}/{epochs2} "
         f"Epochen) – {stamp}", "", "Jeder Clip wird nur von Modellen bewertet, die ihn nicht gesehen haben; die zweite Stufe "
         "lernt nur aus ungesehenen Vorhersagen der ersten. Werte: Mittel über die Wiederholungen (kleinster–größter).", ""]  # fmt: skip
    order = ["erster", *refine.VARIANTS, "regeln", "oeffnen"]
    for mode, title in (("cv", "Kreuzvalidierung (alle Sets gemischt)"), ("setb", "Set B ungesehen (Training + T1–T23 → Set B)")):
        L += [f"## {title}", "", "| Set | Verfahren | Clips | Anzahl + Zeiten ±1 s | Schrittzahl richtig | überzählig | "
              "Greifen ±0,5 / ±1 s [%] | Ablegen ±0,5 / ±1 s [%] |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for sname in ("train", "test", "setb", "alle") if mode == "cv" else ("setb",):
            for v in order:
                S = [summarize([r for k, r in rows[(mode, v, rep)].items() if sname in ("alle", k.split(":")[0])])
                     for rep in reps if (mode, v, rep) in rows]  # fmt: skip
                if not S:
                    continue
                g = lambda k, pct=False: _fmt([s[k] for s in S], pct)  # noqa: E731
                L.append(f"| {sname} | {NAMES[v]} | {S[0]['clips']} | {g('timing_ok')} | {g('count_ok')} | {g('extra')} | "
                         f"{g('g05', True)} / {g('g10', True)} | {g('r05', True)} / {g('r10', True)} |")
        L.append("")
        ks = sorted(rows[(mode, "erster", reps[0])])
        base = [np.mean([rows[(mode, "erster", r)][k]["timing_ok"] for r in reps]) for k in ks]
        for v in refine.VARIANTS:
            new = [np.mean([rows[(mode, v, r)][k]["timing_ok"] for r in reps]) for k in ks]
            up, dn, p = _sign_test(base, new)
            L.append(f"- {NAMES[v]} gegen ersten Durchgang, gepaart je Clip: {up} besser, {dn} schlechter, "
                     f"{len(ks) - up - dn} gleich (Vorzeichentest p = {p:.2f})")
        L.append("")
    L += ["## Weiß das Netz, wo es falsch liegt? (erster Durchgang)", "",
          "AUC der Unsicherheit für echte Fehler (0,5 = Zufall). *uneinig* = Streuung der Seeds, *unklar* = Nähe zu p = 0,5, "
          "*streuung* = Abstand/Uneinigkeit der je Seed dekodierten Schritte, *kurz* = kurze Schritte.", "",
          "| Auswertung | Ebene | Fehler / alle (Mittel) | " + " | ".join(("uneinig", "unklar", "streuung", "kurz")) + " |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    for mode in ("cv", "setb"):
        E = [uncertainty.evaluate(sig[(mode, r)]) for r in reps]
        for lev, nm in (("times", "Greif-/Ablegezeit > 1 s daneben"), ("segs", "Schritt überzählig"), ("clip", "Clip falsch")):
            cells = []
            for k in ("uneinig", "unklar", "streuung", "kurz"):
                xs = [e[lev]["auc"][k] for e in E if k in e[lev]["auc"] and np.isfinite(e[lev]["auc"][k])]
                cells.append(f"{np.mean(xs):.2f} ({min(xs):.2f}–{max(xs):.2f})" if xs else "–")
            L.append(f"| {mode} | {nm} | {np.mean([e[lev]['bad'] for e in E]):.0f} / {np.mean([e[lev]['n'] for e in E]):.0f} | "
                     + " | ".join(cells) + " |")
        L.append(f"| {mode} | falsche Bilder in den unsichersten 10 / 20 / 30 % | – | "
                 + " / ".join(f"{100 * np.mean([e['capture'][q] for e in E]):.0f} %" for q in SHARES) + " | | | |")
        ms = [m for e in E for m in e["miss"]]
        if ms:
            L.append(f"| {mode} | übersehene Schritte: p > 0,3 irgendwo / von mind. 1 Seed gefunden | {len(ms) / len(E):.0f} | "
                     f"{100 * np.mean([m['pmax'] > 0.3 for m in ms]):.0f} % | {100 * np.mean([m['seeds'] > 0 for m in ms]):.0f} % | | |")
    L += ["", "## Dekodier-Parameter (erster Durchgang → Hauptfassung)", ""]
    L += [f"- {r}, {t}: {a['switch']:.0f}/{a['min_carry']} → {b['switch']:.0f}/{b['min_carry']}" for r, t, a, b in pars]
    L += ["", "## Je Clip (Kreuzvalidierung, Anteil der Wiederholungen mit Anzahl + Zeiten ±1 s)", "",
          "| Clip | " + " | ".join(NAMES[v] for v in order) + " |", "|---|" + "---|" * len(order)]  # fmt: skip
    for k in sorted(rows[("cv", "erster", reps[0])]):
        L.append(f"| {k} | " + " | ".join(
            f"{np.mean([rows[('cv', v, r)][k]['timing_ok'] for r in reps]):.2f}" if k in rows.get(("cv", v, reps[0]), {}) else "–"
            for v in order) + " |")  # fmt: skip
    out = Path("data/eval") / f"zweitblick_{modus}_{stamp}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    pickle.dump({"rows": rows, "sig": sig, "pars": pars}, open(Path("data/understand") / modus / f"zweitblick_{stamp}.pkl", "wb"))
    print("\n".join(L[: L.index("## Dekodier-Parameter (erster Durchgang → Hauptfassung)")]))
    print(f"Bericht: {out}")
    return out
