"""Fremdes Material und Netzgröße: Netz und Regeln auf den YouTube-Entwicklungsclips, verschieden große Netze im Vergleich.

Drei Prüfungen, je Netzgröße (model.SIZES) und Wiederholung (andere Faltungen und Seeds), einzeln zwischengespeichert:
  eigene   Kreuzvalidierung über die 61 eigenen Clips
  fremd    alle 61 eigenen Clips → YouTube-Entwicklung (kein YouTube-Clip im Training)
  gemischt Faltungen über die YouTube-Clips: 61 eigene + übrige YouTube-Clips → ungesehene YouTube-Clips
Der Vergleich fremd/gemischt sagt, was mehr vielfältige Daten bringen, der Vergleich der Größen, was mehr Parameter bringen.
Dieselben Prüfungen gibt es für die Eingabe-Fassungen (inputs.py: Hände/Objekte, Zuschauer, Zurückspulen); Vergleich,
Einigkeit als Lehrer und Sicherheitsurteil stehen in observers.py.
Die YouTube-Testhälfte wird hier nie gelesen."""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np

from vidlearn.understand.decode import decode_steps
from vidlearn.understand.features import FEATURE_VERSION, labels
from vidlearn.understand.train import (INNER_FOLDS, RULE_DIRS, _load, choose_params, predict, predict_seeds, rule_steps, score,
                                       train_many)  # fmt: skip
from vidlearn.understand.uncertainty import auc
from vidlearn.understand.watch import WATCH_VERSION

YT_ANN = "YouTube_Videos/Annotations_dev.xml"
YT_FEAT = Path("data/understand/youtube")
YT_RULES = "data/from_video_youtube_dev"
YT_RESERVE = "data/from_video_youtube_reserve"
CHECKS = ("eigene", "fremd", "gemischt")
HARD = ("YT15_quarto", "YT23_jebsen")  # mehrere Gegenstände gleichzeitig, beide Hände – die Ausgabe kennt nur einen
VERSION = 1


def load_youtube() -> list[dict]:
    from vidlearn.video.evaluation import load_annotations

    out = []
    for name, ann in load_annotations(YT_ANN).items():
        d = pickle.load(open(YT_FEAT / f"{name}_netz.pkl", "rb"))
        steps = [(s.grasp, s.release) for s in ann.steps]
        carries = pickle.load(open(Path(YT_RULES) / f"{name}_carries.pkl", "rb"))["carries"]
        out.append(dict(key=f"yt:{name}", set="yt", name=name, stem=name, feat=d["feat"], emb=d["emb"],
                        lab=labels(d["feat"], steps, carries), ann=steps, goals=[s.goal_types for s in ann.steps]))  # fmt: skip
    return out


def _file(modus, size, rep, check, variant: str = "hand") -> Path:
    if variant != "hand":
        return Path("data/understand") / modus / "eingaben" / f"{check}_{variant}{'' if size == 'standard' else '_' + size}_w{rep}.pkl"
    return Path("data/understand") / modus / "groessen" / f"{check}_{size}_w{rep}.pkl"


def _rules(c, modus) -> list | None:
    return rule_steps(c, {"yt": YT_RULES, "reserve": YT_RESERVE} | RULE_DIRS[modus])


def variant_clips(clips, variant: str, modus: str) -> list[dict]:
    from vidlearn.understand.inputs import with_inputs

    return clips if variant == "hand" else [with_inputs(c, variant, _rules(c, modus)) for c in clips]


def _splits(splits, seeds, epochs, dev, rng, size, seed0) -> list[dict]:
    """Wie train.run_split, aber alle Netze aller Faltungen in einem Zug (train_many): innere Faltungen (je 1 Seed) für die
    Dekodier-Parameter, dann seeds Netze auf allen Trainingsclips; dazu die Anpassung an die Trainingsclips selbst."""
    jobs, plan = [], []
    for i, (tr, _) in enumerate(splits):
        idx = rng.permutation(len(tr))
        part = [[tr[j] for n, j in enumerate(idx) if n % INNER_FOLDS == k] for k in range(INNER_FOLDS)]
        keys = [{c["key"] for c in p} for p in part]
        jobs += [([c for c in tr if c["key"] not in keys[k]], seed0 + 1000 * i + 100 + k) for k in range(INNER_FOLDS)]
        jobs += [(tr, seed0 + 1000 * i + s) for s in range(seeds)]
        plan.append(part)
    nets = train_many(jobs, epochs, dev, size)
    out, step = [], INNER_FOLDS + seeds
    for i, (tr, te) in enumerate(splits):
        mine = nets[i * step : (i + 1) * step]
        inner = {c["key"]: predict([mine[k]], c, dev) for k in range(INNER_FOLDS) for c in plan[i][k]}
        models = mine[INNER_FOLDS:]
        out.append(dict(params=choose_params(tr, inner), test={c["key"]: predict_seeds(models, c, dev) for c in te},
                        fit={c["key"]: predict(models, c, dev)[0] for c in tr},
                        n_par=sum(p.numel() for p in models[0][0].parameters())))  # fmt: skip
    return out


def _folds(clips, folds: int, rng) -> dict[str, int]:
    fold = {}
    for s in sorted({c["set"] for c in clips}):
        for i, k in enumerate(rng.permutation([c["key"] for c in clips if c["set"] == s])):
            fold[k] = i % folds
    return fold


def _key(folds, seeds, epochs, clips, variant="hand", *more) -> tuple:
    key = (VERSION, FEATURE_VERSION, folds, seeds, epochs, [(c["key"], c["ann"]) for c in clips])
    return key if variant == "hand" else (*key, WATCH_VERSION, variant, *more)


def _save(f: Path, d: dict) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    pickle.dump(d, open(tmp, "wb"))
    tmp.replace(f)


def _done(f: Path, key) -> bool:
    return f.exists() and pickle.load(open(f, "rb"))["key"] == key


def run(modus: str, sizes: list[str], reps: list[int], checks: list[str], folds: int, seeds: int, epochs: int,
        variant: str = "hand") -> None:  # fmt: skip
    import torch

    torch.set_num_threads(4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    own, yt = _load(modus), load_youtube()
    key = _key(folds, seeds, epochs, own + yt, variant)
    if all(_done(_file(modus, z, r, ch, variant), key) for r in reps for z in sizes for ch in checks):
        return
    own, yt = variant_clips(own, variant, modus), variant_clips(yt, variant, modus)
    for rep in reps:
        for size in sizes:
            for check in checks:
                f = _file(modus, size, rep, check, variant)
                if _done(f, key):
                    continue
                rng = np.random.default_rng(500 + rep)  # gleiche Faltungen für alle Größen und Fassungen
                pool = own if check == "eigene" else yt
                fold = _folds(pool, folds, rng)
                if check == "fremd":
                    splits = [(own, yt)]
                else:
                    base = [] if check == "eigene" else own
                    splits = [(base + [c for c in pool if fold[c["key"]] != g], [c for c in pool if fold[c["key"]] == g])
                              for g in range(folds)]  # fmt: skip
                t0 = time.time()
                res = _splits(splits, seeds, epochs, dev, rng, size, 10000 * rep)
                _save(f, {"key": key, "splits": res})
                print(f"  {check} {size} {variant} w{rep}: {time.time() - t0:.0f} s, {res[0]['n_par']} Parameter", flush=True)


# ------------------------------------------------------------------------------------------------ Kennzahlen
def tally(rows: list[dict]) -> dict:
    """Schritt-Kennzahlen über Clips: gefunden = beide Zeiten ±1 s; F1 aus gefunden / annotiert / erkannt."""
    n, det = sum(r["n"] for r in rows), sum(r["det"] for r in rows)
    hit = sum(abs(g) <= 1 and abs(q) <= 1 for r in rows for g, q in zip(r["eg"], r["er"]))
    eg = np.array([x for r in rows for x in r["eg"]]); er = np.array([x for r in rows for x in r["er"]])  # fmt: skip
    return dict(n=n, det=det, hit=hit, f1=2 * hit / max(n + det, 1), miss=int(np.isinf(eg).sum()), extra=sum(r["extra"] for r in rows),
                g10=float(np.mean(np.abs(eg) <= 1)), r10=float(np.mean(np.abs(er) <= 1)),
                clips=sum(r["timing_ok"] for r in rows), count=sum(r["count_ok"] for r in rows))  # fmt: skip


def frame_auc(clips, ph) -> float:
    y = np.concatenate([c["lab"]["y_hold"] for c in clips])
    return auc(np.concatenate([ph[c["key"]] for c in clips]), y == 1)


def net_result(clips, f: Path) -> dict | None:
    """Wertung einer Prüfung aus dem Speicher: je Clip, Bild-AUC ungesehen und auf den Trainingsclips."""
    if not f.exists():
        return None
    rows, ph, fit = {}, {}, []
    by = {c["key"]: c for c in clips}
    d = pickle.load(open(f, "rb"))
    steps = {}
    for sp in d["splits"]:
        for k, (p, q) in sp["test"].items():
            c = by[k]
            ph[k] = p.mean(0)
            steps[k] = [[s["t_grasp"], s["t_release"]]
                        for s in decode_steps(c["feat"]["t"], ph[k], q.mean(0), c["feat"]["ids"], sp["params"])]  # fmt: skip
            rows[k] = score(c["ann"], steps[k])
        tr = [by[k] for k in sp["fit"]] if all(k in by for k in sp["fit"]) else []
        if tr:
            fit.append(frame_auc(tr, sp["fit"]))
    return dict(rows=rows, steps=steps, auc=frame_auc([by[k] for k in ph], ph), fit=float(np.mean(fit)) if fit else np.nan,
                n_par=d["splits"][0]["n_par"], params=[sp["params"] for sp in d["splits"]])  # fmt: skip


def rule_rows(clips) -> dict:
    out = {}
    for c in clips:
        dirs = {"yt": YT_RULES} if c["set"] == "yt" else RULE_DIRS["ohne"]
        st = rule_steps(c, dirs)
        if st is not None:
            out[c["key"]] = score(c["ann"], st)
    return out


def report(modus: str, sizes: list[str], reps: list[int]) -> Path:
    from vidlearn.understand.second_look import _fmt, _sign_test

    own, yt = _load(modus), load_youtube()
    everything = own + yt
    easy = [c["key"] for c in yt if c["name"] not in HARD]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    L = [f"# Verstehen auf fremdem Material und Netzgröße ({modus} Labels, {len(reps)} Wiederholungen) – {stamp}", "",
         "Gefunden = Greifen und Ablegen je ±1 s. Offene Schritte (Zeit fehlt in der Annotation) werden nicht gewertet. "
         "Werte: Mittel (kleinster–größter) über die Wiederholungen. AUC = trennt das Netz Bilder mit und ohne Objekt in der "
         "Hand (0,5 = Zufall).", ""]  # fmt: skip
    head = ["| Verfahren | Parameter | Schritte gefunden | erkannt | F1 [%] | fehlt | überzählig | Greifen ±1 s [%] | Ablegen ±1 s [%] | "
            "Clips ganz richtig | Schrittzahl richtig | AUC ungesehen | AUC Training |", "|---|" + "---|" * 12]  # fmt: skip
    res = {(ch, s, r): net_result(everything, _file(modus, s, r, ch)) for ch in CHECKS for s in sizes for r in reps}

    def line(name, n_par, tallies, aucs=None, fits=None):
        g = lambda k, pct=False: _fmt([t[k] for t in tallies], pct)  # noqa: E731
        a = "–" if not aucs else f"{np.mean(aucs):.3f}"
        b = "–" if not fits else f"{np.mean(fits):.3f}"
        return (f"| {name} | {n_par} | {g('hit')} / {tallies[0]['n']} | {g('det')} | {g('f1', True)} | {g('miss')} | {g('extra')} | "
                f"{g('g10', True)} | {g('r10', True)} | {g('clips')} | {g('count')} | {a} | {b} |")  # fmt: skip

    titles = {"eigene": "Eigene Clips (61, Kreuzvalidierung)", "fremd": "YouTube ungesehen (Training nur eigene 61 Clips)",
              "gemischt": "YouTube mit YouTube-Clips im Training (61 + 12 → 3 ungesehene, Faltungen)"}  # fmt: skip
    for ch in CHECKS:
        pool = own if ch == "eigene" else yt
        rr = rule_rows(pool)
        groups = [("", [c["key"] for c in pool])] + ([(" – ohne YT15/YT23", easy)] if ch != "eigene" else [])
        for suffix, keys in groups:
            L += [f"## {titles[ch]}{suffix}", "", *head]
            for s in sizes:
                R = [res[(ch, s, r)] for r in reps if res[(ch, s, r)]]
                if R:
                    L.append(line(f"Netz {s}", R[0]["n_par"], [tally([x["rows"][k] for k in keys]) for x in R],
                                  [x["auc"] for x in R], [x["fit"] for x in R]))  # fmt: skip
            L.append(line("Regeln", "–", [tally([rr[k] for k in keys if k in rr])]))
            L.append("")
        ks = [c["key"] for c in pool]
        for s in sizes:
            R = [res[(ch, s, r)] for r in reps if res[(ch, s, r)]]
            B = [res[(ch, "standard", r)] for r in reps if res[(ch, "standard", r)]]
            if not R:
                continue
            f1 = [round(float(np.mean([tally([x["rows"][k]])["f1"] for x in R])), 6) for k in ks]
            up, dn, p = _sign_test([tally([rr[k]])["f1"] for k in ks], f1)
            t = f"- Netz {s} gegen Regeln, F1 je Clip: {up} besser, {dn} schlechter (p = {p:.2f})"
            if s != "standard" and B:
                b1 = [round(float(np.mean([tally([x["rows"][k]])["f1"] for x in B])), 6) for k in ks]
                up, dn, p = _sign_test(b1, f1)
                t += f"; gegen Standardgröße: {up} besser, {dn} schlechter (p = {p:.2f})"
            L.append(t)
        L.append("")
    L += ["## Je YouTube-Clip (Schritte gefunden, Mittel der Wiederholungen, Standardgröße)", "",
          "| Clip | annotiert | Regeln gefunden / erkannt | Netz fremd gefunden / erkannt | Netz gemischt gefunden / erkannt | "
          "AUC fremd | AUC gemischt |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    rr = rule_rows(yt)
    for c in yt:
        k = c["key"]
        cells, aucs = [], []
        for ch in ("fremd", "gemischt"):
            R = [res[(ch, "standard", r)] for r in reps if res[(ch, "standard", r)]]
            T = [tally([x["rows"][k]]) for x in R]
            cells.append(f"{np.mean([t['hit'] for t in T]):.1f} / {np.mean([t['det'] for t in T]):.1f}" if T else "–")
            pk = [pickle.load(open(_file(modus, "standard", r, ch), "rb")) for r in reps if _file(modus, "standard", r, ch).exists()]
            aucs.append(np.mean([frame_auc([c], {k: sp["test"][k][0].mean(0)}) for d in pk for sp in d["splits"] if k in sp["test"]])
                        if pk else np.nan)  # fmt: skip
        t = tally([rr[k]])
        L.append(f"| {c['name']} | {t['n']} | {t['hit']} / {t['det']} | {cells[0]} | {cells[1]} | {aucs[0]:.2f} | {aucs[1]:.2f} |")
    out = Path("data/eval") / f"verstehen_youtube_{modus}_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"Bericht: {out}")
    return out
