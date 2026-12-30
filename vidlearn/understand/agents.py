"""Gremium: mehrere Agenten sehen dasselbe Video, stimmen ab und spulen dort zurück, wo sie sich uneinig sind (Idee des Nutzers).

Agenten mit verschiedenen "Augen"; keiner teilt eine Eingabe mit einem anderen:
  hand       Handspur und Objekt-Spuren (MediaPipe, YOLOE, DINOv2)
  qwen       Bild-Sprach-Modell Qwen3.5-2B (watch.py)
  intern     Bild-Sprach-Modell InternVL3.5-2B, andere Bilderkennung, dieselben Fragen
  handlung   Video-Modell V-JEPA 2, erkennt Handlungen an der Bewegung (action.py)
  bewegung   Video-Modell InternVideo2 L/14, dieselben Handlungsklassen, anders vortrainiert (internvideo2.py)
Jeder Agent ist ein kleines Netz, das nur die Eindrücke *seines* Beobachters in "die Hand hält etwas" (je Bild, 0…1) übersetzt,
gelernt auf den annotierten eigenen Clips. Alle kennen die Schnittmarken, sonst nichts Gemeinsames.

Ablauf (`committee`):
  1. Jeder Agent sieht den Clip einmal (erster Durchgang).
  2. Abstimmung je Bild: "mittel" (mittlere Überzeugung) oder "mehrheit" (jeder hat eine Stimme).
  3. Zurückspulen an den UNCLEAR_SHARE Stellen mit der größten Uneinigkeit: Dort zählt der zweite, genauere Blick der Agenten,
     und es wird neu abgestimmt. Gegenprobe "zufall": gleich viel zurückgespult, aber an verschobenen Stellen.
  4. Aus der Abstimmung werden Schritte; `support` zählt, wie viele Agenten einen Schritt für sich allein genauso sehen – zu
     wenige heißt "nicht verstanden".
Zum Vergleich gibt es ein Netz, das alle Eindrücke auf einmal bekommt ("alle"): Es lernt selbst, wem es wann glaubt.

Bewertet wird jeder Clip nur von Netzen, die ihn nicht gesehen haben; Dekodier-Parameter kommen aus inneren Faltungen, für die
Abstimmung aus der Abstimmung derselben inneren Vorhersagen. Die YouTube-Testhälfte wird nie gelesen."""
from __future__ import annotations

import copy
import pickle
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from vidlearn.understand import action
from vidlearn.understand.committee import near
from vidlearn.understand.decode import decode_steps
from vidlearn.understand.inputs import _at, unclear_mask
from vidlearn.understand.train import INNER_FOLDS, choose_params, predict, score, train_many
from vidlearn.understand.watch import FIRST, REWIND, WATCH_DIR, load_watch

AGENTS = ("hand", "qwen", "intern", "handlung")
WATCH_DIRS = {"qwen": WATCH_DIR, "intern": Path("data/understand/intern_blick")}
ACTION_DIRS = {"handlung": action.ACTION_DIR, "bewegung": action.MOTION_DIR}
OUT = Path("data/understand/ohne/agenten")
CUT_COLUMNS = (1, 2, 3)  # Spalten von feat["C"], die nur aus den Schnitten kommen (0 und 4: Hand- bzw. Objekterkennung)
CHECKS = ("eigene", "setb", "fremd", "gemischt")


# ------------------------------------------------------------------------------------------------ Eindrücke der Agenten
def _vlm_view(c: dict, who: str, close: bool) -> np.ndarray:
    t = c["feat"]["t"]
    looks = (c.get("looks") or {}).get(who) or load_watch(c["set"], c["stem"], WATCH_DIRS[who]) or {}
    names = FIRST + (REWIND if close else ())
    if any(n not in looks for n in names):
        raise SystemExit(f"Blicke fehlen für {c['key']} ({who}) – erst scripts/watch_videos.py --zuschauer {who}")
    X = [_at(t, looks[n]) for n in names]
    return np.stack([*X, np.mean(X[:2], 0)], 1)


def _action_view(c: dict, who: str, close: bool) -> np.ndarray:
    d = (c.get("looks") or {}).get(who) or action.load_looks(c["set"], c["stem"], ACTION_DIRS[who])
    names = action.FIRST + (action.REWIND if close else ())
    if any(n not in d for n in names):
        raise SystemExit(f"Blicke fehlen für {c['key']} ({who}) – erst scripts/watch_videos.py --zuschauer {who}")
    t, lab = c["feat"]["t"], action.class_names()
    cols = []
    for n in names:
        V = action.verb_features(d[n]["p"], lab)
        cols += [np.interp(t, d[n]["t"], v) for v in V.T]
    return np.stack(cols, 1)


def view(c: dict, agent: str, close: bool = False) -> dict:
    """Clip (train._load), wie ihn dieser Agent sieht; close = mit dem zweiten, genaueren Blick (die Hand-Agentin hat keinen)."""
    if agent == "hand":
        return c
    parts = agent.split("+")  # "hand+qwen+…" = ein Netz mit allen Eindrücken
    X = np.concatenate([_action_view(c, a, close) if a in ACTION_DIRS else _vlm_view(c, a, close) for a in parts if a != "hand"], 1)
    c = copy.copy(c)
    f = c["feat"] = dict(c["feat"])
    if "hand" in parts:
        f["H"] = np.concatenate([f["H"], X], 1).astype(np.float32)
    else:
        f["H"] = X.astype(np.float32)
        f["ids"] = np.full_like(f["ids"], -1)
        C = np.zeros_like(f["C"])
        C[:, CUT_COLUMNS] = f["C"][:, CUT_COLUMNS]
        f["C"] = C
        c["emb"] = None
    return c


# ------------------------------------------------------------------------------------------------ Lernen
def splits(own: list[dict], yt: list[dict], check: str, rep: int, folds: int = 5) -> tuple[list[tuple[list[str], list[str]]], int]:
    """[(Trainingsclips, Testclips)] als Schlüssel; für alle Agenten gleich. "anwendung@<Kennung>" = Prüfung "anwendung" mit
    zusätzlichen Clips (apply.train_final); die Kennung hält nur die Zwischenspeicher auseinander."""
    from vidlearn.understand.unseen import _folds

    check = check.split("@")[0]
    fold = _folds(own, folds, np.random.default_rng(500 + rep))
    ks = [c["key"] for c in own]
    if check == "setb":
        sb = {c["key"] for c in own if c["set"] == "setb"}
        return [([k for k in ks if k not in sb], [k for k in ks if k in sb])], 700 + rep
    if check == "fremd":
        return [(ks, [c["key"] for c in yt])], 800 + rep
    if check == "gemischt":  # Faltungen über die YouTube-Clips: eigene + übrige YouTube-Clips → ungesehene YouTube-Clips
        fy = _folds(yt, folds, np.random.default_rng(600 + rep))
        return [(ks + [k for k in fy if fy[k] != g], [k for k in fy if fy[k] == g]) for g in range(folds)], 850 + rep
    if check == "anwendung":  # wie das fertige Modell der Pipeline (apply.py): eigene + YouTube-Clips. Set B als fremdes
        # Material nur von Netzen, die keinen Set-B-Clip kennen; alle anderen Clips aus Faltungen über alles
        sb, both = {c["key"] for c in own if c["set"] == "setb"}, own + yt
        f, ak = _folds(both, folds, np.random.default_rng(650 + rep)), [c["key"] for c in both]
        out = [([k for k in ak if k not in sb], [k for k in ak if k in sb])]
        return out + [([k for k in ak if f[k] != g], [k for k in ak if f[k] == g and k not in sb]) for g in range(folds)], 950 + rep
    return [([k for k in ks if fold[k] != g], [k for k in ks if fold[k] == g]) for g in range(folds)], 900 + rep


def agent_file(check: str, agent: str, close: bool, epochs: int, rep: int) -> Path:
    return OUT / f"{check}_{agent.replace('+', '-')}{'_nah' if close else ''}_e{epochs}_w{rep}.pkl"


def learn(own, yt, agent: str, close: bool, checks, reps, epochs: int, seeds: int = 3) -> None:
    """Agent in allen Prüfungen trainieren: je Teilung innere Faltungen (Dekodier-Parameter, Abstimmung) + seeds Netze."""
    import torch

    todo = [(ch, r) for ch in checks for r in reps if not agent_file(ch, agent, close, epochs, r).exists()]
    if not todo:
        return
    torch.set_num_threads(4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    by = {c["key"]: view(c, agent, close) for c in own + yt}
    for check, rep in todo:
        t0 = time.time()
        sp, seed = splits(own, yt, check, rep)
        rng = np.random.default_rng(seed)
        jobs, plan = [], []
        for i, (tr, _) in enumerate(sp):
            part = [[tr[j] for n, j in enumerate(rng.permutation(len(tr))) if n % INNER_FOLDS == k] for k in range(INNER_FOLDS)]
            part = [[k for k in tr if k in set(p)] for p in part]
            plan.append(part)
            jobs += [([by[k] for k in tr if k not in set(p)], 10000 * rep + 1000 * i + 100 + n) for n, p in enumerate(part)]
            full = [by[k] for k in tr]
            jobs += [(full, 10000 * rep + 1000 * i + s) for s in range(seeds)]
        nets, n = train_many(jobs, epochs, dev), INNER_FOLDS + seeds
        out = []
        for i, (tr, te) in enumerate(sp):
            mine = nets[i * n : (i + 1) * n]
            inner = {k: predict([mine[f]], by[k], dev)[0] for f in range(INNER_FOLDS) for k in plan[i][f]}
            out.append({"inner": inner, "test": {k: predict(mine[INNER_FOLDS:], by[k], dev)[0] for k in te}})
        f = agent_file(check, agent, close, epochs, rep)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        pickle.dump(out, open(tmp, "wb"))
        tmp.replace(f)
        print(f"  {agent}{' (zweiter Blick)' if close else ''} {check} e{epochs} w{rep}: {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------ Abstimmung
def vote(P: list[np.ndarray], mode: str = "mittel") -> np.ndarray:
    """Abstimmung je Bild: mittlere Überzeugung oder Stimmenanteil."""
    X = np.stack(P)
    return X.mean(0) if mode == "mittel" else (X > 0.5).mean(0)


def committee(t: np.ndarray, first: list[np.ndarray], second: list[np.ndarray] | None = None, rewind: str | None = None,
              mode: str = "mittel", key: str = "") -> np.ndarray:  # fmt: skip
    """Abstimmung mit Zurückspulen: An den unklarsten Stellen ersetzt der zweite Blick jedes Agenten den ersten.
    rewind: None | "gezielt" | "zufall" (Gegenprobe) | "alles"."""
    if rewind is None:
        return vote(first, mode)
    m = np.ones(len(t), bool) if rewind == "alles" else unclear_mask(t, first)
    if rewind == "zufall":
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        m = np.roll(m, int(rng.integers(len(t) // 4, max(3 * len(t) // 4, len(t) // 4 + 1))))
    return vote([np.where(m, b, a) for a, b in zip(first, second)], mode)


def support(step, single: list[list]) -> int:
    """So viele Agenten sehen denselben Schritt auch für sich allein (beide Zeiten ±1 s)."""
    return sum(any(near(step, s) for s in st) for st in single)


def _steps(c: dict, p: np.ndarray, params: dict) -> list[list[float]]:
    ids = np.full((len(p), 1), -1)
    return [[s["t_grasp"], s["t_release"]] for s in decode_steps(c["feat"]["t"], p, np.zeros((len(p), 1)), ids, params)]


def decide(clips: list[dict], check: str, rep: int, who: list[str], epochs: dict[str, int], rewind: str | None = None,
           mode: str = "mittel") -> dict:  # fmt: skip
    """Urteil des Gremiums über alle Testclips einer Prüfung: {"rows", "steps", "p"} je Clip. Ein Agent allein = who mit einem
    Namen. Dekodier-Parameter aus derselben Abstimmung auf den inneren (ungesehenen) Vorhersagen."""
    by = {c["key"]: c for c in clips}
    load = lambda a, close: pickle.load(open(agent_file(check, a, close, epochs[a], rep), "rb"))  # noqa: E731
    one = [load(a, False) for a in who]
    two = [load(a, a != "hand") for a in who] if rewind else None
    rows, steps, ph = {}, {}, {}
    for i in range(len(one[0])):

        def fuse(part, k):
            t = by[k]["feat"]["t"]
            return committee(t, [d[i][part][k] for d in one], [d[i][part][k] for d in two] if two else None, rewind, mode, k)

        tr = [by[k] for k in one[0][i]["inner"]]
        inner = {c["key"]: fuse("inner", c["key"]) for c in tr}
        dummy = [{**c, "feat": {**c["feat"], "ids": np.full((len(c["feat"]["t"]), 1), -1)}} for c in tr]
        params = choose_params(dummy, {k: (p, np.zeros((len(p), 1))) for k, p in inner.items()})
        for k in one[0][i]["test"]:
            ph[k] = fuse("test", k)
            steps[k] = _steps(by[k], ph[k], params)
            rows[k] = score(by[k]["ann"], steps[k])
    return {"rows": rows, "steps": steps, "p": ph}


# ------------------------------------------------------------------------------------------------ Bericht
NAMES = {"hand": "Hände/Objekte", "qwen": "Qwen", "intern": "InternVL", "handlung": "V-JEPA 2", "bewegung": "InternVideo2"}
TITLES = {"eigene": "Eigene Clips (61, Kreuzvalidierung)", "setb": "Set B, gelernt nur auf Training + T1–T23",
          "fremd": "YouTube-Entwicklung, gelernt nur auf eigenen Clips",
          "gemischt": "YouTube-Entwicklung, gelernt auf eigenen und den übrigen 12 YouTube-Clips"}  # fmt: skip
MIN_SUPPORT = 2  # so viele Agenten müssen einen Schritt für sich genauso sehen, damit er als verstanden gilt


def frame_auc(clips: list[dict], ph: dict[str, np.ndarray]) -> float:
    from vidlearn.understand.uncertainty import auc

    by = {c["key"]: c for c in clips}
    return auc(np.concatenate([ph[k] for k in ph]), np.concatenate([by[k]["lab"]["y_hold"] for k in ph]) == 1)


_CLIPS: list[dict] = []  # Clips im Arbeitsprozess


def _init(clips):
    import torch

    torch.set_num_threads(1)
    _CLIPS[:] = clips


def _one(job):
    return decide(_CLIPS, *job)


def decide_all(clips: list[dict], jobs: list[tuple], workers: int = 6) -> list[dict]:
    """decide für viele Aufträge (check, rep, who, epochs, rewind, mode) in mehreren Prozessen."""
    slim = [{k: v for k, v in c.items() if k != "emb"} for c in clips]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(slim,)) as ex:
        return list(ex.map(_one, jobs))


def choose_epochs(clips, who, reps, options) -> dict[str, int]:
    """Trainingsdauer je Agent nur nach den eigenen Clips: meiste gefundene Schritte in der Kreuzvalidierung, bei Gleichstand kürzer."""
    from vidlearn.understand.unseen import tally

    jobs = [("eigene", r, [a], {a: e}, None, "mittel") for a in who for e in options for r in reps]
    hits: dict[tuple, list] = {}
    for j, x in zip(jobs, decide_all(clips, jobs)):
        hits.setdefault((j[2][0], j[3][j[2][0]]), []).append(tally(list(x["rows"].values()))["hit"])
    return {a: max(options, key=lambda e: (round(float(np.mean(hits[a, e])), 6), -e)) for a in who}  # noqa: B023


def report(who: list[str], reps: list[int], options: list[int], joint: list[str] = (), epochs: dict[str, int] | None = None) -> Path:
    from vidlearn.understand.second_look import _fmt, _sign_test
    from vidlearn.understand.train import _load
    from vidlearn.understand.unseen import load_youtube, rule_rows, tally

    own, yt = _load("ohne"), load_youtube()
    clips = own + yt
    ep = epochs or choose_epochs(clips, [*who, *joint], reps, options)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    short = lambda a: " + ".join(NAMES[x] for x in a.split("+"))  # noqa: E731
    image = [a for a in who if a != "hand"]
    runs = [(f"{short(a)} allein", [a], None, "mittel") for a in who]
    runs += [(f"Gremium {short('+'.join(w))}", w, None, "mittel")
             for w in ([who[:2]] if len(who) > 2 else []) + ([image] if len(image) > 1 else [])]  # fmt: skip
    full = "Gremium aller Agenten"
    runs += [(full, who, None, "mittel"), (f"{full}, Mehrheit statt Mittel", who, None, "mehrheit"),
             (f"{full}, bei Uneinigkeit zurückgespult", who, "gezielt", "mittel"), (f"{full}, an zufälligen Stellen zurückgespult", who, "zufall", "mittel"),
             (f"{full}, alles zurückgespult", who, "alles", "mittel")]  # fmt: skip
    runs += [(f"ein Netz mit allem ({short(j)})", [j], None, "mittel") for j in joint]
    L = [f"# Gremium: mehrere Agenten sehen das Video ({len(reps)} Wiederholungen, ohne Labels) – {stamp}", "",
         "Gefunden = Greifen und Ablegen je ±1 s. Jeder Clip wird nur von Netzen bewertet, die ihn nicht gesehen haben. Trainingsdauer je Agent "
         "nach den eigenen Clips gewählt: " + ", ".join(f"{short(a)} {e}" for a, e in ep.items()) + " Durchgänge. Werte: Mittel (kleinster–größter).", ""]  # fmt: skip
    jobs = [(check, r, w, ep, rw, mode) for check in CHECKS for _, w, rw, mode in runs for r in reps]
    done = iter(decide_all(clips, jobs))
    for check in CHECKS:
        R = {n: [next(done) for _ in reps] for n, *_ in runs}
        ks = sorted(R[full][0]["rows"])
        rr = rule_rows([c for c in clips if c["key"] in set(ks)])
        L += [f"## {TITLES[check]}", "", "| Verfahren | gefunden | erkannt | F1 [%] | fehlt | überzählig | Clips ganz richtig | AUC „hält“ |",
              "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for n, X in R.items():
            T = [tally(list(x["rows"].values())) for x in X]
            g = lambda k, pct=False: _fmt([x[k] for x in T], pct)  # noqa: E731,B023
            L.append(f"| {n} | {g('hit')} / {T[0]['n']} | {g('det')} | {g('f1', True)} | {g('miss')} | {g('extra')} | {g('clips')} | "
                     f"{np.mean([frame_auc(clips, x['p']) for x in X]):.3f} |")
        T = tally(list(rr.values()))
        L += [f"| Regeln | {T['hit']} / {T['n']} | {T['det']} | {100 * T['f1']:.0f} | {T['miss']} | {T['extra']} | {T['clips']} | – |", ""]
        f1 = lambda X: [round(float(np.mean([tally([x["rows"][k]])["f1"] for x in X])), 6) for k in ks]  # noqa: E731,B023
        res = {**R, "Regeln": [{"rows": rr}]}
        best = max((f"{short(a)} allein" for a in who), key=lambda n: np.mean([tally(list(x["rows"].values()))["hit"] for x in R[n]]))  # noqa: B023
        pairs = [(full, "Regeln"), (full, best), (f"{full}, bei Uneinigkeit zurückgespult", full),
                 (f"{full}, bei Uneinigkeit zurückgespult", f"{full}, an zufälligen Stellen zurückgespult")]  # fmt: skip
        pairs += [(f"ein Netz mit allem ({short(j)})", full) for j in joint]
        for a, b in pairs:
            up, dn, p = _sign_test(f1(res[b]), f1(res[a]))
            L.append(f"- {a} gegen {b}: {up} Clips besser, {dn} schlechter (p = {p:.3f})")
        L += ["", *_independence(clips, R, who, short), "", *_understood(clips, R, who, short, full), ""]
    out = Path("data/eval") / f"verstehen_gremium_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"Bericht: {out}")
    return out


def _independence(clips, R, who, short) -> list[str]:
    """Irren die Agenten gemeinsam? Zusammenhang ihrer Fehler je Bild (0 = unabhängig, 1 = immer dieselben Fehler)."""
    by = {c["key"]: c for c in clips}
    X = R[f"{short(who[0])} allein"]
    ks = sorted(X[0]["p"])
    y = np.concatenate([by[k]["lab"]["y_hold"] for k in ks]) == 1
    E = {a: [((np.concatenate([x["p"][k] for k in ks]) > 0.5) != y).astype(float) for x in R[f"{short(a)} allein"]] for a in who}
    L = ["Falsche Bilder je Agent: " + ", ".join(f"{short(a)} {100 * np.mean(E[a]):.0f} %" for a in who)
         + ". Zusammenhang der Fehler (0 = unabhängig): "]  # fmt: skip
    L[0] += ", ".join(f"{short(a)}/{short(b)} {np.mean([np.corrcoef(u, v)[0, 1] for u, v in zip(E[a], E[b])]):.2f}"
                      for i, a in enumerate(who) for b in who[i + 1 :]) + "."  # fmt: skip
    return L


def _understood(clips, R, who, short, full) -> list[str]:
    """Wie verlässlich sind Schritte des Gremiums, die k Agenten für sich allein genauso sehen?"""
    by = {c["key"]: c for c in clips}
    A = np.zeros((len(who) + 1, 2))
    for w, x in enumerate(R[full]):
        for k, steps in x["steps"].items():
            ann = [a for a in by[k]["ann"] if None not in a]
            single = [R[f"{short(a)} allein"][w]["steps"][k] for a in who]
            for s in steps:
                n = support(s, single)
                A[n] += 1, any(near(s, a) for a in ann)
    A /= len(R[full])
    L = ["| Schritt des Gremiums, einzeln genauso gesehen von | Schritte | davon richtig [%] |", "|---|---|---|"]
    for n in range(len(who), -1, -1):
        L.append(f"| {n} Agenten | {A[n, 0]:.1f} | {100 * A[n, 1] / A[n, 0]:.0f} |" if A[n, 0] else f"| {n} Agenten | 0 | – |")
    ok, no = A[MIN_SUPPORT:].sum(0), A[:MIN_SUPPORT].sum(0)
    L += ["", f"Verstanden (mindestens {MIN_SUPPORT} Agenten): {ok[0]:.1f} Schritte, {100 * ok[1] / max(ok[0], 1e-9):.0f} % richtig; nicht verstanden: "
          f"{no[0]:.1f} Schritte, {100 * no[1] / max(no[0], 1e-9):.0f} % richtig."]  # fmt: skip
    return L
