"""Mehrere Beobachter ausgewertet: Einigkeit als Lehrer, Vergleich der Eingabe-Fassungen, sicher / nicht verstanden.

teach          Hand-Netz und Zuschauer-Netz lernen nur auf den eigenen Clips; wo sie sich mit Regeln und Tracker einig sind,
               werden Stellen unannotierter YouTube-Clips Trainingsdaten. Geprüft wird auf YouTube-Clips, die auch ohne
               Label nie im Training waren.
report_inputs  Bericht: Zuschauer als Eingabe, Zurückspulen (überall / an unklaren Stellen / zufällig), Schüler der Einigkeit
certainty      je Schritt der Pipeline: wie viele andere Beobachter bestätigen ihn – Güte der Auswahl auf ungesehenen Clips und
               Urteil je Clip (data/understand/sicherheit.json), das die Datenmaschine nutzen kann
Die YouTube-Testhälfte wird hier nie gelesen."""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

from vidlearn.understand.train import RULE_DIRS, _load, predict, predict_seeds, rule_steps, score, train_many
from vidlearn.understand.unseen import (CHECKS, YT_FEAT, _done, _file, _folds, _key, _rules, _save, load_youtube, net_result, rule_rows, tally,
                                        variant_clips)  # fmt: skip

STATUS_FILE = Path("data/understand/sicherheit.json")


# ------------------------------------------------------------------------------------------------ Einigkeit als Lehrer
def load_reserve() -> list[dict]:
    """Unannotierte YouTube-Reserve (Clips, die nicht zur Entwicklungs- oder Testhälfte gehören)."""
    out = []
    for f in sorted(YT_FEAT.glob("R*_netz.pkl")):
        d = pickle.load(open(f, "rb"))
        stem = d["meta"]["stem"]
        out.append(dict(key=f"reserve:{stem}", set="reserve", name=stem, stem=stem, feat=d["feat"], emb=d["emb"], lab=None, ann=None))
    return out


def observer_holds(c: dict, modus: str, nets: dict[str, np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """(Zuschauer, [Regeln, Tracker, Hand-Netz]) – "hält" je Bild. nets: Vorhersagen der beiden Netze für diesen Clip."""
    from vidlearn.understand.committee import TRACKER_DIRS
    from vidlearn.understand.inputs import hold_state

    t = c["feat"]["t"]
    st = [_rules(c, modus), rule_steps(c, TRACKER_DIRS)]
    if any(x is None for x in st):
        raise SystemExit(f"Schritte der Regeln oder des Zustands-Trackers fehlen für {c['key']}")
    return nets["zuschauer"], [hold_state(x, t) for x in st] + [nets["hand"]]


def teach(modus: str, reps: list[int], folds: int, seeds: int, epochs: int, variant: str, watcher_variant: str, levels) -> None:
    """Einigkeit als Lehrer: Hand-Netz und Zuschauer-Netz lernen auf den 61 eigenen Clips; wo sie sich mit Regeln und Tracker
    einig sind, bekommen unannotierte YouTube-Clips Labels (committee.agree_labels). Schüler = eigene Clips + diese Clips
    (Gewicht PSEUDO_W), geprüft auf der YouTube-Faltung, die nicht dabei war. Dekodier-Parameter wie in der Prüfung
    "fremd" derselben Fassung → der Vergleich dagegen ist gepaart. Die Annotationen der YouTube-Clips gehen nur in die Wertung
    und in die Angabe der Label-Güte ein, nie ins Training."""
    import torch

    from vidlearn.understand.committee import agree_labels
    from vidlearn.understand.train import PSEUDO_W

    torch.set_num_threads(4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    own, yt, res = _load(modus), load_youtube(), load_reserve()
    key = _key(folds, seeds, epochs, own + yt + res, variant, watcher_variant)
    if all(_done(_file(modus, "standard", r, f"lehrer-{lv}", variant), key) for r in reps for lv in levels):
        return
    S = {v: (variant_clips(own, v, modus), variant_clips(yt + res, v, modus)) for v in {"hand", watcher_variant, variant}}
    truth = {c["key"]: c["lab"]["y_hold"] for c in yt}
    for rep in reps:
        t0 = time.time()
        teachers = {}
        for name, v in (("hand", "hand"), ("zuschauer", watcher_variant)):
            nets = train_many([(S[v][0], 10000 * rep + 500 + s) for s in range(seeds)], epochs, dev)
            teachers[name] = {c["key"]: predict(nets, c, dev)[0] for c in S[v][1]}
        base = pickle.load(open(_file(modus, "standard", rep, "fremd", variant), "rb"))["splits"][0]["params"]
        fold = _folds(yt, folds, np.random.default_rng(500 + rep))
        for lv in levels:
            f = _file(modus, "standard", rep, f"lehrer-{lv}", variant)
            if _done(f, key):
                continue
            pseudo, quality = {}, {}
            for raw, c in zip(yt + res, S[variant][1]):
                k = c["key"]
                y = agree_labels(*observer_holds(raw, modus, {n: teachers[n][k] for n in teachers}), lv)
                pseudo[k] = {**c, "ann": None, "w": PSEUDO_W, "lab": {"y_hold": y, "y_obj": np.full(c["feat"]["ids"].shape, -1, np.float32)}}
                if k in truth:
                    quality[k] = [int(((y == v) & (truth[k] == v)).sum()) for v in (1, 0)] + [int((y == v).sum()) for v in (1, 0)] + [len(y)]
            pseudo = {k: c for k, c in pseudo.items() if (c["lab"]["y_hold"] >= 0).any()}
            sets = [S[variant][0] + [c for k, c in pseudo.items() if fold.get(k, -1) != g] for g in range(folds)]
            nets = train_many([(tr, 10000 * rep + 1000 * g + s) for g, tr in enumerate(sets) for s in range(seeds)], epochs, dev)
            out = []
            for g in range(folds):
                mine = nets[g * seeds : (g + 1) * seeds]
                te = [c for c in S[variant][1] if fold.get(c["key"], -1) == g]
                out.append(dict(params=base, test={c["key"]: predict_seeds(mine, c, dev) for c in te}, fit={},
                                n_par=sum(p.numel() for p in mine[0][0].parameters())))  # fmt: skip
            _save(f, {"key": key, "splits": out, "quality": quality})
            q = np.sum(list(quality.values()), 0)
            print(f"  lehrer-{lv} {variant} w{rep}: Labels hält {q[2] / q[4]:.0%} der Bilder ({q[0] / max(q[2], 1):.0%} richtig), frei "
                  f"{q[3] / q[4]:.0%} ({q[1] / max(q[3], 1):.0%} richtig), {time.time() - t0:.0f} s", flush=True)  # fmt: skip


# ------------------------------------------------------------------------------------------------ Vergleich der Fassungen
LINES = {"hand": "Netz Hände/Objekte (bisher)", "nur": "Netz nur Zuschauer", "plus": "Netz + Zuschauer",
         "nur_dicht": "Netz nur Zuschauer, alles zurückgespult", "plus_dicht": "Netz + Zuschauer, alles zurückgespult",
         "plus_gezielt": "Netz + Zuschauer, 30 % zurückgespult (unklare Stellen)",
         "plus_zufall": "Netz + Zuschauer, 30 % zurückgespult (Zufall)"}  # fmt: skip


def report_inputs(modus: str, variants: list[str], reps: list[int], student: str = "plus_dicht", levels=("mehrheit", "alle")) -> Path:
    """Vergleich der Eingabe-Fassungen, des Zurückspulens und der Einigkeit als Lehrer; gepaart je Clip."""
    from vidlearn.understand.second_look import _fmt, _sign_test

    own, yt = _load(modus), load_youtube()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    L = [f"# Mehrere Beobachter: Eingaben, Zurückspulen, Einigkeit als Lehrer ({modus} Labels, {len(reps)} Wiederholungen) – {stamp}", "",
         "Gefunden = Greifen und Ablegen je ±1 s, jeder Clip nur von Netzen bewertet, die ihn nicht gesehen haben. Werte: Mittel "
         "(kleinster–größter) über die Wiederholungen; Vergleiche gepaart je Clip (F1), p aus dem Vorzeichentest.", ""]  # fmt: skip
    head = ["| Verfahren | Schritte gefunden | erkannt | F1 [%] | fehlt | überzählig | Greifen ±1 s [%] | Ablegen ±1 s [%] | "
            "Clips ganz richtig | AUC „hält“ |", "|---|" + "---|" * 9]  # fmt: skip
    titles = {"eigene": "Eigene Clips (61, Kreuzvalidierung)", "fremd": "YouTube ungesehen (Training nur eigene 61 Clips)",
              "gemischt": "YouTube mit annotierten YouTube-Clips im Training (61 + 12 → 3 ungesehene)"}  # fmt: skip

    def line(name, R):
        T = [tally(list(x["rows"].values())) for x in R]
        g = lambda k, pct=False: _fmt([t[k] for t in T], pct)  # noqa: E731
        a = f"{np.mean([x['auc'] for x in R]):.3f}" if "auc" in R[0] else "–"
        return (f"| {name} | {g('hit')} / {T[0]['n']} | {g('det')} | {g('f1', True)} | {g('miss')} | {g('extra')} | {g('g10', True)} | "
                f"{g('r10', True)} | {g('clips')} | {a} |")  # fmt: skip

    def per_clip(R, ks):
        return [round(float(np.mean([tally([x["rows"][k]])["f1"] for x in R])), 6) for k in ks]

    for ch in CHECKS:
        pool = own if ch == "eigene" else yt
        ks = [c["key"] for c in pool]
        res = {v: [r for r in (net_result(own + yt, _file(modus, "standard", w, ch, v)) for w in reps) if r] for v in variants}
        if ch == "fremd":
            for lv in levels:
                name = f"Schüler der Einigkeit ({lv}), {LINES[student]}"
                res[name] = [r for r in (net_result(own + yt, _file(modus, "standard", w, f"lehrer-{lv}", student)) for w in reps) if r]
        res = {v: R for v, R in res.items() if R}
        rr = rule_rows(pool)
        res["Regeln"] = [{"rows": rr}]
        L += [f"## {titles[ch]}", "", *head]
        L += [line(LINES.get(v, v) + (f" – erst {len(R)} Wdh." if v != "Regeln" and len(R) < len(reps) else ""), R) for v, R in res.items()]
        L.append("")
        pairs = [(v, "Regeln") for v in variants] + [("plus", "hand"), ("plus_dicht", "plus"), ("nur_dicht", "nur"), ("plus_gezielt", "plus"),
                 ("plus_zufall", "plus"), ("plus_gezielt", "plus_zufall")] + [(v, student) for v in res if v.startswith("Schüler")]  # fmt: skip
        for a, b in pairs:
            if a in res and b in res:
                up, dn, p = _sign_test(per_clip(res[b], ks), per_clip(res[a], ks))
                L.append(f"- {LINES.get(a, a)} gegen {LINES.get(b, b)}: {up} Clips besser, {dn} schlechter (p = {p:.2f})")
        L.append("")
    q = [np.sum(list(pickle.load(open(f, "rb"))["quality"].values()), 0) for lv in levels for w in reps
         if (f := _file(modus, "standard", w, f"lehrer-{lv}", student)).exists()]  # fmt: skip
    if q:
        L += ["## Güte der Lehrer-Labels (YouTube-Entwicklung, Annotation nur zur Kontrolle)", "",
              "| Strenge | „hält“ [% der Bilder] | davon richtig [%] | „frei“ [% der Bilder] | davon richtig [%] |", "|---|---|---|---|---|"]
        for lv in levels:
            Q = [np.sum(list(pickle.load(open(f, "rb"))["quality"].values()), 0) for w in reps
                 if (f := _file(modus, "standard", w, f"lehrer-{lv}", student)).exists()]  # fmt: skip
            if Q:
                Q = np.sum(Q, 0)
                L.append(f"| {lv} | {100 * Q[2] / Q[4]:.0f} | {100 * Q[0] / max(Q[2], 1):.0f} | {100 * Q[3] / Q[4]:.0f} | "
                         f"{100 * Q[1] / max(Q[3], 1):.0f} |")
        L.append("")
    vs = [v for v in variants if all(_file(modus, "standard", w, "fremd", v).exists() for w in reps)]
    L += ["## Je YouTube-Clip (gefunden / erkannt, Prüfung „fremd“)", "", "| Clip | annotiert | Regeln | " + " | ".join(LINES[v] for v in vs) + " |",
          "|---|---|---|" + "---|" * len(vs)]  # fmt: skip
    res = {v: [net_result(own + yt, _file(modus, "standard", w, "fremd", v)) for w in reps] for v in vs}
    rr = rule_rows(yt)
    for c in yt:
        k = c["key"]
        cell = lambda R: f"{np.mean([tally([x['rows'][k]])['hit'] for x in R]):.1f} / {np.mean([tally([x['rows'][k]])['det'] for x in R]):.1f}"  # noqa: E731,B023
        t = tally([rr[k]])
        L.append(f"| {c['name']} | {t['n']} | {t['hit']} / {t['det']} | " + " | ".join(cell(res[v]) for v in vs) + " |")
    out = Path("data/eval") / f"verstehen_beobachter_{modus}_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"Bericht: {out}")
    return out


# ------------------------------------------------------------------------------------------------ sicher / nicht verstanden
def _observers(clips, modus: str, check: str, rep: int, watcher_variant: str, net_variant: str) -> dict[str, dict]:
    """Schritte aller Beobachter je Clip; die Netze aus Prüfungen, in denen der Clip ungesehen war."""
    from vidlearn.understand.committee import TRACKER_DIRS, clean

    nets = {n: net_result(clips, _file(modus, "standard", rep, check, v))["steps"]
            for n, v in (("hand", "hand"), ("zuschauer", watcher_variant), ("netz", net_variant))}  # fmt: skip
    out = {}
    for c in clips:
        out[c["key"]] = {"regeln": clean(_rules(c, modus)), "tracker": clean(rule_steps(c, TRACKER_DIRS)),
                         **{n: clean(s[c["key"]]) for n, s in nets.items()}}  # fmt: skip
    return out


RULESETS = {"kein Filter": (0, ()), "1 anderer": (1, ()), "2 andere": (2, ()), "Zuschauer": (1, ("zuschauer",)),
            "Zuschauer + 1": (2, ("zuschauer",)), "3 andere": (3, ())}  # fmt: skip


def certainty(modus: str, reps: list[int], watcher_variant: str = "nur_dicht", rule: str = "Zuschauer", write: bool = True,
              net_variant: str = "plus_dicht") -> Path:  # fmt: skip
    """Was taugt die Bestätigung durch andere Beobachter? Je Regel: behaltene Schritte und Anteil richtiger (beide Zeiten ±1 s),
    dazu ganze Clips – für die heutige Pipeline und für das Netz mit Zuschauer (Kandidat für die Pipeline, B4). Mit write:
    Urteil über die Schritte der Standardordner (data/from_video…, aus ihnen lernt der Roboter) nach STATUS_FILE, Mehrheit
    der Wiederholungen."""
    from vidlearn.understand.committee import clip_status, near

    own, yt = _load(modus), load_youtube()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    L = [f"# Sicher oder nicht verstanden? ({modus} Labels, {len(reps)} Wiederholungen) – {stamp}", "",
         "Bestätigt heißt: Ein anderer Beobachter (Regeln, Zustands-Tracker, Hand-Netz, Zuschauer-Netz; Netze auf ungesehenen Clips) sieht "
         "denselben Schritt, beide Zeiten ±1 s. Das Netz mit Zuschauer teilt seine Eingaben mit Hand- und Zuschauer-Netz. Richtig = "
         "Greifen und Ablegen ±1 s an der Annotation. Ein Clip gilt als verstanden, wenn alle seine Schritte sicher sind und keine zwei anderen Beobachter einen weiteren sehen; wirklich verstanden ist er, wenn Anzahl "
         "und alle Zeiten stimmen. Werte: Mittel über die Wiederholungen.", ""]  # fmt: skip
    own_obs = []
    for title, clips, check in (("Eigene Clips", own, "eigene"), ("YouTube-Entwicklung", yt, "fremd")):
        obs = [_observers(clips, modus, check, w, watcher_variant, net_variant) for w in reps]
        own_obs = own_obs or obs
        for base, what in (("regeln", "heutige Pipeline (Regeln)"), ("netz", LINES[net_variant])):
            L += [f"## {title} ({len(clips)} Clips) – Schritte aus: {what}", "", "| Bestätigung durch | Schritte behalten | davon richtig [%] | "
                  "richtige verloren | Clips behalten | davon wirklich verstanden [%] |", "|---|---|---|---|---|---|"]  # fmt: skip
            for name, (need, must) in RULESETS.items():
                A = np.zeros(5)
                for ob in obs:
                    for c in clips:
                        o = ob[c["key"]]
                        others = {n: x for n, x in o.items() if n not in (base, "netz")}
                        st = clip_status(o[base], others, need, must)
                        ann = [a for a in c["ann"] if None not in a]
                        good = [any(near((r["t_grasp"], r["t_release"]), a) for a in ann) for r in st["schritte"]]
                        keep = [r["sicher"] for r in st["schritte"]]
                        ok = bool(st["schritte"]) if need == 0 else st["verstanden"]
                        A += [sum(keep), sum(g and k for g, k in zip(good, keep)), sum(g and not k for g, k in zip(good, keep)), ok,
                              ok and score(c["ann"], o[base])["timing_ok"]]  # fmt: skip
                A /= len(obs)
                L.append(f"| {name} | {A[0]:.1f} | {100 * A[1] / max(A[0], 1e-9):.0f} | {A[2]:.1f} | {A[3]:.1f} | {100 * A[4] / max(A[3], 1e-9):.0f} |")
            L.append("")
    status = {"stempel": stamp, "regel": rule, "zuschauer": watcher_variant, "clips": {}}
    L += [f"## Urteil über die Schritte der Standardordner (Regel „{rule}“, Mehrheit der Wiederholungen)", "",
          "| Clip | sichere Schritte | verstanden | Zeiten wirklich richtig |", "|---|---|---|---|"]  # fmt: skip
    need, must = RULESETS[rule]
    for c in own:
        steps = rule_steps(c, RULE_DIRS["mit"]) or []
        v = [clip_status(steps, {n: s for n, s in ob[c["key"]].items() if n not in ("regeln", "netz")}, need, must) for ob in own_obs]
        most = lambda xs: 2 * sum(xs) > len(v)  # noqa: E731,B023
        rows = [{"t_grasp": s[0], "t_release": s[1], "sicher": most([x["schritte"][i]["sicher"] for x in v])} for i, s in enumerate(steps)]
        ok = most([x["verstanden"] for x in v])
        status["clips"][c["stem"]] = {"set": c["set"], "verstanden": ok, "schritte": rows}
        L.append(f"| {c['key']} | {sum(r['sicher'] for r in rows)} / {len(rows)} | {'ja' if ok else '–'} | "
                 f"{'ja' if score(c['ann'], steps)['timing_ok'] else '–'} |")
    out = Path("data/eval") / f"verstehen_sicherheit_{modus}_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    if write:
        STATUS_FILE.write_text(json.dumps(status, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(L))
    print(f"Bericht: {out}")
    return out
