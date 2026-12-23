"""Training und ungesehene Bewertung des Verstehens-Netzes (Kreuzvalidierung nach Clip).

Je äußerer Faltung: innere Kreuzvalidierung über die Trainingsclips (INNER_FOLDS, je 1 Seed) liefert ungesehene
Vorhersagen aller Trainingsclips, daraus die Dekodier-Parameter (B1); dann Netz auf allen Trainingsclips (mehrere Seeds,
gemittelt) für die Clips der Faltung – kein Clip wird von einem Modell bewertet, das ihn gesehen hat. Zusätzlich
"Set B ungesehen": Training + T1–T23 → Set B. Mit unannotierten Clips (C1, selfsup.py) außerdem ein Schüler: der
Lehrer der Faltung liefert Pseudo-Labels, der Schüler lernt auf annotierten + Pseudo-Clips – gepaart in denselben
Faltungen bewertet. Vergleich mit den Regeln (Schritte aus <name>_task.json)."""
from __future__ import annotations

import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np

from vidlearn.understand.decode import decode_steps
from vidlearn.understand.features import labels, load_features

PSEUDO_W = 0.5  # Gewicht der Pseudo-Label-Clips im Verlust
UNLAB_DIR = Path("data/understand/youtube")  # unannotierte Clips (YouTube-Entwicklung + Reserve, nie die Testhälfte)
N_APP = 16  # Aussehen: so viele PCA-Komponenten der DINOv2-Einbettung je Spur
CROP = 240  # Trainingsausschnitt [Bilder à 0,1 s]
GRID = {"switch": [2.0, 4.0, 8.0, 16.0, 32.0, 64.0], "min_carry": [0.5, 1.0, 1.5], "min_gap": [0.3]}
RULE_DIRS = {"mit": {"train": "data/from_video", "test": "data/from_video_test", "setb": "data/from_video_setb"},
             "ohne": {s: f"data/eval_ohne_labels/{s}" for s in ("train", "test", "setb")}}  # fmt: skip
OE_DIRS = {"mit": {s: f"data/eval_oe_mit/{s}" for s in ("train", "test", "setb")},
           "ohne": {s: f"data/eval_oe_ohne/{s}" for s in ("train", "test", "setb")}}  # fmt: skip


# ------------------------------------------------------------------------------------------------ Daten
def _load(modus: str) -> list[dict]:
    from vidlearn.video.evaluation import load_annotations

    sets = {"train": "Trainings_Videos/Annotations.xml", "test": "Test_Videos/Test_Annotations.xml",
            "setb": "Test_Videos_2/Test_Annotations_2.xml"}  # fmt: skip
    clips = []
    for sname, apath in sets.items():
        anns = load_annotations(apath)
        root = Path("data/understand") / modus / sname
        for f in sorted(root.glob("*_netz.pkl")):
            d = pickle.load(open(f, "rb"))
            stem = d["meta"]["stem"]
            cands = [n for n in anns if stem == n or stem.startswith(n + "_")]  # längster Name zuerst (Video_1_Figure)
            name = max(cands, key=len) if cands else None
            if name is None:
                continue
            steps = [(s.grasp, s.release) for s in anns[name].steps]
            if any(g is None or r is None for g, r in steps):
                continue
            ck = Path(RULE_DIRS[modus][sname]) / f"{stem}_carries.pkl"
            carries = pickle.load(open(ck, "rb"))["carries"] if ck.exists() else None
            lab = labels(d["feat"], steps, carries)
            clips.append(dict(key=f"{sname}:{name}", set=sname, name=name, stem=stem, feat=d["feat"], emb=d["emb"],
                              lab=lab, ann=steps))  # fmt: skip
    return clips


def load_unlabeled() -> list[dict]:
    """Unannotierte Clips für die Selbstüberwachung (C1), ohne Labels."""
    out = []
    for f in sorted(UNLAB_DIR.glob("*_netz.pkl")):
        d = pickle.load(open(f, "rb"))
        stem = d["meta"]["stem"]
        out.append(dict(key=f"yt:{stem}", set="yt", name=stem, stem=stem, feat=d["feat"], emb=d["emb"], lab=None, ann=None))
    return out


def _pca(clips: list[dict]) -> tuple[np.ndarray, np.ndarray] | None:
    E = [c["emb"] for c in clips if c["emb"] is not None and len(c["emb"])]
    if not E:
        return None
    E = np.concatenate(E)
    mu = E.mean(0)
    _, _, Vt = np.linalg.svd(E - mu, full_matrices=False)
    return mu, Vt[:N_APP]


def _arrays(c: dict, pca) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = c["feat"]
    H = np.concatenate([f["H"], f["C"]], 1)
    O = f["O"]
    ids = f["ids"]
    app = np.zeros(ids.shape + (N_APP,), np.float32)
    if pca is not None and c["emb"] is not None and len(c["emb"]):
        proj = (c["emb"] - pca[0]) @ pca[1].T
        ok = ids >= 0
        app[ok] = proj[ids[ok]]
    return H, np.concatenate([O, app], -1), ids >= 0


def _norm(clips, pca):
    Hs, Os = [], []
    for c in clips:
        H, O, m = _arrays(c, pca)
        Hs.append(H); Os.append(O[m])  # fmt: skip
    H = np.concatenate(Hs); O = np.concatenate(Os)  # fmt: skip
    return (np.nanmean(H, 0), np.nanstd(H, 0) + 1e-6, np.nanmean(O, 0), np.nanstd(O, 0) + 1e-6)


def _prep(c, pca, st):
    import torch

    H, O, m = _arrays(c, pca)
    H = np.clip(np.nan_to_num((H - st[0]) / st[1]), -6, 6)
    O = np.clip(np.nan_to_num((O - st[2]) / st[3]), -6, 6) * m[..., None]
    return (torch.tensor(H, dtype=torch.float32), torch.tensor(O, dtype=torch.float32), torch.tensor(m))


# ------------------------------------------------------------------------------------------------ Training
def train_model(clips: list[dict], epochs: int, seed: int, dev: str):
    import torch
    import torch.nn as nn

    from vidlearn.understand.model import UnderstandNet

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pca = _pca(clips)
    st = _norm(clips, pca)
    data = [_prep(c, pca, st) for c in clips]
    yh = [torch.tensor(c["lab"]["y_hold"]) for c in clips]
    yo = [torch.tensor(c["lab"]["y_obj"]) for c in clips]
    wc = [float(c.get("w", 1.0)) for c in clips]
    net = UnderstandNet(data[0][0].shape[1], data[0][1].shape[2]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(epochs):
        order = rng.permutation(len(clips))
        for b0 in range(0, len(order), 8):
            hb, ob, mb, yhb, yob, wb = [], [], [], [], [], []
            for i in order[b0 : b0 + 8]:
                wb.append(wc[i])
                H, O, m = data[i]
                T = H.shape[0]
                L = min(CROP, T)
                s = int(rng.integers(0, T - L + 1))
                pad = CROP - L
                h = H[s : s + L].clone() + 0.05 * torch.randn(L, H.shape[1])
                if rng.random() < 0.3:  # Handausfälle nachahmen
                    a = int(rng.integers(0, L)); h[a : a + int(rng.integers(3, 15))] = 0  # fmt: skip
                hb.append(nn.functional.pad(h, (0, 0, 0, pad)))
                ob.append(nn.functional.pad(O[s : s + L], (0, 0, 0, 0, 0, pad)))
                mb.append(nn.functional.pad(m[s : s + L], (0, 0, 0, pad)))
                yhb.append(nn.functional.pad(yh[i][s : s + L], (0, pad), value=-1))
                yob.append(nn.functional.pad(yo[i][s : s + L], (0, 0, 0, pad), value=-1))
            hb, ob, mb = torch.stack(hb).to(dev), torch.stack(ob).to(dev), torch.stack(mb).to(dev)
            yhb, yob = torch.stack(yhb).to(dev), torch.stack(yob).to(dev)
            wb = torch.tensor(wb, device=dev)
            lh, lo = net(hb, ob, mb)
            mh = yhb >= 0
            mo = (yob >= 0) & mb
            wh = wb[:, None].expand_as(yhb)[mh]
            loss = (bce(lh[mh], yhb[mh]) * wh).sum() / wh.sum().clamp(min=1e-6)
            if mo.any():
                wo = wb[:, None, None].expand_as(yob)[mo]
                loss = loss + 0.5 * (bce(lo[mo], yob[mo]) * wo).sum() / wo.sum().clamp(min=1e-6)
            opt.zero_grad(); loss.backward(); opt.step()  # fmt: skip
    net.eval()
    return net, pca, st


def predict(models, c, dev):
    ph, po = predict_seeds(models, c, dev)
    return ph.mean(0), po.mean(0)


def predict_seeds(models, c, dev) -> tuple[np.ndarray, np.ndarray]:
    """Vorhersagen je Modell: p(hält) (Seeds, T), p(Objekt) (Seeds, T, K)."""
    import torch

    ph, po = [], []
    with torch.no_grad():
        for net, pca, st in models:
            H, O, m = _prep(c, pca, st)
            lh, lo = net(H[None].to(dev), O[None].to(dev), m[None].to(dev))
            ph.append(torch.sigmoid(lh)[0].cpu().numpy()); po.append(torch.sigmoid(lo)[0].cpu().numpy())  # fmt: skip
    return np.stack(ph), np.stack(po)


# ------------------------------------------------------------------------------------------------ Bewertung
def match(ann, det):
    pairs = []
    for i, a in enumerate(ann):
        for j, d in enumerate(det):
            ov = min(a[1], d[1]) - max(a[0], d[0])
            if ov > 0:
                pairs.append((ov, i, j))
    ua, ud, out = set(), set(), {}
    for _, i, j in sorted(pairs, reverse=True):
        if i not in ua and j not in ud:
            ua.add(i); ud.add(j); out[i] = j  # fmt: skip
    return out


def score(ann, det, teach=None, objs=None) -> dict:
    m = match(ann, det)
    eg, er, ob = [], [], []
    for i, a in enumerate(ann):
        if i in m:
            d = det[m[i]]
            eg.append(d[0] - a[0]); er.append(d[1] - a[1])  # fmt: skip
            if teach is not None and objs is not None and teach[i][2] >= 0:
                ob.append(objs[m[i]][0] == teach[i][2])
            if teach is not None and objs is not None and teach[i][3] >= 0:
                ob.append(objs[m[i]][1] == teach[i][3])
        else:
            eg.append(np.inf); er.append(np.inf)  # fmt: skip
    count_ok = len(ann) == len(det)
    return dict(n=len(ann), det=len(det), count_ok=count_ok, extra=len(det) - len(m), eg=eg, er=er, obj=ob,
                timing_ok=count_ok and all(abs(x) <= 1.0 for x in eg + er))  # fmt: skip


def summarize(rows: list[dict]) -> dict:
    eg = np.array([x for r in rows for x in r["eg"]]); er = np.array([x for r in rows for x in r["er"]])  # fmt: skip
    ob = [x for r in rows for x in r["obj"]]
    return dict(clips=len(rows), steps=len(eg), count_ok=sum(r["count_ok"] for r in rows), extra=sum(r["extra"] for r in rows),
                g05=float(np.mean(np.abs(eg) <= 0.5)), g10=float(np.mean(np.abs(eg) <= 1.0)),
                r05=float(np.mean(np.abs(er) <= 0.5)), r10=float(np.mean(np.abs(er) <= 1.0)),
                timing_ok=sum(r["timing_ok"] for r in rows), obj=(sum(ob), len(ob)))  # fmt: skip


def rule_steps(c, dirs) -> list[list[float]] | None:
    f = Path(dirs[c["set"]]) / f"{c['stem']}_task.json"
    if not f.exists():
        return None
    return [[s["t_grasp"] if s["t_grasp"] is not None else np.nan, s["t_release"] if s["t_release"] is not None else np.nan]
            for s in json.load(open(f)).get("steps", [])]  # fmt: skip


def choose_params(clips, preds) -> dict:
    best, bp = -1e9, None
    for sw, mc, mg in itertools.product(GRID["switch"], GRID["min_carry"], GRID["min_gap"]):
        p = {"switch": sw, "min_carry": mc, "min_gap": mg}
        rows = []
        for c in clips:
            ph, po = preds[c["key"]]
            st = decode_steps(c["feat"]["t"], ph, po, c["feat"]["ids"], p)
            rows.append(score(c["ann"], [[s["t_grasp"], s["t_release"]] for s in st]))
        s = summarize(rows)
        val = s["timing_ok"] + 0.5 * s["count_ok"] + s["g10"] + s["r10"]
        if val > best:
            best, bp = val, p
    return bp


INNER_FOLDS = 4  # Dekodier-Parameter aus ungesehenen Vorhersagen *aller* Trainingsclips (innere Faltungen, 1 Seed)


def _pseudo_clips(models, unlab, params, dev) -> tuple[list[dict], dict]:
    from vidlearn.understand.selfsup import pseudo_labels

    out, why, n_pos, n_neg = [], {}, 0, 0
    for c in unlab:
        ph, po = predict(models, c, dev)
        st = decode_steps(c["feat"]["t"], ph, po, c["feat"]["ids"], params)
        lab, verdicts = pseudo_labels(c["feat"], st, ph)
        for v in verdicts:
            why[v] = why.get(v, 0) + 1
        n_pos += int((lab["y_hold"] == 1).sum()); n_neg += int((lab["y_hold"] == 0).sum())  # fmt: skip
        out.append({**c, "lab": lab, "w": PSEUDO_W})
    return out, {"befund": why, "pos": n_pos, "neg": n_neg, "clips": len(unlab)}


def _filter_quality(preds, test, params) -> list[tuple[bool, bool]]:
    """Gegenprobe auf ungesehenen *annotierten* Clips: je dekodiertem Lehrer-Schritt (übernommen?, richtig?) –
    richtig = überlappt einen annotierten Schritt mit Greifen und Ablegen je ±1 s."""
    from vidlearn.understand.selfsup import relocation

    out = []
    for c in test:
        ph, po = preds[c["key"]]
        for s in decode_steps(c["feat"]["t"], ph, po, c["feat"]["ids"], params):
            ok = any(abs(s["t_grasp"] - g) <= 1.0 and abs(s["t_release"] - r) <= 1.0 for g, r in c["ann"])
            out.append((relocation(c["feat"], s)[0], ok))
    return out


def run_split(train, test, seeds, epochs, dev, rng, unlab=None) -> dict:
    """Innere Kreuzvalidierung über die Trainingsclips → ungesehene Vorhersagen aller Trainingsclips → Dekodier-
    Parameter (stabil, statt aus 20 % der Clips: dort sprangen die Wechselkosten je Faltung zwischen 2 und 64); dann
    Netz auf allen Trainingsclips (seeds Seeds) für die Testclips. Mit unlab: dieses Netz ist der Lehrer, ein Schüler
    lernt zusätzlich auf den Pseudo-Labels der unannotierten Clips (gleiche Dekodier-Parameter)."""
    idx = rng.permutation(len(train))
    inner = {}
    for k in range(INNER_FOLDS):
        fit = [train[i] for j, i in enumerate(idx) if j % INNER_FOLDS != k]
        val = [train[i] for j, i in enumerate(idx) if j % INNER_FOLDS == k]
        m = [train_model(fit, epochs, 100 + k, dev)]
        inner.update({c["key"]: predict(m, c, dev) for c in val})
    params = choose_params(train, inner)
    models = [train_model(train, epochs, s, dev) for s in range(seeds)]
    out = {"teacher": {c["key"]: predict(models, c, dev) for c in test}, "params": params}
    if unlab:
        pseudo, stats = _pseudo_clips(models, unlab, params, dev)
        students = [train_model(train + pseudo, epochs, 200 + s, dev) for s in range(seeds)]
        out["student"] = {c["key"]: predict(students, c, dev) for c in test}
        out["stats"] = stats
        out["filter"] = _filter_quality(out["teacher"], test, params)
    return out


def make_splits(clips: list[dict], folds: int, rng) -> list[tuple[str, str, list[dict], list[dict]]]:
    """Faltungen nach Clip (je Set gleich verteilt) + "Set B ungesehen": (Titel, Auswertung, Training, Test)."""
    fold = {}
    for s in ("train", "test", "setb"):
        ks = [c["key"] for c in clips if c["set"] == s]
        for i, k in enumerate(rng.permutation(ks)):
            fold[k] = i % folds
    splits = [(f"Faltung {f + 1}/{folds}", "cv", [c for c in clips if fold[c["key"]] != f],
               [c for c in clips if fold[c["key"]] == f]) for f in range(folds)]  # fmt: skip
    splits.append(("Set B ungesehen", "setb", [c for c in clips if c["set"] != "setb"], [c for c in clips if c["set"] == "setb"]))
    return splits


def cross_validate(modus: str, folds: int, seeds: int, epochs: int, selbst: bool = False) -> Path:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    clips = _load(modus)
    unlab = load_unlabeled() if selbst else None
    print(f"{len(clips)} Clips ({modus}), {len(unlab or [])} unannotiert, Gerät {dev}", flush=True)
    rng = np.random.default_rng(0)
    splits = make_splits(clips, folds, rng)
    res: dict[str, dict] = {"cv": {}, "setb": {}, "cv_selbst": {}, "setb_selbst": {}}
    extra = {"stats": [], "filter": []}
    t0 = time.time()
    for title, mode, tr, te in splits:
        out = run_split(tr, te, seeds, epochs, dev, rng, unlab)
        for k, v in out["teacher"].items():
            res[mode][k] = (v, out["params"])
        for k, v in out.get("student", {}).items():
            res[mode + "_selbst"][k] = (v, out["params"])
        if "stats" in out:
            extra["stats"].append((title, out["stats"]))
            if mode == "cv":
                extra["filter"] += out["filter"]
        print(f"  {title}: {out['params']} {out.get('stats', '')} ({time.time() - t0:.0f} s)", flush=True)
    return report(modus, clips, res, folds, seeds, epochs, extra if selbst else None)


def report(modus, clips, res, folds, seeds, epochs, extra=None) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    lines = [f"# Gelerntes Verstehen ({modus} Labels, {folds} Faltungen, {seeds} Seeds, {epochs} Epochen) – {stamp}", "",
             "Jeder Clip wird nur von Modellen bewertet, die ihn nicht gesehen haben. Objekt = Ausgangs-/Zielspur gleich der",
             "Spur der Regel-Tragephase (Lehrer), nur wo es einen Lehrer gibt.", ""]  # fmt: skip
    per = []
    for mode, title in (("cv", "Kreuzvalidierung (alle Sets gemischt)"), ("setb", "Set B ungesehen (Training + T1–T23 → Set B)")):
        rows_n, rows_r, rows_o, rows_s = {}, {}, {}, {}
        for c in clips:
            if c["key"] not in res[mode]:
                continue
            (ph, po), params = res[mode][c["key"]]
            st = decode_steps(c["feat"]["t"], ph, po, c["feat"]["ids"], params)
            det = [[s["t_grasp"], s["t_release"]] for s in st]
            rn = score(c["ann"], det, c["lab"]["steps"], [(s["src"], s["dst"]) for s in st])
            rows_n.setdefault(c["set"], []).append(rn)
            if c["key"] in res.get(mode + "_selbst", {}):
                (ph2, po2), _ = res[mode + "_selbst"][c["key"]]
                st2 = decode_steps(c["feat"]["t"], ph2, po2, c["feat"]["ids"], params)
                rows_s.setdefault(c["set"], []).append(score(c["ann"], [[s["t_grasp"], s["t_release"]] for s in st2],
                                                             c["lab"]["steps"], [(s["src"], s["dst"]) for s in st2]))  # fmt: skip
            for dirs, rows in ((RULE_DIRS[modus], rows_r), (OE_DIRS[modus], rows_o)):
                rs = rule_steps(c, dirs)
                if rs is not None:
                    rows.setdefault(c["set"], []).append(score(c["ann"], rs))
            if mode == "cv":
                per.append(f"| {c['key']} | {len(c['ann'])} | {len(det)} | {'ja' if rn['timing_ok'] else '–'} | "
                           + " ".join(f"{a:.1f}–{b:.1f}" for a, b in c["ann"]) + " | "
                           + " ".join(f"{a:.1f}–{b:.1f}" for a, b in det) + " |")  # fmt: skip
        lines += [f"## {title}", "", "| Set | Verfahren | Clips | Schrittzahl richtig | überzählig | Greifen ±0,5/±1 s | "
                  "Ablegen ±0,5/±1 s | Anzahl + Zeiten ±1 s | Objekt (Lehrer) |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for sname in ("train", "test", "setb", "alle"):
            for lab, rows in (("Netz", rows_n), ("Netz + Selbst", rows_s), ("Regeln", rows_r), ("Regeln + öffnen", rows_o)):
                R = [r for k, v in rows.items() for r in v if sname in ("alle", k)]
                if not R:
                    continue
                s = summarize(R)
                ob = f"{s['obj'][0]}/{s['obj'][1]}" if lab.startswith("Netz") else ""
                lines.append(f"| {sname} | {lab} | {s['clips']} | {s['count_ok']} | {s['extra']} | {100 * s['g05']:.0f} / "
                             f"{100 * s['g10']:.0f} % | {100 * s['r05']:.0f} / {100 * s['r10']:.0f} % | {s['timing_ok']} | {ob} |")  # fmt: skip
        lines.append("")
    if extra:
        fq = extra["filter"]
        acc = [ok for a, ok in fq if a]; rej = [ok for a, ok in fq if not a]  # fmt: skip
        lines += ["## Selbstüberwachung (C1)", "",
                  f"Filtergüte auf ungesehenen annotierten Clips (Kreuzvalidierung): {len(fq)} Lehrer-Schritte, übernommen "
                  f"{len(acc)} (davon richtig {sum(acc)}), verworfen {len(rej)} (davon richtig {sum(rej)}). Richtig = Greifen "
                  "und Ablegen je ±1 s an einem annotierten Schritt.", "", "| Lauf | Clips | Befund je Lehrer-Schritt | "
                  "Bilder hält / hält nicht |", "|---|---|---|---|"]  # fmt: skip
        for title, st in extra["stats"]:
            lines.append(f"| {title} | {st['clips']} | {', '.join(f'{k} {v}' for k, v in sorted(st['befund'].items()))} | "
                         f"{st['pos']} / {st['neg']} |")
        lines.append("")
    lines += ["## Je Clip (Kreuzvalidierung)", "", "| Clip | annotiert | erkannt | Anzahl + Zeiten ok | annotiert | Netz |",
              "|---|---|---|---|---|---|"] + per  # fmt: skip
    out = Path("data/eval") / f"verstehen_{modus}_{stamp}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    with open(Path("data/understand") / modus / f"vorhersagen_{stamp}.pkl", "wb") as f:
        pickle.dump({k: {kk: (v[0], v[1]) for kk, v in d.items()} for k, d in res.items()}, f)
    print("\n".join(lines[: 40]))
    print(f"Bericht: {out}")
    return out
