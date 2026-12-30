"""Anwendung: Das Gremium entscheidet in der Roboter-Pipeline, wann gegriffen und wann abgelegt wird (`--verstehen netz`).

Zwei Agenten, die nichts gemeinsam haben, sehen das Video – Qwen (Bilder: "hält eine Hand etwas?") und V-JEPA 2 (Bewegung: welche
Handlung?). Ihre kleinen Netze machen daraus je p(Hand hält), der Mittelwert wird zu ganzen Schritten dekodiert (decode.py). Je Schritt
steht dabei, wie viele der beiden ihn auch für sich allein sehen ("einig" 0…2) – das Maß dafür, ob er verstanden wurde. Welches Objekt
es war, bestimmt danach die Objektverfolgung (video/step_carries.py).

`train_final` legt data/models/verstehen_<Stempel>/ an:
  netze.pt        Netze beider Agenten, gelernt auf allen annotierten Clips (eigene + YouTube-Entwicklung) – für neue Videos
  ungesehen.pkl   für jeden dieser Clips die Vorhersage von Netzen, die ihn *nicht* kennen (agents.splits, Prüfung "anwendung").
                  `understand` nimmt bei bekannten Clips immer diese: Sonst mäße man auswendig Gelerntes.
  relation.pkl    Beispiele, aus denen relation.py lernt, ob *auf* etwas abgelegt wurde (`placed_on`; ein bekannter Clip lernt nie aus sich)
Die Dekodier-Werte sind nach gefundenen Schritten gewählt, damit kurze Pausen Pausen bleiben (train.choose_by_steps, 26.12.).
Aus den Korrekturen der Prüfoberfläche (scripts/bewerten.py) lernt `train_final(rated=True)`: Die geprüften Videos kommen als Trainingsclips
hinzu, das Ergebnis liegt erst als data/models/kandidat_<Stempel>/ daneben, samt Vergleich mit dem heutigen Netz (`compare`). Eingesetzt wird
es nur auf Wunsch (`adopt_candidate`).
Alles läuft lokal; die Modelle rechnen nacheinander (8 GB Grafikspeicher)."""
from __future__ import annotations

import json
import pickle
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from vidlearn.paths import DATA_DIR
from vidlearn.understand import action, relation
from vidlearn.understand import agents as A
from vidlearn.understand.features import CTX_NAMES, OBJ_NAMES, K, time_grid

WHO = ("qwen", "handlung")
EPOCHS = 50  # mit YouTube-Clips im Training lohnen 50 Durchgänge, mehr nicht (verstehen_langes_training_20261224.md)
REPS = 3
MODELS = DATA_DIR / "models"
SETS = {"Trainings_Videos": "train", "Test_Videos": "test", "Test_Videos_2": "setb", "YouTube_Videos": "yt", "reserve": "reserve",
        "Bewertungs_Videos": "neu"}  # fmt: skip
RATED = ("reserve", "neu")  # Clips aus der Prüfoberfläche: dort ist der Clipname genau der Dateiname
JOINT = "gemeinsam"
TEMPO = 2.0  # p(hält) wird in Zeitlupe dekodiert: Wechselkosten, Mindestdauer und Mindestpause zählen nur die Hälfte (in Videozeit)


# ------------------------------------------------------------------------------------------------ Entscheiden
def slow_steps(t: np.ndarray, p: np.ndarray, params: dict, tempo: float = TEMPO) -> list[list[float]]:
    """p(hält) auf der `tempo`-fach gedehnten Zeitachse dekodieren. Die Werte sind vor allem auf ruhige eigene Clips gewählt; auf YouTube wird
    doppelt so schnell umgestellt, und kurz nacheinander versetzte Gegenstände verschmolzen zu einem Schritt."""
    fine = np.arange(t[0], t[-1] + 1e-6, float(np.median(np.diff(t))) / tempo)
    return [[g / tempo, r / tempo] for g, r in A._steps({"feat": {"t": fine * tempo}}, np.interp(fine, t, p), params)]


def decide_steps(t: np.ndarray, p: dict[str, np.ndarray], params: dict[str, dict]) -> list[dict]:
    """Schritte aus p(hält) je Agent: {"t_grasp", "t_release", "einig" (so viele Agenten sehen ihn allein), "p" (Überzeugung)}."""
    joint = A.vote([p[a] for a in p])
    single = [slow_steps(t, p[a], params[a]) for a in p]
    out = []
    for g, r in slow_steps(t, joint, params[JOINT]):
        m = (t >= g) & (t <= r)
        out.append({"t_grasp": g, "t_release": r, "einig": A.support((g, r), single), "p": float(joint[m].mean())})
    return out


def _choose_all(clips: dict[str, dict], P: dict[str, dict[str, np.ndarray]]) -> dict[str, dict]:
    """Dekodier-Werte je Agent und für die Abstimmung aus ungesehenen Vorhersagen P[Agent][Clip] (train.choose_by_steps)."""
    from vidlearn.understand.train import choose_by_steps

    keys = list(P[WHO[0]])
    P = {**P, JOINT: {k: A.vote([P[a][k] for a in WHO]) for k in keys}}
    return {n: choose_by_steps([clips[k] for k in keys], P[n]) for n in (*WHO, JOINT)}


# ------------------------------------------------------------------------------------------------ Modell anlegen
_CLIPS: dict[str, dict] = {}  # Clips im Arbeitsprozess


def _init(clips):
    _CLIPS.update(clips)


def _choose_job(P):
    return _choose_all(_CLIPS, P)


def unseen(clips: dict[str, dict], epochs: int, reps: int, workers: int = 8, check: str = "anwendung") -> dict:
    """{(Set, Clip): {"t", "p" je Agent, "params"}}: Mittel der Wiederholungen, jedes Netz kannte den Clip nicht. Auch die
    Dekodier-Werte kennen ihn nicht: Sie kommen aus den inneren Vorhersagen genau der Teilungen, in denen er Testclip war,
    gemittelt über die Wiederholungen."""
    files = [{a: pickle.load(open(A.agent_file(check, a, False, epochs, r), "rb")) for a in WHO} for r in range(reps)]
    at = [{k: i for i, sp in enumerate(d[WHO[0]]) for k in sp["test"]} for d in files]  # je Wiederholung: Clip → Teilung
    groups: dict[tuple, list[str]] = {}
    for k in at[0]:
        groups.setdefault(tuple(m[k] for m in at), []).append(k)
    inner = []
    for g in groups:
        P: dict = {a: {} for a in WHO}
        for a in WHO:
            for d, i in zip(files, g):
                for j, p in d[a][i]["inner"].items():
                    P[a].setdefault(j, []).append(p)
        inner.append({a: {j: np.mean(v, 0) for j, v in P[a].items()} for a in WHO})
    slim = {k: {"key": k, "ann": c["ann"], "feat": {"t": c["feat"]["t"]}} for k, c in clips.items()}
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(slim,)) as ex:
            pars = list(ex.map(_choose_job, inner))
    else:
        pars = [_choose_all(slim, P) for P in inner]
    return {(clips[k]["set"], clips[k]["stem"]): {
        "t": clips[k]["feat"]["t"], "p": {a: np.mean([d[a][m[k]]["test"][k] for d, m in zip(files, at)], 0) for a in WHO},
        "params": par} for ks, par in zip(groups.values(), pars) for k in ks}  # fmt: skip


def _save_model(nets: dict, clips: dict[str, dict], epochs: int, reps: int, check: str = "anwendung", kind: str = "verstehen", old: Path | None = None,
                **info) -> Path:  # fmt: skip
    """Modellordner schreiben. Dekodier-Werte für neue Videos aus den ungesehenen Vorhersagen aller annotierten Clips (dort
    sind so viele Netze gemittelt wie im fertigen Modell). old = Modell, mit dem verglichen wird."""
    import torch

    un = unseen(clips, epochs, reps, check=check)
    P = {a: {k: un[c["set"], c["stem"]]["p"][a] for k, c in clips.items()} for a in WHO}
    params = _choose_all(clips, P)
    if old is not None:
        info["vergleich"] = compare(old, un, clips)
    out = MODELS / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    pickle.dump(un, open(out / "ungesehen.pkl", "wb"))
    _save_relation(out, clips, un)
    torch.save({"nets": nets, "params": params, "size": "standard"}, out / "netze.pt")
    info = {"agenten": WHO, "epochen": epochs, "wiederholungen": reps, "clips": [f"{c['set']}/{c['stem']}" for c in clips.values()],
            "params": params, **info}  # fmt: skip
    (out / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Modell: {out}  Dekodierung: {params[JOINT]}")
    return out


def _save_relation(out: Path, clips: dict[str, dict], un: dict) -> None:
    found = {k: [[s["t_grasp"], s["t_release"]] for s in decide_steps(e["t"], e["p"], e["params"])] for k, e in un.items()}
    table = relation.collect(list(clips.values()), found)
    pickle.dump(table, open(out / relation.FILE, "wb"))
    n = len(relation.SHIFTS)
    print(f"Relation: {len(table['y']) // n} Schritte, davon {int((table['y'] == 2).sum()) // n} 'auf'")


def _known_model() -> tuple[Path, dict, dict[str, dict], list[dict]]:
    """Neuestes Modell, seine info.json, die Clips, aus denen es lernte, und die geprüften darunter."""
    from vidlearn.understand.train import _load
    from vidlearn.understand.unseen import load_youtube

    old = latest_model()
    if old is None:
        raise SystemExit("kein Modell vorhanden – erst scripts/train_understanding.py modell")
    info = json.loads((old / "info.json").read_text(encoding="utf-8"))
    rated = [c for c in _rated_clips() if f"{c['set']}/{c['stem']}" in info["clips"]]
    clips = {c["key"]: c for c in _load("ohne") + load_youtube() + rated}
    if sorted(info["clips"]) != sorted(f"{c['set']}/{c['stem']}" for c in clips.values()):
        raise SystemExit("Die annotierten Clips haben sich geändert – das Modell muss neu gelernt werden (modell ohne weitere Angaben)")
    return old, info, clips, rated


def renew_relation() -> Path:
    """Die Beispiele der gelernten Relation (relation.py) im neuesten Modell anlegen oder erneuern (Sekunden, ohne GPU)."""
    model, _, clips, _ = _known_model()
    _save_relation(model, clips, pickle.load(open(model / "ungesehen.pkl", "rb")))
    return model


def renew_decoding() -> Path:
    """Neues Modell mit denselben Netzen wie das neueste, nur die Dekodier-Werte neu bestimmt (ohne Training, ohne GPU)."""
    import torch

    old, info, clips, rated = _known_model()
    nets = torch.load(old / "netze.pt", map_location="cpu", weights_only=False)["nets"]  # eigene Datei
    check = _check(rated)
    if not all(A.agent_file(check, a, False, info["epochen"], r).exists() for a in WHO for r in range(info["wiederholungen"])):
        raise SystemExit("Die Korrekturen haben sich seitdem geändert – bitte neu lernen (modell --korrekturen)")
    return _save_model(nets, clips, info["epochen"], info["wiederholungen"], check, netze_aus=old.name)


def _rated_clips() -> list[dict]:
    from vidlearn.bewertung.store import training_clips

    return training_clips()


def _check(rated: list[dict]) -> str:
    """Name der Prüfung (Zwischenspeicher der Netze); jede Auswahl geprüfter Clips und jede Korrektur bekommt einen eigenen."""
    return "anwendung" if not rated else f"anwendung@{zlib.crc32(repr(sorted((c['key'], c['ann']) for c in rated)).encode()):08x}"


def _tally(clip: dict, e: dict) -> np.ndarray:
    """(annotierte, gefundene, überzählige Schritte) eines Clips aus p(hält); gefunden = beide Zeiten ±1 s, wie in den Berichten."""
    from vidlearn.understand.train import score

    r = score(clip["ann"], [[s["t_grasp"], s["t_release"]] for s in decide_steps(e["t"], e["p"], e["params"])])
    return np.array([r["n"], sum(abs(g) <= 1 and abs(q) <= 1 for g, q in zip(r["eg"], r["er"])), r["extra"]])


def compare(old: Path, un: dict, clips: dict[str, dict]) -> dict:
    """Altes gegen neues Modell, je Clip nur mit Netzen, die ihn nicht kannten: {"bekannt" (beide haben daraus gelernt), "neu" (erst das neue)}
    → {"schritte", "vorher", "nachher", "zuviel_vorher", "zuviel_nachher"}."""
    before = pickle.load(open(old / "ungesehen.pkl", "rb"))
    out = {}
    for name, pick in (("bekannt", True), ("neu", False)):
        a, b = np.zeros(3, int), np.zeros(3, int)
        for c in clips.values():
            k = (c["set"], c["stem"])
            if (k in before) != pick:
                continue
            if pick:
                e = before[k]
            else:
                p, params = predict_new(c, old)
                e = {"t": c["feat"]["t"], "p": p, "params": params}
            a, b = a + _tally(c, e), b + _tally(c, un[k])
        out[name] = {"schritte": int(b[0]), "vorher": int(a[1]), "nachher": int(b[1]), "zuviel_vorher": int(a[2]), "zuviel_nachher": int(b[2])}
    return out


def train_final(epochs: int = EPOCHS, reps: int = REPS, seeds: int = 3, rated: bool = False) -> Path:
    """Fertiges Modell für die Pipeline anlegen (GPU, einige Minuten); rated = auch aus den Korrekturen der Prüfoberfläche lernen."""
    import torch

    from vidlearn.understand.train import _load, train_many
    from vidlearn.understand.unseen import load_youtube

    own, yt, more = _load("ohne"), load_youtube(), _rated_clips() if rated else []
    if rated and not more:
        raise SystemExit("Keine geprüften neuen Videos mit Schritten – erst in der Oberfläche prüfen (scripts/bewerten.py)")
    clips, check = {c["key"]: c for c in own + yt + more}, _check(more)
    if more:
        print(f"Lernen aus {len(own + yt)} annotierten und {len(more)} geprüften Videos")
    for a in WHO:
        A.learn(own, yt + more, a, False, (check,), range(reps), epochs, seeds)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {}
    for a in WHO:
        full = [A.view(c, a) for c in clips.values()]
        res = train_many([(full, 6000 + s) for s in range(reps * seeds)], epochs, dev)
        nets[a] = [{"state": {n: v.cpu() for n, v in net.state_dict().items()}, "norm": st} for net, _, st in res]
    if not more:
        return _save_model(nets, clips, epochs, reps)
    return _save_model(nets, clips, epochs, reps, check, "kandidat", latest_model(), korrekturen=[c["key"] for c in more])


# ------------------------------------------------------------------------------------------------ Anwenden
def _newest(kind: str) -> Path | None:
    d = sorted(p for p in MODELS.glob(f"{kind}_*") if all((p / f).exists() for f in ("netze.pt", "ungesehen.pkl", "info.json")))
    return d[-1] if d else None


def latest_model() -> Path | None:
    return _newest("verstehen")


def candidate() -> dict | None:
    """Aus Korrekturen gelerntes Netz, über das noch nicht entschieden ist: {"name", "vergleich" (compare)}."""
    k, m = _newest("kandidat"), latest_model()
    if k is None or (m is not None and m.name.split("_", 1)[1] > k.name.split("_", 1)[1]):  # seitdem gibt es ein neueres Modell
        return None
    return {"name": k.name, "vergleich": json.loads((k / "info.json").read_text(encoding="utf-8")).get("vergleich", {})}


def adopt_candidate(take: bool = True) -> Path:
    """Kandidat zum Modell der Pipeline machen (oder ablegen). Umbenannt, nichts gelöscht: Das alte Modell bleibt liegen."""
    k = candidate()
    if k is None:
        raise ValueError("Es gibt kein neues Netz, über das zu entscheiden wäre")
    return (MODELS / k["name"]).rename(MODELS / k["name"].replace("kandidat", "verstehen" if take else "abgelehnt"))


def available() -> str | None:
    """None = einsatzbereit, sonst der Grund (für den Rückfall auf die Regeln)."""
    from vidlearn.video.vlm import vlm_available

    if latest_model() is None:
        return "kein Modell in data/models – einmal scripts/train_understanding.py modell"
    if not vlm_available():
        return "Qwen fehlt – scripts/setup_assets.py"
    if not action.action_available():
        return "V-JEPA 2 fehlt – scripts/setup_assets.py --gremium"
    return None


def looks(video: str | Path, t0: float, t1: float, cache: Path) -> dict:
    """Blicke beider Agenten auf ein neues Video, {Agent: {Blick: {"t", "p"}}}; Zwischenspeicher neben der Ausgabe."""
    from vidlearn.understand import watch

    st = Path(video).stat()
    key = {"version": watch.WATCH_VERSION, "size": st.st_size, "mtime": st.st_mtime_ns, "von": round(float(t0), 3), "bis": round(float(t1), 3)}
    d = pickle.load(open(cache, "rb")) if cache.exists() else {}
    if d.get("key") != key:
        d = {"key": key}
    for who, make, look, names in (("qwen", watch.QwenWatcher, watch.look, watch.FIRST),
                                   ("handlung", action.ActionWatcher, action.look, action.FIRST)):  # fmt: skip
        if who in d:
            continue
        s, w = time.time(), make()
        try:
            d[who] = {n: look(video, n, t0, t1, w) for n in names}
        finally:
            w.close()
        print(f"  Agent {who} hat das Video angesehen ({time.time() - s:.0f} s)")
        cache.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(d, open(cache, "wb"))
    return {w: d[w] for w in WHO}


def new_clip(t: np.ndarray, ranges, seen: dict) -> dict:
    """Clip im Format von train._load, nur mit Zeitachse, Schnitten und Blicken (mehr sehen die beiden Agenten nicht)."""
    fr, _, cuts = time_grid(t, ranges)
    T = len(fr)
    C = np.zeros((T, len(CTX_NAMES)), np.float32)
    C[:, A.CUT_COLUMNS] = cuts
    feat = {"t": t[fr], "C": C, "H": np.zeros((T, 0), np.float32), "O": np.zeros((T, K, len(OBJ_NAMES)), np.float32), "ids": np.full((T, K), -1)}
    return {"key": "neu", "set": "neu", "stem": "neu", "feat": feat, "emb": None, "looks": seen}


def predict_new(clip: dict, model: Path) -> tuple[dict[str, np.ndarray], dict]:
    import torch

    from vidlearn.understand.model import make_net
    from vidlearn.understand.train import _arrays, predict

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = torch.load(model / "netze.pt", map_location="cpu", weights_only=False)  # eigene Datei (train_final)
    p = {}
    for a in WHO:
        c = A.view(clip, a)
        H, O, _ = _arrays(c, None)
        nets = []
        for n in d["nets"][a]:
            net = make_net(d["size"], H.shape[1], O.shape[2])
            net.load_state_dict(n["state"])
            nets.append((net.to(dev).eval(), None, n["norm"]))
        p[a] = predict(nets, c, dev)[0]
    return p, d["params"]


def known_key(video: Path, known) -> tuple[str, str] | None:
    """(Set, Clip) eines Clips, mit dem gelernt wurde (Dateiname darf einen Zusatz haben, z. B. "_mehrstufig")."""
    sset, name = SETS.get(video.resolve().parent.name), video.stem
    hits = [k for k in known if k[0] == sset and (name == k[1] or (sset not in RATED and name.startswith(k[1] + "_")))]
    return max(hits, key=lambda k: len(k[1])) if hits else None  # längster Name (Video_1_Figure statt Video_1)


def placed_on(video: str | Path, t: np.ndarray, cache: Path, times: list[float], model: Path | None = None) -> list[bool] | None:
    """Je Ablegezeit: *auf* etwas abgelegt (relation.py)? None = das Modell hat dazu nichts gelernt, dann entscheiden die Regeln über Kästen
    im Bild. Ein bekannter Clip wird ohne sich selbst und seinesgleichen beurteilt."""
    video, model = Path(video), model or latest_model()
    if model is None or not (model / relation.FILE).exists():
        return None
    key = known_key(video, pickle.load(open(model / "ungesehen.pkl", "rb")))
    seen = action.load_looks(*key) if key else None
    seen = seen or looks(video, float(t[0]), float(t[-1]), cache)["handlung"]  # (neues Video: schon beim Verstehen angesehen)
    return relation.placed_on(pickle.load(open(model / relation.FILE, "rb")), seen, times, relation.family(*key) if key else None)


def understand(video: str | Path, t: np.ndarray, ranges, cache: Path, model: Path | None = None) -> dict:
    """Schritte eines Videos: {"steps" (decide_steps), "quelle": "ungesehen" | "modell", "model"}. t/ranges: Zeitachse der Handspur
    und Einstellungen der Pipeline."""
    video, model = Path(video), model or latest_model()
    known = pickle.load(open(model / "ungesehen.pkl", "rb"))
    key = known_key(video, known)
    if key is not None:
        e = known[key]
        tt, p, params, src = e["t"], e["p"], e["params"], "ungesehen"
    else:
        c = new_clip(t, ranges, looks(video, float(t[0]), float(t[-1]), cache))
        (p, params), tt, src = predict_new(c, model), c["feat"]["t"], "modell"
    steps = [s for s in decide_steps(tt, p, params) if s["t_release"] > t[0] and s["t_grasp"] < t[-1]]  # (Ausschnitt)
    return {"steps": steps, "quelle": src, "model": model.name}
