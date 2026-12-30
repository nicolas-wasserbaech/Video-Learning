"""Prüfoberfläche: gesperrte Testclips, Korrekturen, Webserver und das Lernen daraus. Alles in eigenen Ordnern, ohne GPU."""
import json
import pickle
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from vidlearn.bewertung import server, store
from vidlearn.understand import agents as A
from vidlearn.understand import apply as U

STEP = {"t_grasp": 2.0, "t_release": 5.0, "gegenstand": "Dose", "ziel": "auf", "bezug": "Dose"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Eigener YouTube-Ordner mit einem Entwicklungs- und einem Testclip, dazu der Ordner für neue Videos."""
    yt, new = tmp_path / "YouTube_Videos", tmp_path / "Bewertungs_Videos"
    (yt / "reserve").mkdir(parents=True)
    for n, data in (("Y1.mp4", b"entwicklung"), ("Y2_geheim.mp4", b"testhaelfte"), ("reserve/R1.mp4", b"0123456789")):
        (yt / n).write_bytes(data)
    (yt / "teilung.json").write_text(json.dumps({"entwicklung": ["Y1.mp4"], "test": ["Y2_geheim.mp4"]}), encoding="utf-8")
    for k, v in dict(HOME=tmp_path / "b", OUT=tmp_path / "b" / "ausgabe", YOUTUBE=yt, NEW_VIDEOS=new, ANNOTATED={"yt": yt / "gibt_es_nicht.xml"},
                     GROUPS={"neu": ("Neu", new, ()), "reserve": ("Reserve", yt / "reserve", ()), "yt": ("YouTube", yt, ())}).items():  # fmt: skip
        monkeypatch.setattr(store, k, v)
    monkeypatch.setattr(server, "LOGS", tmp_path / "b" / "protokolle")
    monkeypatch.setattr(U, "MODELS", tmp_path / "models")
    return tmp_path


# ------------------------------------------------------------------------------------------------ Korrekturen
def test_test_half_is_never_listed(home):
    """Alles im YouTube-Ordner, was nicht ausdrücklich zur Entwicklung gehört, bleibt gesperrt – auch unter anderem Namen."""
    assert set(store.list_clips()) == {"yt:Y1", "reserve:R1"}
    assert [p.stem for p in store.locked_clips()] == ["Y2_geheim"]
    copy = home / "harmlos.mp4"
    copy.write_bytes(b"testhaelfte")
    assert store.is_locked(copy) and not store.is_locked(home / "YouTube_Videos" / "Y1.mp4")


def test_corrections_are_checked_and_sorted():
    d = store.clean({"schritte": [{**STEP, "t_grasp": 8, "t_release": 9, "ziel": "frei"}, STEP], "fertig": 1, "fremd": "x"})
    assert [s["t_grasp"] for s in d["schritte"]] == [2, 8] and d["schritte"][1]["bezug"] == "" and d["fertig"] is True and "fremd" not in d
    for bad in ({**STEP, "t_release": 1.0}, {**STEP, "t_grasp": None, "t_release": None}, {**STEP, "t_grasp": float("nan")},
                {**STEP, "greifpunkt": {"x": 1.5, "y": 0.5, "t": 1}}):  # fmt: skip
        with pytest.raises(ValueError):
            store.clean({"schritte": [bad]})


def test_mistakes_compare_correction_with_first_detection(home, monkeypatch):
    c = store.list_clips()["reserve:R1"]
    seen = [{**STEP, "t_release": 7.0, "ziel": "neben"}, {**STEP, "t_grasp": 12.0, "t_release": 13.0}]
    monkeypatch.setattr(store, "detected", lambda clip: {"schritte": seen, "stand": ""})
    r = store.save_rating(c, {"schritte": [STEP, {**STEP, "t_grasp": 20.0, "t_release": 22.0}], "fertig": True})
    assert store.mistakes(r) == {"Schritte": 2, "nicht erkannt": 1, "zu viel erkannt": 1, "Greifen > 1 s daneben": 0, "Ablegen > 1 s daneben": 1,
                                 "falsches Ziel": 1}  # fmt: skip
    monkeypatch.setattr(store, "detected", lambda clip: {"schritte": [], "stand": ""})  # später neu ausgewertet
    assert store.save_rating(c, {"schritte": [STEP], "fertig": True})["erkannt"] == seen


# ------------------------------------------------------------------------------------------------ Neue Videos annotieren
def test_a_video_is_finished_only_without_gaps():
    """Beim Mitschreiben darf noch etwas fehlen, im fertigen Clip nicht. Was im Video nicht zu sehen ist, zählt nicht als Lücke."""
    open_step = {"t_grasp": 7.0, "t_release": None, "gegenstand": "", "ziel": "auf", "bezug": ""}
    d = store.clean({"schritte": [open_step, STEP]})
    assert [s["t_grasp"] for s in d["schritte"]] == [2, 7] and store.gaps(d["schritte"]) == ["Schritt 2: Loslassen fehlt", "Schritt 2: Gegenstand fehlt"]
    for bad in ([open_step], [], [{**STEP, "bezug": ""}], [{**STEP, "dazu": {"ziel": "neben", "bezug": ""}}]):
        with pytest.raises(ValueError, match="Noch nicht vollständig"):
            store.clean({"schritte": bad, "fertig": True})
    d = store.clean({"schritte": [{**open_step, "gegenstand": "Dose", "unsichtbar": ["t_release", "t_grasp"]}], "fertig": True, "schnitte": [9.0, 3.333, 3.334, 0]})
    assert d["schritte"][0]["unsichtbar"] == ["t_release"] and d["schnitte"] == [3.33, 9.0]


def _table(home):
    from vidlearn.video.evaluation import load_annotations

    return load_annotations(home / "Bewertungs_Videos" / "Annotations.xml")


@pytest.fixture
def new(home):
    folder = home / "Bewertungs_Videos"
    folder.mkdir()
    for n in ("clip_10", "clip_2"):
        (folder / f"{n}.mp4").write_bytes(n.encode())
    return {n: store.list_clips()[f"neu:{n}"] for n in ("clip_2", "clip_10")}


def test_finished_videos_are_written_as_an_annotation_table(home, new):
    """Die Tabelle neben den Videos liest load_annotations wie die von Hand gepflegten – mit Schnitten, zwei Lagen und nicht sichtbaren Zeiten."""
    both = {**STEP, "dazu": {"ziel": "neben", "bezug": "Tasse, blau"}}
    cut = {"t_grasp": 61.5, "t_release": None, "unsichtbar": ["t_release"], "gegenstand": "Glas/Becher", "ziel": "frei", "bezug": ""}
    rating = {"schritte": [both, cut], "schnitte": [6.0], "notiz": "Kamera\nwackelt & kippt", "fertig": False}
    assert store.save_rating(new["clip_10"], rating)["hinweis"] is None and not (home / "Bewertungs_Videos" / "Annotations.xml").exists()
    store.save_rating(new["clip_10"], {**rating, "fertig": True})
    store.save_rating(new["clip_2"], {"schritte": [STEP], "fertig": True})
    d = _table(home)
    assert list(d) == ["clip_2", "clip_10"] and d["clip_2"].cuts is None
    a = d["clip_10"]
    assert [(s.grasp, s.release, s.label, s.goal or "") for s in a.steps] == [(2.0, 5.0, "Dose", "auf Dose, neben Tasse blau"), (61.5, None, "Glas Becher", "")]
    assert (a.cuts, a.remark) == (1, "Kamera wackelt & kippt")
    store.save_rating(new["clip_2"], {"schritte": [STEP], "fertig": False})  # wieder geöffnet
    assert list(_table(home)) == ["clip_10"] and not list((home / "Bewertungs_Videos").glob("Annotations_vorher_*"))


def test_table_keeps_what_was_added_in_excel(home, new, monkeypatch):
    from vidlearn.video.evaluation import Annotation, AnnStep, annotation_table

    f = home / "Bewertungs_Videos" / "Annotations.xml"
    store.save_rating(new["clip_2"], {"schritte": [STEP], "fertig": True})
    steps = [AnnStep(1.0, 2.0, "frei", "Stift")]
    by_hand = annotation_table([*_table(home).values(), Annotation("von_hand", 1.0, 2.0, "Stift", "frei", steps, 0, None)])
    f.write_text(by_hand, encoding="utf-8")
    store.save_rating(new["clip_10"], {"schritte": [STEP], "fertig": True})
    assert set(_table(home)) == {"clip_2", "clip_10", "von_hand"}
    (old,) = f.parent.glob("Annotations_vorher_*.xml")
    assert old.read_text(encoding="utf-8") == by_hand
    replace = Path.replace

    def locked(a, b):
        if Path(b) == f:
            raise PermissionError
        return replace(a, b)

    monkeypatch.setattr(Path, "replace", locked)
    r = store.save_rating(new["clip_2"], {"schritte": [{**STEP, "t_release": 6.0}], "fertig": True})
    assert "Excel" in r["hinweis"] and store.load_rating(new["clip_2"])["schritte"][0]["t_release"] == 6.0  # nichts geht verloren


def test_tables_of_the_user_are_only_read(home, monkeypatch):
    own = home / "YouTube_Videos" / "Annotations_dev.xml"
    from vidlearn.video.evaluation import Annotation, AnnStep, annotation_table

    steps = [AnnStep(1.0, None, "", "Dose"), AnnStep(3.0, 4.0, "in Korb, neben Tasse", "Dose")]
    own.write_text(annotation_table([Annotation("Y1", 1.0, None, "Dose", "", steps, 0, None)]), encoding="utf-8")
    monkeypatch.setattr(store, "ANNOTATED", {"yt": own})
    before, c = own.read_bytes(), store.list_clips()["yt:Y1"]
    a, b = store.annotated(c)
    assert (a["t_release"], a["unsichtbar"]) == (None, ["t_release"]) and (b["ziel"], b["bezug"], b["dazu"]) == ("auf", "Korb", {"ziel": "neben", "bezug": "Tasse"})
    store.save_rating(c, {"schritte": [STEP], "fertig": True})
    assert own.read_bytes() == before and not (own.parent / "Annotations.xml").exists() and store.known_names()[0] == "Dose"
    assert not store.learnable(c)


def test_nothing_from_the_page_can_end_up_in_a_commit():
    """Videos, Eingaben, Auswertungen und Tabellen der Oberfläche sind privat: Git ignoriert jeden Ort, an den sie schreibt."""
    root = store.ROOT
    if not (root / ".git").exists() or shutil.which("git") is None:
        pytest.skip("kein Git")
    files = [store.HOME / "neu_x.json", store.OUT / "neu_x_compare.mp4", store.HOME / "tabellen" / "neu.txt", server.LOGS / "x.log"]
    files += [folder / f"x{s}" for _, folder, _ in store.GROUPS.values() for x in store.SUFFIXES for s in (x, x.upper())]
    files += [t.with_name(n) for t in filter(None, map(store.table_file, store.GROUPS)) for n in (t.name, "Annotations_vorher_1.xml", f".{t.name}.teil")]
    names = [str(f.relative_to(root)).replace("\\", "/") for f in files]
    r = subprocess.run(["git", "check-ignore", "--no-index", "--stdin", "-z"], input="\0".join(names).encode(), capture_output=True, cwd=root)
    assert set(names) - set(r.stdout.decode().split("\0")) == set()


# ------------------------------------------------------------------------------------------------ Webserver
@pytest.fixture
def web(home):
    jobs = server.Jobs(need_mb=0)
    srv = server.serve(0, jobs)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def ask(path, data=None, **headers):
        body = data if data is None or isinstance(data, bytes) else json.dumps(data).encode()
        r = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}{path}", body, {k.replace("_", "-"): v for k, v in headers.items()})
        try:
            with urllib.request.urlopen(r, timeout=10) as x:
                return x.status, x.read(), x.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers

    ask.jobs = jobs
    yield ask
    srv.shutdown()
    srv.server_close()


def test_server_answers_only_its_own_page(web, home):
    assert web("/")[0] == 200 and web("/api/clips", Host="boese.example")[0] == 403
    data = {"key": "reserve:R1", "schritte": [STEP], "fertig": True}
    assert web("/api/korrektur", data)[0] == 403  # ohne die eigene Kopfzeile
    assert web("/api/korrektur", data, X_Bewertung="1")[0] == 200
    d = json.loads(web("/api/clips")[1])
    assert (d["geprueft"], d["lernbar"], d["gesperrt"]) == (1, 1, 1) and "geheim" not in json.dumps(d)
    assert web("/api/clip?key=yt:Y2_geheim")[0] == 404 and web("/video?key=yt:Y2_geheim")[0] == 404
    assert web("/video?key=../../teilung")[0] == 404


def test_annotating_a_new_video_needs_no_evaluation(web, home, monkeypatch):
    """Von Hand annotierte Videos hat die Maschine noch nie gesehen: "Daraus lernen" lässt sie vorher ansehen."""
    monkeypatch.setattr(store, "_scenes", lambda video, mtime: (4.5,))
    web("/api/hochladen", b"neu", X_Bewertung="1", X_Dateiname="kueche.mp4")
    d = json.loads(web("/api/clip?key=neu:kueche")[1])
    assert d["erkannt"] is d["annotation"] is d["korrektur"] is None and d["tabelle"] == "Bewertungs_Videos/Annotations.xml"
    assert json.loads(web("/api/schnitte?key=neu:kueche")[1]) == {"schnitte": [4.5]}
    assert web("/api/korrektur", {"key": "neu:kueche", "schritte": [{**STEP, "gegenstand": ""}], "fertig": True}, X_Bewertung="1")[0] == 400
    r = json.loads(web("/api/korrektur", {"key": "neu:kueche", "schritte": [STEP], "schnitte": [4.5], "fertig": True}, X_Bewertung="1")[1])
    assert r["erkannt"] is None and r["hinweis"] is None and list(_table(home)) == ["kueche"]
    d = json.loads(web("/api/clips")[1])
    assert [c["stand"] for c in d["clips"] if c["gruppe"] == "neu"] == ["fertig"] and d["fehler"] == {} and d["lernbar"] == 1
    asked = []
    monkeypatch.setattr(web.jobs, "add", lambda kind, title, cmd, clip=None: asked.append((kind, clip)) or {})
    assert web("/api/lernen", {}, X_Bewertung="1")[0] == 200 and asked == [("auswerten", "neu:kueche"), ("lernen", None)]


def test_video_can_be_read_in_parts(web):
    assert web("/video?key=reserve:R1")[:2] == (200, b"0123456789")
    code, body, head = web("/video?key=reserve:R1", Range="bytes=2-4")
    assert (code, body, head["Content-Range"]) == (206, b"234", "bytes 2-4/10")
    assert web("/video?key=reserve:R1", Range="bytes=-3")[1] == b"789" and web("/video?key=reserve:R1", Range="bytes=20-")[0] == 416


def test_upload_refuses_test_clips_and_foreign_paths(web, home):
    up = lambda name, data: web("/api/hochladen", data, X_Bewertung="1", X_Dateiname=name)  # noqa: E731
    code, body, _ = up("..%2F..%2Fmein%20clip.mp4", b"neu")
    assert code == 200 and json.loads(body)["key"] == "neu:mein_clip" and (home / "Bewertungs_Videos" / "mein_clip.mp4").read_bytes() == b"neu"
    assert up("umbenannt.mp4", b"testhaelfte")[0] == 400 and up("x.exe", b"neu")[0] == 400 and up("mein_clip.mp4", b"anders")[0] == 400
    assert [p.name for p in (home / "Bewertungs_Videos").iterdir()] == ["mein_clip.mp4"]


def test_jobs_run_one_after_another_and_can_be_stopped(home):
    jobs = server.Jobs(need_mb=0)
    a = jobs.add("auswerten", "a", [sys.executable, "-c", "print('hallo')"], "a")
    b = jobs.add("auswerten", "b", [sys.executable, "-c", "import time; time.sleep(60)"], "b")
    c = jobs.add("auswerten", "c", [sys.executable, "-c", "pass"], "c")
    assert jobs.add("auswerten", "b", [], "b") is b  # doppelt geklickt
    end = time.time() + 20
    while b["stand"] != "läuft" and time.time() < end:
        time.sleep(0.02)
    assert a["stand"] == "fertig" and c["stand"] == "wartet" and jobs.view()[0]["letzte"] == ["hallo"]
    jobs.stop(c["id"])
    while jobs.proc is None and time.time() < end:
        time.sleep(0.02)
    jobs.stop(b["id"])
    while b["ende"] is None and time.time() < end:
        time.sleep(0.02)
    assert (b["stand"], c["stand"]) == ("abgebrochen", "abgebrochen") and b["ende"] - b["beginn"] < 20


# ------------------------------------------------------------------------------------------------ Lernen
def _looks():
    grid = np.arange(0, 12, 0.5)
    return {"qwen": {n: {"t": grid, "p": np.full(len(grid), 0.5)} for n in ("ganz", "nah")},
            "handlung": {n: {"t": grid, "p": np.full((len(grid), 3), 1 / 3)} for n in ("lang", "kurz")}}  # fmt: skip


def test_checked_video_becomes_training_clip(home, monkeypatch):
    """Aus Greif- und Ablegezeiten werden Labels für jedes Bild, mit den Schnitten des Videos; unfertige Prüfungen zählen nicht."""
    from vidlearn.video.hands import HandTrack

    class Track:
        t, meta = np.arange(0, 12, 1 / 30), {"cuts": [6.0]}

    monkeypatch.setattr(HandTrack, "load", staticmethod(lambda f: Track))
    monkeypatch.setattr(A.action, "class_names", lambda: ["Picking something up", "Putting something down", "Holding something"])
    c = store.list_clips()["reserve:R1"]
    store.OUT.mkdir(parents=True)
    (store.OUT / "reserve_R1_hands.npz").touch()
    pickle.dump(_looks(), open(store.OUT / "reserve_R1_blicke.pkl", "wb"))
    store.save_rating(c, {"schritte": [STEP], "fertig": False})
    assert store.training_clips() == []
    store.save_rating(c, {"schritte": [STEP], "fertig": True})
    (x,) = store.training_clips()
    t, y = x["feat"]["t"], x["lab"]["y_hold"]
    assert (x["set"], x["stem"], x["ann"]) == ("reserve", "R1", [(2.0, 5.0)])
    assert y[(t > 2.1) & (t < 4.9)].all() and not y[(t < 1.9) | (t > 5.1)].any() and x["feat"]["C"][:, 3].sum() == 2
    assert all(A.view(x, a)["feat"]["H"].shape[0] == len(t) for a in U.WHO)
    known = {("reserve", "R1"): 1, ("neu", "kueche"): 2}  # und später gilt für ihn die ungesehene Vorhersage
    assert U.known_key(c.video, known) == ("reserve", "R1") and U.known_key(home / "Bewertungs_Videos" / "kueche_2.mp4", known) is None
    assert x["goals"] == [{"on"}]  # aus dem berichtigten Ziel lernt die Relation


def test_every_correction_gets_its_own_nets():
    a = {"key": "neu:a", "ann": [(1.0, 2.0)]}
    names = {U._check([]), U._check([a]), U._check([{**a, "ann": [(1.0, 2.5)]}]), U._check([a, {**a, "key": "neu:b"}])}
    assert len(names) == 4 and "anwendung" in names
    clips = [{"key": f"{s}:{i}", "set": s} for s in ("train", "setb") for i in range(6)]
    assert A.splits(clips, [], "anwendung@123", 0) == A.splits(clips, [], "anwendung", 0)


def _model(path: Path, known: dict, **info) -> Path:
    path.mkdir(parents=True)
    (path / "netze.pt").touch()
    pickle.dump(known, open(path / "ungesehen.pkl", "wb"))
    (path / "info.json").write_text(json.dumps(info), encoding="utf-8")
    return path


def test_candidate_is_compared_on_unseen_clips_and_only_used_when_adopted(home, monkeypatch):
    t = np.arange(0, 20, 0.1)
    par = {n: {"switch": 4.0, "min_carry": 0.5, "min_gap": 0.3} for n in (*U.WHO, U.JOINT)}

    def entry(*spans):
        p = np.full(len(t), 0.05)
        for a, b in spans:
            p[(t >= a) & (t <= b)] = 0.95
        return {"t": t, "p": {a: p for a in U.WHO}, "params": par}

    clips = {k: {"key": k, "set": s, "stem": "x", "ann": [(2.0, 5.0), (8.0, 11.0)], "feat": {"t": t}} for k, s in (("a", "train"), ("b", "neu"))}
    old = _model(U.MODELS / "verstehen_20260101_000000", {("train", "x"): entry((2, 5), (8, 11))})
    monkeypatch.setattr(U, "predict_new", lambda c, m: (entry((2, 5), (15, 17))["p"], par))
    both = {("train", "x"): entry((2, 5), (8, 11)), ("neu", "x"): entry((2, 5), (8, 11))}
    v = U.compare(old, both, clips)
    assert v == {"bekannt": {"schritte": 2, "vorher": 2, "nachher": 2, "zuviel_vorher": 0, "zuviel_nachher": 0},
                 "neu": {"schritte": 2, "vorher": 1, "nachher": 2, "zuviel_vorher": 1, "zuviel_nachher": 0}}  # fmt: skip
    assert U.candidate() is None
    _model(U.MODELS / "kandidat_20260102_000000", both, vergleich=v)
    assert U.latest_model() == old and U.candidate()["vergleich"] == v
    U.adopt_candidate(False)
    assert U.latest_model() == old and U.candidate() is None
    _model(U.MODELS / "kandidat_20260103_000000", both, vergleich=v)
    assert U.adopt_candidate().name == "verstehen_20260103_000000" == U.latest_model().name and U.candidate() is None and old.exists()
    with pytest.raises(ValueError):
        U.adopt_candidate()
