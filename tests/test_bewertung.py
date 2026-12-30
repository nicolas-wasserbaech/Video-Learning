"""Prüfoberfläche: gesperrte Testclips, Korrekturen, Webserver und das Lernen daraus. Alles in eigenen Ordnern, ohne GPU."""
import json
import pickle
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
    for bad in ({**STEP, "t_release": 1.0}, {**STEP, "t_release": None}, {**STEP, "t_grasp": float("nan")},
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
    assert U.known_clip(c.video, known) == 1 and U.known_clip(home / "Bewertungs_Videos" / "kueche_2.mp4", known) is None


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
