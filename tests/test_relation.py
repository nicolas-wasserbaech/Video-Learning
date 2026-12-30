"""Gelernte Relation (understand/relation.py): auf etwas abgelegt oder nicht."""
import pickle

import numpy as np
import pytest

from vidlearn.understand import apply as U
from vidlearn.understand import relation as R

T = np.arange(0, 10, 0.25)


def _looks(t_on=()):
    """Blicke, in denen Klasse 3 nur rund um die Zeiten t_on wahrscheinlich ist ("etwas auf etwas legen"), sonst Klasse 5."""
    p = np.full((len(T), 174), 1e-3)
    for i, t in enumerate(T):
        p[i, 3 if any(abs(t - x) < 1 for x in t_on) else 5] = 0.8
    return {b: {"t": T, "p": p} for b in ("lang", "kurz")}


def _table(n=12, seed=0):
    rng = np.random.default_rng(seed)
    X = [R.features(_looks((5,) if i % 2 else ()), 5.0) + rng.normal(0, 0.1, 522) for i in range(n)]
    return {"X": np.stack(X), "y": np.array([2 if i % 2 else 0 for i in range(n)]), "family": np.array([f"train:{i}" for i in range(n)])}


def test_relation_is_learned_from_the_video_impression_around_the_release():
    assert R.placed_on(_table(), _looks((2,)), [2.0, 7.0]) == [True, False]
    assert R.placed_on(_table(), _looks(), []) == []


def test_a_clip_is_judged_without_its_own_family():
    """Eine einzige, falsch beschriftete Familie kippt das Urteil nur, wenn sie mitlernt."""
    t = _table()
    wrong = {"X": np.concatenate([t["X"]] + [t["X"][1::2]] * 4), "y": np.concatenate([t["y"], np.zeros(24, int)]),
             "family": np.concatenate([t["family"], np.full(24, "setb")])}  # fmt: skip
    assert R.placed_on(wrong, _looks((5,)), [5.0]) == [False]
    assert R.placed_on(wrong, _looks((5,)), [5.0], without="setb") == [True]
    assert R.family("setb", "TT1") == R.family("setb", "TT9") == "setb"
    assert R.family("yt", "YT1_rosa_turm") == R.family("yt", "YT4_rosa_turm") != R.family("yt", "YT10_hanoi")
    assert R.family("train", "Video_1") != R.family("train", "Video_2")


def test_corrected_goals_become_examples_at_the_time_the_net_found():
    clip = {"set": "neu", "stem": "kueche", "ann": [(1.0, 3.0), (5.0, 8.0)], "goals": [{"on"}, {"free"}], "looks": {"handlung": _looks((3.4,))}}
    t = R.collect([clip], {("neu", "kueche"): [[1.2, 3.4], [5.1, 9.9]]})
    n, mid = len(R.SHIFTS), R.SHIFTS.index(0.0)
    assert t["y"].tolist() == [2] * n + [0] * n and set(t["family"]) == {"neu:kueche"}
    assert np.allclose(t["X"][mid], R.features(_looks((3.4,)), 3.4))  # gefundene Zeit
    assert np.allclose(t["X"][n + mid], R.features(_looks((3.4,)), 8.0))  # zu weit daneben gefunden: annotierte Zeit


def test_pipeline_asks_the_model_and_falls_back_to_the_rules(tmp_path, monkeypatch):
    m = tmp_path / "m"
    m.mkdir()
    pickle.dump({("train", "Video_1"): None}, open(m / "ungesehen.pkl", "wb"))
    v = tmp_path / "Trainings_Videos" / "Video_1.mp4"
    assert U.placed_on(v, T, tmp_path / "b.pkl", [5.0], m) is None  # Modell ohne gelernte Relation
    pickle.dump(_table(), open(m / R.FILE, "wb"))
    monkeypatch.setattr(U.action, "load_looks", lambda s, c: _looks((5,)))
    monkeypatch.setattr(U, "looks", lambda *a: pytest.fail("bekannter Clip wurde neu angesehen"))
    assert U.placed_on(v, T, tmp_path / "b.pkl", [5.0, 9.0], m) == [True, False]
    monkeypatch.setattr(U, "looks", lambda *a: {"qwen": {}, "handlung": _looks()})
    assert U.placed_on(tmp_path / "Bewertungs_Videos" / "x.mp4", T, tmp_path / "b.pkl", [5.0], m) == [False]


def test_learned_relation_overrules_the_tracked_stack(monkeypatch, tmp_path):
    from types import SimpleNamespace as NS

    from vidlearn.video import pipeline as P

    steps = [{"obj": 0, "t_grasp": 1.0, "t_release": 2.0, "on": None, "grasp_level": 0, "release_level": 0},
             {"obj": 1, "t_grasp": 3.0, "t_release": 4.0, "on": 0, "grasp_level": 0, "release_level": 1},
             {"obj": 0, "t_grasp": 5.0, "t_release": None, "on": None, "grasp_level": 0, "release_level": 0}]  # fmt: skip
    obj = NS(meta={"steps": steps})
    monkeypatch.setattr(U, "placed_on", lambda *a: None)
    P.learned_relations(tmp_path / "x.mp4", NS(t=T), obj, tmp_path / "x.npz")
    assert steps[1]["on"] == 0 and "placed_on" not in obj.meta
    monkeypatch.setattr(U, "placed_on", lambda video, t, cache, times: [True, False])
    P.learned_relations(tmp_path / "x.mp4", NS(t=T), obj, tmp_path / "x.npz")
    assert obj.meta["placed_on"] == [[2.0, True], [4.0, False]]
    assert steps[1]["on"] is None and steps[1]["release_level"] == 0
    one = NS(meta={"carries": [{"t_grasp": 1.0, "t_release": 2.0}, {"t_grasp": 3.0, "t_release": 4.0}]})  # nur ein Gegenstand
    P.learned_relations(tmp_path / "x.mp4", NS(t=T), one, tmp_path / "x.npz")
    assert one.meta["placed_on"] == [[2.0, True], [4.0, False]]
