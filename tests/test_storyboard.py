"""Drehbuch (storyboard.py): erst die Reihenfolge der gegriffenen Gegenstände, dann Hand und Objekte im Rückblick."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from vidlearn.task.spec import add_named, choose_reference
from vidlearn.video import carries as C
from vidlearn.video import step_carries as S
from vidlearn.video import storyboard as B
from vidlearn.video.object_states import FrameDetections
from vidlearn.video.synthetic import make_synthetic_track

from test_carries import _FakeSegmenter


def test_answers_are_read_as_colour_and_noun():
    assert B.read_name('silver", "object": "Tin can"}') == ("silver", "tin can")
    assert B.read_name('blue", "object": "blue stone') == ("blue", "stone")  # Farbe nicht doppelt, Antwort darf abgeschnitten sein
    assert B.read_name('none", "object": "scissors"}') == ("", "scissors")
    assert B.read_name('red", "object": "hand"}') is None and B.read_name("a long explanation") is None


def test_story_becomes_prompt_groups_per_step():
    s = lambda *n: {"t_grasp": 0.0, "t_release": 1.0, "names": [list(x) for x in n]}  # noqa: E731
    story = [s(("silver", "can", 0.7), ("silver", "tin can", 0.6)), s(("white", "paper", 0.5)), s(("silver", "cans", 0.6)), s()]
    prompt, owner = B.prompt_from_story(story, "can,metal can / mug,cup")
    assert owner == [0, 1, 0, None]  # Mehrzahl ist derselbe Gegenstand, ohne Antwort keine Gruppe
    a, b = prompt.split(" / ")
    assert a.split(",")[:2] == ["silver can", "silver tin can"] and "metal can" in a and b == "white paper,paper"
    two, _ = B.prompt_from_story([s(("red", "stone", 0.9)), s(("blue", "stone", 0.9))])
    assert two == "red stone / blue stone"  # "stone" allein trennt die beiden nicht
    assert B.prompt_from_story([s()]) == (None, [None])


def test_story_is_asked_once_per_step_and_cached(tmp_path, monkeypatch):
    frames = [[np.zeros((40, 60, 3), np.uint8)] * 3] * 2
    monkeypatch.setattr(B, "step_frames", lambda *a, **k: frames)
    calls = []

    class Vlm:
        def complete(self, batch, question, prefix):
            calls.append(len(batch))
            p = 0.4 if len(calls) == 1 else 0.8  # der Ausschnitt ist sicherer
            return [(f'red", "object": "{"mug" if p < 0.5 else "cup"}"}}', p)] * len(batch)

    steps, cache = [(1.0, 2.0), (3.0, 4.0)], tmp_path / "x_drehbuch.json"
    story = B.storyboard("x.mp4", steps, cache, Vlm())
    assert calls == [2, 2] and [n[1] for n in story[0]["names"]] == ["cup", "mug"]
    assert B.storyboard("x.mp4", steps, cache, Vlm()) == story and calls == [2, 2]  # aus dem Zwischenspeicher
    B.storyboard("x.mp4", [(1.0, 2.5), (3.0, 4.0)], cache, Vlm())  # andere Schritte: neu fragen
    assert len(calls) == 4 and json.loads(cache.read_text(encoding="utf-8"))["schritte"][0] == [1.0, 2.5]


def _dets(t, rows, groups=(("can",), ("paper",))):
    """rows: (von, bis, Box, Begriff)."""
    terms = [x for g in groups for x in g]
    out = [(i, b, terms.index(w)) for a, e, b, w in rows for i in np.flatnonzero((t >= a) & (t <= e))]
    out.sort(key=lambda r: r[0])
    box = np.array([r[1] for r in out], float)
    n = len(out)
    return FrameDetections(t, np.array([r[0] for r in out]), box, box[:, :2] + box[:, 2:] / 2, np.full(n, 0.8), np.array([r[2] for r in out]),
                           np.full((n, 4), 0.25), {"prompts": terms, "groups": [list(g) for g in groups]})  # fmt: skip


OLD, NEW, STAYS = [100, 100, 40, 40], [400, 200, 40, 40], [250, 300, 40, 40]


def test_scene_change_shows_the_moved_object():
    t = np.arange(0, 12, 0.1)
    dets = _dets(t, [(0, 4, OLD, "can"), (6.5, 12, NEW, "can"), (0, 12, STAYS, "can"), (6, 12, [500, 20, 40, 40], "paper")])
    came, gone = S.changes(dets, 0, 0, len(t), 4.0, 6.0, -np.inf, np.inf)
    assert [c.named for c in came] == [True, False]  # der genannte Gegenstand zuerst
    np.testing.assert_allclose(came[0].box, NEW), np.testing.assert_allclose(gone[0].box, OLD)
    assert S.at_arrival(np.array(NEW) + 5, came) and not S.at_arrival(STAYS, came)
    assert S.changes(dets, 0, 0, len(t), 4.0, 6.0, -np.inf, 6.1) == ([], [])  # nächster Griff sofort: kein Vergleich möglich


def test_marks_on_objects_that_leave_their_place_come_first():
    t = np.arange(0, 12, 0.1)
    dets = _dets(t, [(0, 4, OLD, "can"), (0, 12, STAYS, "can")])
    m = lambda x, y: C.Candidate(35, 40, np.array([x, y], float), 35)  # noqa: E731
    stays, unknown, leaves = m(270, 320), m(600, 50), m(120, 120)
    assert S.in_hindsight([stays, unknown, leaves], dets, 0, 4.0, 6.0, 3, 0, len(t)) == [leaves, unknown, stays]
    assert S.in_hindsight([stays, unknown, leaves], dets, 0, 4.0, 6.0, 1, 0, len(t)) == [leaves]


def test_object_is_followed_from_its_new_place(monkeypatch):
    """Auch ohne jede erkannte Hand: Der neu dazugekommene Gegenstand wird bis zu seinem alten Platz zurückverfolgt."""
    track, truth = make_synthetic_track()

    def frames_with_index(video, idx):
        for i in idx:
            img = np.zeros((track.height, track.width, 3), np.uint8)
            img[..., 0], img[..., 1] = i % 256, i // 256
            yield img

    monkeypatch.setattr(C, "_read_frames", frames_with_index)
    monkeypatch.setattr(S, "_read_frames", frames_with_index)
    boxes = truth["object_track"].boxes
    seg = _FakeSegmenter(boxes, min(1.0, 960 / track.width))
    g, r, t = truth["t_grasp"], truth["t_release"], track.t
    dets = _dets(t, [(0, g, boxes[0], "can"), (r, t[-1], boxes[-1], "can")])
    seen = (t < g - 0.5) | (t > r + 0.8)
    track.valid = track.valid & seen
    if track.alt_valid is not None:
        track.alt_valid = track.alt_valid & seen
    (c,) = S.carries_from_steps("egal.mp4", track, [(0, len(t))], [(g, r)], seg, dets, verbose=False, named=[0])
    mid = lambda b: np.asarray(b)[:2] + np.asarray(b)[2:] / 2  # noqa: E731
    assert (c.t_grasp, c.t_release) == pytest.approx((g, r))
    assert np.linalg.norm(mid(c.box_before) - mid(boxes[0])) < 10 and np.linalg.norm(mid(c.box_after) - mid(boxes[-1])) < 10


def test_hand_before_each_grasp_is_the_one_that_will_grasp():
    track, _ = make_synthetic_track()
    n, t = len(track), track.t
    track.alt_valid, track.alt_image_lm = np.ones(n, bool), track.image_lm + 0.2
    track.alt_world_lm, track.alt_score = track.world_lm.copy(), np.ones(n)
    track.valid = np.ones(n, bool)
    main = track.image_lm.copy()

    def carry(g, r, hand):
        nan = np.full((2, 4), np.nan)
        return C.Carry(0, g, r, g, r, np.zeros(4), np.zeros(4), 50.0, 2.0, 0.0, np.array([g, r]), nan, hand=hand)

    T = t[-1]
    cs = [carry(0.3 * T, 0.4 * T, 0), carry(0.4 * T + 0.2 * T, 0.7 * T, 1)]
    out, _ = C.hand_at_objects(track, cs, [(0, n)], by_step=True)
    early, late = int(0.1 * n), int(0.55 * n)  # vor dem ersten bzw. (nach der Mitte der Pause) vor dem zweiten Greifen
    assert np.allclose(out.image_lm[early], main[early]) and np.allclose(out.image_lm[late], main[late] + 0.2)


def test_neighbour_of_the_same_kind_is_a_reference():
    obj = (100, 100, 40, 60)
    seen = [[("silver can", (150, 100, 40, 60), 0.8), ("silver can", (101, 101, 40, 60), 0.9)]] * 2
    assert choose_reference(obj, seen, 500, exclude_labels={"silver can"}) is None
    ref = choose_reference(obj, seen, 500, exclude_labels={"silver can"}, twins=True)
    assert ref["label"] == "silver can" and ref["relation"] == "next_to" and ref["box"][0] == 150


def test_other_object_in_the_second_answer_is_no_synonym():
    """Andere Farbe und anderer Name: das zweite Bild zeigte etwas anderes (TT4: Würfel in der grünen Tasse)."""
    prompt, owner = B.prompt_from_story([{"names": [["blue", "box", 0.7], ["green", "mug", 0.6]]}])
    assert owner == [0] and "mug" not in prompt and "box" in prompt


def test_hindsight_does_not_compare_across_a_cut():
    """Nach dem Schnitt steht alles woanders – das ist kein Abgang (TT4 nahm die ruhende Flasche)."""
    from vidlearn.video.step_carries import in_hindsight
    from vidlearn.video.carries import Candidate

    t = np.arange(60) / 10.0
    frames = np.arange(0, 30)  # nur in der ersten Einstellung erkannt
    box = np.tile([100.0, 100.0, 50.0, 50.0], (30, 1))
    dets = SimpleNamespace(t=t, frame=frames, box=box, score=np.full(30, 0.9), label=np.ones(30, int),
                           meta={"prompts": ["cube", "bottle"], "groups": [["cube"], ["bottle"]]})  # fmt: skip
    hand = Candidate(25, 26, np.array([300.0, 300.0]), 25)
    bottle = Candidate(25, 26, np.array([125.0, 125.0]), 25)
    got = in_hindsight([hand, bottle], dets, 0, 2.9, 4.0, 5, 0, 30)
    assert got[0] is hand


def test_names_of_the_story_do_not_hide_the_support():
    """T13: "puzzle cube" lag auf der Box der Verpackung unter dem Würfel – die Unterlage behält ihren Namen, neue Funde kommen dazu."""
    pack, mug = [100, 100, 200, 300], [500, 100, 80, 80]
    got = add_named([("box", pack, 0.26)], [("puzzle cube", pack, 0.33), ("brown mug", mug, 0.8)], ["puzzle cube", "cube"])
    assert [d[0] for d in got] == ["box", "brown mug"]
    assert add_named([("cup", mug, 0.5)], [("brown mug", mug, 0.8)], ["cube"])[0][0] == "brown mug"
