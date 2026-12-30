"""Gelerntes Verstehen in der Pipeline: Schritte des Gremiums (understand/apply.py) → Tragephasen (video/step_carries.py)."""

import pickle

import numpy as np
import pytest

from vidlearn.understand import agents as A
from vidlearn.understand import apply as U
from vidlearn.video import carries as C
from vidlearn.video import step_carries as S
from vidlearn.video.synthetic import make_synthetic_track

from test_carries import _FakeSegmenter


@pytest.fixture
def scene(monkeypatch):
    """Künstliche Szene: Greifen 2,0 s, Ablegen 5,2 s; das Bild trägt nur seine Nummer, SAM ist nachgestellt."""
    track, truth = make_synthetic_track()

    def frames_with_index(video, frame_indices):
        for i in frame_indices:
            img = np.zeros((track.height, track.width, 3), np.uint8)
            img[..., 0], img[..., 1] = i % 256, i // 256
            yield img

    monkeypatch.setattr(C, "_read_frames", frames_with_index)
    monkeypatch.setattr(S, "_read_frames", frames_with_index)
    boxes = truth["object_track"].boxes
    return track, truth, boxes, _FakeSegmenter(boxes, min(1.0, 960 / track.width))


def _mid(box):
    return np.asarray(box)[:2] + np.asarray(box)[2:] / 2


def test_pieces_follow_the_cuts():
    t = np.arange(0, 10, 0.1)
    ranges = [(0, 40), (40, 70), (70, 100)]
    assert S.pieces((1.0, 3.0), ranges, t) == [(0, 1.0, 3.0)]
    assert [(p[0], p[1], p[2]) for p in S.pieces((3.0, 8.0), ranges, t)] == [(0, 3.0, None), (1, None, None), (2, None, 8.0)]
    assert S.pieces((3.85, 6.0), ranges, t) == [(1, 4.0, 6.0)]  # nur Rundung vor dem Schnitt: am Schnitt gegriffen
    assert S.pieces((3.0, 6.0), ranges, t, ignore={1}) == [(0, 3.0, pytest.approx(3.9))]  # Wiederholung übersprungen


def test_step_times_stay_and_the_object_is_found(scene):
    track, truth, boxes, seg = scene
    step = (truth["t_grasp"] + 0.2, truth["t_release"] - 0.1)
    (c,) = S.carries_from_steps("egal.mp4", track, [(0, len(track))], [step], seg, verbose=False)
    assert (c.t_grasp, c.t_release) == pytest.approx(step)
    assert np.linalg.norm(_mid(c.box_before) - _mid(boxes[0])) < 5 and np.linalg.norm(_mid(c.box_after) - _mid(boxes[-1])) < 5
    assert c.displacement > 1 and c.evidence > 0.8 and c.crop_before is not None and c.crop_after is not None


def test_object_is_followed_across_a_cut(scene):
    track, truth, boxes, seg = scene
    cut = int(np.searchsorted(track.t, 3.5))
    cs = S.carries_from_steps("egal.mp4", track, [(0, cut), (cut, len(track))], [(2.0, 5.2)], seg, verbose=False)
    assert [(c.shot, c.t_grasp, c.t_release) for c in cs] == [(0, 2.0, None), (1, None, 5.2)]
    assert len(C.steps_of(cs)) == 1 and np.linalg.norm(_mid(cs[1].box_after) - _mid(boxes[-1])) < 5


def test_object_is_found_backwards_if_the_hand_covers_it_before_the_grasp(scene):
    """Kein freier Blick vor dem Greifen: Der Gegenstand wird nach dem Ablegen markiert und zurückverfolgt."""
    track, truth, boxes, seg = scene
    late = int(np.searchsorted(track.t, truth["t_grasp"] - 0.1))  # der Clip beginnt mit der Hand schon am Objekt
    n = len(track)
    cut = [(0, late), (late, n)]
    (c,) = S.carries_from_steps("egal.mp4", track, cut, [(truth["t_grasp"] + 0.4, truth["t_release"])], seg, verbose=False)
    assert c.prompt[0] > truth["t_release"] and c.shot == 1  # markiert nach dem Ablegen
    assert np.all(np.diff(c.t_track) > 0) and c.t_onset < c.t_stop <= c.t_release
    assert np.linalg.norm(_mid(c.box_before) - _mid(boxes[0])) < 10 and np.linalg.norm(_mid(c.box_after) - _mid(boxes[-1])) < 5


def test_mark_after_the_grasp_keeps_the_learned_time():
    """Erst nach dem Greifen markiert: Lag der Gegenstand dort still, ist es sein Platz; war er unterwegs, zeigt die Hand den Ort."""
    t = np.arange(0, 6, 0.1)
    lm = np.zeros((len(t), 21, 2)) + np.array([100.0, 100.0])
    views = [(lm, np.ones(len(t), bool))]

    def late(step):
        tt = t[25:45]
        boxes = np.column_stack([200 + step * np.arange(len(tt)), np.full(len(tt), 200.0), np.full(len(tt), 40.0), np.full(len(tt), 40.0)])
        c = C.Carry(0, 2.0, 5.0, 2.0, 5.0, boxes[0].copy(), boxes[-1].copy(), 40.0, 2.0, 1.0, tt, boxes, None, None, None, 0, np.zeros(len(tt), int))
        S.start_of_late(c, views, t, 2.0)
        return c

    assert late(0.0).t_grasp == 2.0 and np.allclose(_mid(late(0.0).box_before), [220, 220])
    assert late(20.0).t_grasp == 2.0 and np.allclose(_mid(late(20.0).box_before), [100, 100])


def test_detector_box_vouches_for_the_size_if_the_hand_looks_small():
    mask = np.zeros((400, 600), bool)
    mask[100:300, 100:200] = True  # 141 px groß, Hand nur 40 px: für die Hand zu groß
    kw = dict(s=1.0, hs_obj=40.0, views=[], hands=[], j=0, held=True)
    assert "unplausibel" in C._first_mask_problem(mask, 5.0, **kw)
    box = np.array([95.0, 95.0, 110.0, 210.0])
    assert C._first_mask_problem(mask, 5.0, **kw, ref_box=box, either=True) is None
    small = np.array([0.0, 0.0, 30.0, 30.0])  # Erkennung passt nicht, aber die Hand belegt die Größe
    assert C._first_mask_problem(mask, 5.0, **{**kw, "hs_obj": 140.0}, ref_box=small, either=True) is None


def test_without_a_mask_the_hand_shows_the_place(scene):
    track, truth, boxes, _ = scene
    elsewhere = np.tile([5.0, 5.0, 20.0, 20.0], (len(track), 1))  # SAM findet an der Hand nie einen Gegenstand
    seg = _FakeSegmenter(elsewhere, min(1.0, 960 / track.width))
    (c,) = S.carries_from_steps("egal.mp4", track, [(0, len(track))], [(2.0, 5.2)], seg, verbose=False)
    hand = np.linalg.norm(track.image_lm[0, 9, :2] * [track.width, track.height] - track.image_lm[0, 0, :2] * [track.width, track.height])
    assert c.crop_before is None and (c.t_grasp, c.t_release) == (2.0, 5.2)
    assert np.linalg.norm(_mid(c.box_before) - _mid(boxes[0])) < hand and np.linalg.norm(_mid(c.box_after) - _mid(boxes[-1])) < hand


def test_step_without_hand_and_object_is_dropped(scene):
    track, _, _, seg = scene
    track.valid[:] = False
    assert S.carries_from_steps("egal.mp4", track, [(0, len(track))], [(2.0, 5.2)], seg, verbose=False) == []


# ------------------------------------------------------------------------------------------------ Gremium anwenden
PAR = {"switch": 4.0, "min_carry": 0.5, "min_gap": 0.3}
PARAMS = {n: PAR for n in ("qwen", "handlung", U.JOINT)}


def _curve(t, *spans, hi=0.95):
    p = np.full(len(t), 0.05)
    for a, b in spans:
        p[(t >= a) & (t <= b)] = hi
    return p


def test_agents_that_agree_are_counted():
    t = np.arange(0, 20, 0.1)
    p = {"qwen": _curve(t, (2, 5)), "handlung": _curve(t, (2, 5), (10, 14), hi=0.99)}
    p["qwen"][(t >= 10) & (t <= 14)] = 0.45  # Qwen zweifelt: gemeinsam reicht es, allein nicht
    s = U.decide_steps(t, p, PARAMS)
    assert [(round(x["t_grasp"]), round(x["t_release"]), x["einig"]) for x in s] == [(2, 5, 2), (10, 14, 1)]


def test_quick_moves_stay_separate_steps():
    """Dekodieren in Zeitlupe: Zwei Gegenstände, mit 0,3 s Pause nacheinander versetzt, bleiben zwei Schritte; die Zeiten verschieben sich nicht."""
    t = np.arange(0, 20, 0.1)
    par = {"switch": 10.0, "min_carry": 0.5, "min_gap": 0.3}
    p = _curve(t, (2, 6), (6.5, 7.6), (8.1, 9.3), hi=0.95)
    slow = U.slow_steps(t, p, par)
    assert len(U.A._steps({"feat": {"t": t}}, p, par)) < 3 == len(slow)
    assert np.allclose(slow, [[2, 6], [6.5, 7.6], [8.1, 9.3]], atol=0.15)


def test_known_clips_get_the_unseen_prediction(tmp_path, monkeypatch):
    """Clips, mit denen gelernt wurde, dürfen nie vom fertigen Modell beurteilt werden (es kennt sie auswendig)."""
    t = np.arange(0, 20, 0.1)
    entry = lambda *spans: {"t": t, "p": {a: _curve(t, *spans) for a in U.WHO}, "params": PARAMS}  # noqa: E731
    known = {("train", "Video_1"): entry((1, 3)), ("train", "Video_1_Figure"): entry((6, 9))}
    (tmp_path / "m").mkdir()
    pickle.dump(known, open(tmp_path / "m" / "ungesehen.pkl", "wb"))
    monkeypatch.setattr(U, "looks", lambda *a: pytest.fail("bekannter Clip wurde neu angesehen"))
    v = tmp_path / "Trainings_Videos" / "Video_1_Figure_mehrstufig.mp4"
    r = U.understand(v, t, [(0, len(t))], tmp_path / "b.pkl", tmp_path / "m")
    assert r["quelle"] == "ungesehen" and [round(s["t_grasp"]) for s in r["steps"]] == [6]
    assert U.known_clip(tmp_path / "Andere" / "Video_1.mp4", known) is None


def test_decoding_values_of_a_clip_never_come_from_itself(tmp_path, monkeypatch):
    t = np.arange(0, 20, 0.1)
    clips = {k: {"key": k, "set": "train", "stem": k, "ann": [(2.0, 5.0)], "feat": {"t": t}} for k in "abcd"}
    monkeypatch.setattr(A, "agent_file", lambda ch, a, close, e, r: tmp_path / f"{a}_{r}.pkl")
    folds = [[("a", "b"), ("c", "d")], [("a", "c"), ("b", "d")]]  # je Wiederholung andere Testclips
    for a in U.WHO:
        for r, f in enumerate(folds):
            out = [{"test": {k: _curve(t, (2, 5)) for k in te}, "inner": {k: _curve(t, (2, 5)) for k in "abcd" if k not in te}} for te in f]
            pickle.dump(out, open(tmp_path / f"{a}_{r}.pkl", "wb"))
    asked = []
    monkeypatch.setattr(U, "_choose_all", lambda c, P: asked.append(set(P["qwen"])) or {"nr": len(asked) - 1})
    un = U.unseen(clips, 50, 2, workers=1)
    assert len(un) == 4 and all(k not in asked[un["train", k]["params"]["nr"]] for k in "abcd")


def test_new_video_is_judged_by_the_trained_nets(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from vidlearn.understand.model import make_net
    from vidlearn.understand.train import _arrays

    monkeypatch.setattr(U.action, "class_names", lambda: ["Picking something up", "Putting something down", "Holding something"])
    t = np.arange(0, 12, 1 / 30)
    grid = np.arange(0, 12, 0.5)
    seen = {"qwen": {n: {"t": grid, "p": _curve(grid, (3, 7))} for n in ("ganz", "nah")},
            "handlung": {n: {"t": grid, "p": np.full((len(grid), 3), 1 / 3)} for n in ("lang", "kurz")}}  # fmt: skip
    clip = U.new_clip(t, [(0, 150), (150, len(t))], seen)
    assert clip["feat"]["C"][:, 3].sum() == 2 and clip["feat"]["C"][:, 0].max() == 0  # nur Schnitte, keine Handdaten
    nets = {}
    for a in U.WHO:
        H, O, _ = _arrays(A.view(clip, a), None)
        stats = (np.zeros(H.shape[1]), np.ones(H.shape[1]), np.zeros(O.shape[2]), np.ones(O.shape[2]))
        nets[a] = [{"state": make_net("standard", H.shape[1], O.shape[2]).state_dict(), "norm": stats}]
    (tmp_path / "m").mkdir()
    torch.save({"nets": nets, "params": PARAMS, "size": "standard"}, tmp_path / "m" / "netze.pt")
    pickle.dump({}, open(tmp_path / "m" / "ungesehen.pkl", "wb"))
    monkeypatch.setattr(U, "looks", lambda *a: seen)
    r = U.understand(tmp_path / "neu.mp4", t, [(0, 150), (150, len(t))], tmp_path / "b.pkl", tmp_path / "m")
    assert r["quelle"] == "modell" and isinstance(r["steps"], list)


def test_mask_that_stays_at_its_place_was_not_carried():
    """Von der Verpackung wird ein Würfel genommen: Die Maske wächst, verlässt ihren Platz aber nie (T22). Getragenes verlässt ihn."""
    start = np.array([100.0, 100.0, 60.0, 60.0])
    grown = np.array([[100, 100, 60, 60], [98, 90, 64, 90], [96, 60, 70, 120], [96, 60, 70, 120]], float)
    hidden = np.array([[100, 100, 60, 60], [130, 100, 30, 60], [100, 100, 60, 60]], float)
    moved = np.array([[100, 100, 60, 60], [150, 80, 60, 60], [240, 60, 60, 60], [300, 100, 60, 60]], float)
    assert S.stays_in_place(grown, start) >= S.STAYS and S.stays_in_place(hidden, start) >= S.STAYS
    assert S.stays_in_place(moved, start) < 0.2


def test_step_without_any_evidence_for_the_same_object_starts_a_new_one():
    from vidlearn.video.carries import Carry, link_carries

    def c(shot, g, r):
        b = np.array([10.0, 10.0, 50.0, 50.0])
        ts = np.array([g, r])
        return Carry(shot, g, r, g, r, b, b, 50.0, 2.0, 1.0, ts, np.stack([b, b]), None, None, None, 0, np.zeros(2, int))

    steps = [c(0, 1.0, 3.0), c(1, 6.0, 8.0)]
    assert link_carries(steps, [0, 1]) == [0, 0]  # mit Regeln wie bisher
    assert link_carries(steps, [0, 1], blind_new=True) == [0, 1]
    assert link_carries(steps, [0, 1], labels=[(0, 0), (0, 0)], blind_new=True) == [0, 0]  # gleicher Begriff spricht dafür
