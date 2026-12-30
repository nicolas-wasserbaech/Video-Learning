"""Gremium (vidlearn/understand/{agents,action}): ohne Modelle, die Agenten sind nachgestellt."""
import pickle

import numpy as np
import pytest

from vidlearn.understand import action as V
from vidlearn.understand import agents as G


@pytest.fixture
def video(tmp_path):
    """4 s, 20 Bilder/s, 160×96: Von 1 bis 3 s wandert ein heller Block durch die rechte Bildhälfte."""
    cv2 = pytest.importorskip("cv2")
    p = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (160, 96))
    for i in range(80):
        im = np.full((96, 160, 3), 30, np.uint8)
        if 20 <= i < 60:
            im[40:60, 80 + i : 100 + i] = 230
        w.write(im)
    w.release()
    return p


def test_action_windows_cover_the_time_and_follow_the_motion(video):
    W = list(V.windows(video, np.array([0.0, 2.0, 9.0]), 0.5))
    assert len(W) == 3 and all(len(ims) == V.N_FRAMES == len(g) for ims, g in W)
    assert V.motion_center(W[0][1]) is None  # am Anfang bewegt sich nichts
    cy, cx = V.motion_center(W[1][1])
    assert 0.35 < cy < 0.7 and cx > 0.65
    zoom = V.square(W[1][0][8], (cy, cx), True)
    assert zoom.shape == (V.SIDE, V.SIDE, 3) and zoom.mean() > V.square(W[1][0][8], (cy, cx), False).mean()


def test_action_look_batches_all_windows(video):
    seen = []

    def fake(batch):
        seen.append(len(batch))
        return np.full((len(batch), 174), 1 / 174)

    r = V.look(video, "kurz", 0.0, 4.0, fake)
    assert len(r["t"]) == 16 == sum(seen) and r["p"].shape == (16, 174) and max(seen) <= V.BATCH


def test_slow_motion_looks_twice_as_often_with_half_the_window(video):
    """Zeitlupe 2: doppelt so viele Fenster, je halb so lang – die Zeiten bleiben die des Videos; eigener Ordner."""
    seen = []
    fake = lambda b: (seen.append(b), np.full((len(b), 174), 1 / 174))[1]  # noqa: E731
    r = V.look(video, "kurz", 0.0, 4.0, fake, slow=2)
    assert len(r["t"]) == 32 and np.allclose(np.diff(r["t"]), V.ACTION_LOOKS["kurz"][1] / 2) and r["t"][-1] < 4
    move = lambda x: np.abs(np.diff(x.astype(float), axis=0)).mean()  # noqa: E731
    normal = next(V.windows(video, np.array([2.0]), 0.5))[0]
    slow = next(V.windows(video, np.array([2.0]), 0.25))[0]
    assert move(np.stack(slow)) < move(np.stack(normal))  # im selben Fenster bewegt sich weniger
    from vidlearn.understand.watch import slow_dir

    assert slow_dir(V.ACTION_DIR, 1) == V.ACTION_DIR and slow_dir(V.ACTION_DIR, 2) != V.ACTION_DIR


def test_verbs_group_classes_by_first_word():
    lab = ["Picking [something] up", "Putting [something] on a surface", "Putting [something] into [something]", "[Something] falling"]
    names, idx = V.verbs(lab)
    assert names == ["picking", "putting", "something"] and idx.tolist() == [0, 1, 1, 2]
    F = V.verb_features(np.array([[0.1, 0.3, 0.6, 0.0]]), lab)
    assert np.allclose(10 ** F[0] - 1e-3, [0.1, 0.9, 0.0])


def test_vote_mean_and_majority():
    P = [np.array([0.9, 0.4]), np.array([0.6, 0.4]), np.array([0.0, 0.9])]
    assert np.allclose(G.vote(P), [0.5, 1.7 / 3])
    assert np.allclose(G.vote(P, "mehrheit"), [2 / 3, 1 / 3])  # die Mehrheit überstimmt den einen Überzeugten


def test_rewinding_only_counts_where_the_agents_disagree():
    t = np.arange(0, 10, 0.1)
    a, b = np.zeros(100), np.zeros(100)
    b[40:50] = 1.0  # uneinig von 4 bis 5 s
    second = [np.full(100, 0.8), np.full(100, 0.8)]
    p = G.committee(t, [a, b], second, "gezielt")
    assert np.allclose(p[36:54], 0.8) and p[56:].max() == 0  # an der strittigen Stelle (und ihrem Rand) zählt der zweite Blick
    assert np.isclose((p == 0.8).mean(), 0.3)
    q = G.committee(t, [a, b], second, "zufall", key="x")
    assert np.isclose((np.isclose(q, 0.8)).mean(), 0.3) and not np.allclose(p, q)
    assert np.allclose(G.committee(t, [a, b]), (a + b) / 2)


def test_support_counts_agents_that_see_the_same_step():
    single = [[[1.0, 3.0]], [[1.4, 3.6], [6.0, 7.0]], [[1.0, 5.0]]]
    assert G.support([1.1, 3.1], single) == 2 and G.support([9.0, 9.5], single) == 0


def _clip(key, t, grasp, release):
    y = ((t >= grasp) & (t <= release)).astype(np.float32)
    n = len(t)
    feat = {"t": t, "H": np.ones((n, 4), np.float32), "C": np.tile(np.arange(1, 6, dtype=np.float32), (n, 1)), "O": np.zeros((n, 8, 16), np.float32),
            "ids": np.zeros((n, 8), int)}  # fmt: skip
    return dict(key=key, set="train", stem=key, feat=feat, emb=np.zeros((1, 384)), lab={"y_hold": y}, ann=[(grasp, release)])


def test_agents_share_no_input_except_the_cuts(monkeypatch):
    t = np.arange(0, 5, 0.1)
    c = _clip("a", t, 1.0, 3.0)
    look = {"t": np.arange(0, 5, 0.5), "p": np.linspace(0, 1, 10)}
    monkeypatch.setattr(G, "load_watch", lambda s, stem, folder: {"ganz": look, "nah": look, "fein": look})
    v = G.view(c, "qwen")
    assert v["feat"]["H"].shape == (50, 3) and (v["feat"]["ids"] == -1).all() and v["emb"] is None
    assert v["feat"]["C"][0].tolist() == [0, 2, 3, 4, 0]  # Handabstand und Zahl der Objekt-Spuren sind verborgen
    assert G.view(c, "qwen", close=True)["feat"]["H"].shape == (50, 4)
    assert G.view(c, "hand") is c and G.view(c, "hand+qwen")["feat"]["H"].shape == (50, 7)
    assert c["feat"]["H"].shape == (50, 4) and c["feat"]["C"][0, 0] == 1  # der Clip selbst bleibt unverändert


def test_committee_outvotes_a_wrong_agent(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "OUT", tmp_path)
    t = np.arange(0, 10, 0.1)
    clips = [_clip(f"c{i}", t, 2.0 + 0.2 * i, 5.0 + 0.2 * i) for i in range(6)]
    good = {c["key"]: np.where(c["lab"]["y_hold"] > 0, 0.9, 0.1) for c in clips}
    blind = {k: np.full(100, 0.45) for k in good}
    for name, p in (("hand", good), ("qwen", good), ("intern", blind)):
        part = [{"inner": {k: p[k] for k in list(p)[:4]}, "test": {k: p[k] for k in list(p)[4:]}}]
        pickle.dump(part, open(G.agent_file("fremd", name, False, 5, 0), "wb"))
    ep = dict.fromkeys(("hand", "qwen", "intern"), 5)
    alone = G.decide(clips, "fremd", 0, ["intern"], ep)
    all3 = G.decide(clips, "fremd", 0, ["hand", "qwen", "intern"], ep)
    assert not any(r["timing_ok"] for r in alone["rows"].values())
    assert all(r["timing_ok"] for r in all3["rows"].values()) and len(all3["rows"]) == 2


def test_committee_result_is_rebuilt_from_saved_predictions(tmp_path, monkeypatch):
    """Gremium aus gespeicherten Vorhersagen: Zwei Agenten sehen den Schritt, einer nicht → die Abstimmung findet ihn, und genau
    zwei Agenten stützen ihn."""
    monkeypatch.setattr(G, "OUT", tmp_path)
    t = np.arange(0, 20, 0.1)
    held = (t >= 5) & (t < 9)
    clips = []
    for k in "abcd":
        feat = {"t": t, "ids": np.full((len(t), 8), -1), "C": np.zeros((len(t), 5))}
        clips.append({"key": k, "set": "x", "stem": k, "feat": feat, "ann": [(5.0, 9.0)], "lab": {"y_hold": held.astype(int)}})
    p = {"hand": np.full(len(t), 0.1), "qwen": np.where(held, 0.95, 0.05), "intern": np.where(held, 0.9, 0.05)}
    for a, v in p.items():
        out = [{"inner": {k: v for k in "abc"}, "test": {"d": v}}]
        pickle.dump(out, open(G.agent_file("eigene", a, False, 5, 0), "wb"))
    ep = dict.fromkeys(p, 5)
    X = G.decide(clips, "eigene", 0, list(p), ep)
    (step,) = X["steps"]["d"]
    assert abs(step[0] - 5) < 0.5 and abs(step[1] - 9) < 0.5 and X["rows"]["d"] is not None
    single = [G.decide(clips, "eigene", 0, [a], ep)["steps"]["d"] for a in p]
    assert G.support(step, single) == 2
    assert G.frame_auc(clips, X["p"]) > 0.99


def test_two_video_models_are_separate_agents(monkeypatch):
    t = np.arange(0, 5, 0.1)
    c, grid = _clip("a", t, 1.0, 3.0), np.arange(0, 5, 0.5)
    lab = ["Holding [something]", "Putting [something] down"]
    P = {V.ACTION_DIR: [0.9, 0.1], V.MOTION_DIR: [0.2, 0.8]}
    monkeypatch.setattr(V, "class_names", lambda: lab)
    monkeypatch.setattr(V, "load_looks", lambda s, stem, folder=V.ACTION_DIR: {n: {"t": grid, "p": np.tile(P[folder], (10, 1))} for n in V.FIRST})
    one, two, both = (G.view(c, a)["feat"]["H"] for a in ("handlung", "bewegung", "handlung+bewegung"))
    assert one.shape == two.shape == (50, 4) and not np.allclose(one, two)
    assert np.allclose(both, np.concatenate([one, two], 1))


def test_internvideo2_sees_all_sixteen_frames_in_two_halves():
    torch = pytest.importorskip("torch")
    from vidlearn.understand import internvideo2 as I

    net = I.InternVideo2(dim=32, depth=1, heads=2, out=16, pool_heads=2).eval()
    assert net(torch.zeros(2, 3, I.FRAMES, I.SIDE, I.SIDE)).shape == (2, I.CLASSES)
    seen = []

    class Fake:
        def __call__(self, x):
            seen.append(x.shape)
            out = torch.zeros(len(x), I.CLASSES)
            out[:, 0] = 100.0 * (x.mean((1, 2, 3, 4)) > 0)  # helle Bilder → Klasse 0
            return out

    w = I.MotionWatcher.__new__(I.MotionWatcher)
    w.model, w.dev, w.dtype = Fake(), "cpu", torch.float32
    batch = np.zeros((1, 16, I.SIDE, I.SIDE, 3), np.uint8)
    batch[:, ::2] = 255  # nur die geraden Bilder sind hell
    p = w(batch)
    assert seen == [(1, 3, 8, I.SIDE, I.SIDE)] * 2 and np.isclose(p.sum(), 1, atol=1e-5)
    assert np.isclose(p[0, 0], (1 + 1 / I.CLASSES) / 2, atol=1e-3)
