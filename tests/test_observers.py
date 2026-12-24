"""Mehrere Beobachter (vidlearn/understand/{watch,inputs,committee}): ohne Modelle, der Zuschauer ist nachgestellt."""
import numpy as np
import pytest

from vidlearn.understand import committee as C
from vidlearn.understand import inputs as I
from vidlearn.understand import watch as W


@pytest.fixture
def video(tmp_path):
    """4 s, 10 Bilder/s, 64×48: ein heller Block (rechts unten) ist von 1 bis 3 s zu sehen und wandert."""
    cv2 = pytest.importorskip("cv2")
    p = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (128, 96))
    for i in range(40):
        im = np.full((96, 128, 3), 30, np.uint8)
        if 10 <= i < 30:
            im[50:80, 60 + i : 90 + i] = 220
        w.write(im)
    w.release()
    return p


def _fake(batch, question, answers):
    """"Hält" = mittleres Bild enthält hellen Block; bei drei Antworten Greifen = Block taucht auf."""
    b = np.array([[im.max() > 150 for im in ims] for ims in batch], float)
    if len(answers) == 2:
        return np.stack([b[:, 1], 1 - b[:, 1]], 1)
    up, dn = np.maximum(b[:, 2] - b[:, 0], 0), np.maximum(b[:, 0] - b[:, 2], 0)
    return np.stack([up, dn, 1 - up - dn], 1)


def test_watcher_looks_sample_the_video_on_their_own_grid(video):
    a = W.look(video, "ganz", 0.0, 4.0, _fake)
    assert np.allclose(a["t"], np.arange(0, 4, 0.5)) and a["p"].shape == (8,)
    assert np.array_equal(a["p"] > 0.5, (a["t"] >= 1.0) & (a["t"] < 3.0))
    e = W.look(video, "ereignis", 0.0, 4.0, _fake)
    assert e["p"].shape == (20, 2)
    assert abs(e["t"][e["p"][:, 0] > 0.5].mean() - 1.0) < 0.3 and abs(e["t"][e["p"][:, 1] > 0.5].mean() - 3.0) < 0.3
    some = W.look(video, "fein", 0.0, 4.0, _fake, times=np.array([0.2, 2.0]))  # nur bestimmte Stellen
    assert some["p"].tolist() == [0.0, 1.0]


def test_triples_outside_the_video_repeat_the_edge(video):
    T = list(W.triples(video, [0.0, 3.9, 8.0], 0.5))
    assert len(T) == 3 and all(len(x) == 3 for x in T)
    assert T[0][0].shape == (96, 128, 3)


def test_motion_crop_finds_the_moving_part():
    ims = [np.zeros((200, 300, 3), np.uint8) for _ in range(3)]
    for k, im in enumerate(ims):
        im[140:180, 220 + 10 * k : 260 + 10 * k] = 255
    out = W.motion_crop(ims)
    assert out[0].shape[0] < 200 and out[0].shape[1] < 300 and out[1].max() == 255
    assert W.motion_crop([ims[0]] * 3)[0].shape == ims[0].shape  # nichts bewegt sich: ganzes Bild


def test_looks_are_cached_per_clip(tmp_path):
    t = np.arange(4) / 2
    W.save_look("yt", "a", "ganz", {"t": t, "p": t}, tmp_path)
    W.save_look("yt", "a", "ereignis", {"t": t, "p": np.zeros((4, 2))}, tmp_path)
    d = W.load_watch("yt", "a", tmp_path)
    assert set(d) == {"ganz", "ereignis"} and d["ereignis"]["p"].shape == (4, 2)
    assert W.load_watch("yt", "b", tmp_path) is None


def _looks(t):
    hold = ((t >= 3) & (t < 6)).astype(float)
    return {"ganz": {"t": t, "p": hold}, "nah": {"t": t, "p": hold}, "fein": {"t": t, "p": hold},
            "ereignis": {"t": t, "p": np.stack([hold, 1 - hold], 1)}}  # fmt: skip


def test_rewinding_goes_where_the_observers_disagree():
    t = np.arange(100) / 10
    looks = _looks(t)
    rule = I.hold_state([(3.0, 6.0), (8.0, 9.0)], t)  # die Regeln sehen einen zweiten Schritt, der Zuschauer nicht
    m = I.rewind_mask(t, looks, rule, "gezielt", "k")
    assert m.sum() == 30 and m[(t >= 8) & (t <= 9)].all()
    z = I.rewind_mask(t, looks, rule, "zufall", "k")
    assert z.sum() == m.sum() and not np.array_equal(z, m)  # Gegenprobe: gleich viel, woanders
    assert np.array_equal(z, I.rewind_mask(t, looks, rule, "zufall", "k"))
    assert I.rewind_mask(t, looks, rule, "alles").all()


def test_input_variants_share_nothing_or_everything_with_the_hand_features():
    t = np.arange(100) / 10
    c = dict(key="a:b", set="a", stem="b", emb=np.zeros((2, 4)), feat=dict(t=t, H=np.ones((100, 3), np.float32), ids=np.zeros((100, 2), int)))
    assert I.with_inputs(c, "hand") is c
    plus, only = (I.with_inputs(c, v, [(3.0, 6.0)], _looks(t)) for v in ("plus", "nur"))
    assert plus["feat"]["H"].shape == (100, 7) and (plus["feat"]["ids"] == 0).all() and plus["emb"] is not None
    assert only["feat"]["H"].shape == (100, 4) and (only["feat"]["ids"] == -1).all() and only["emb"] is None
    part = I.with_inputs(c, "plus_gezielt", [(3.0, 6.0), (8.0, 9.0)], _looks(t))["feat"]["H"]
    assert part.shape == (100, 9) and np.isnan(part[part[:, -1] == 0, -2]).all() and np.isfinite(part[part[:, -1] == 1]).all()
    assert c["feat"]["H"].shape == (100, 3)  # Ausgangsclip unverändert
    with pytest.raises(SystemExit):
        I.with_inputs(c, "plus_dicht", None, {k: v for k, v in _looks(t).items() if k != "fein"})


def test_agreement_labels_need_the_independent_watcher():
    q = np.array([0.9, 0.9, 0.9, 0.5, 0.1, 0.1, 0.9])
    others = [np.array([1, 1, 1, 1, 0, 1, 0.0]), np.array([1, 1, 0, 1, 0, 0, 0.0]), np.array([0.9, 0.1, 0.1, 0.9, 0.1, 0.1, 0.2])]
    assert C.agree_labels(q, others, "mehrheit").tolist() == [1, 1, -1, -1, 0, -1, -1]
    assert C.agree_labels(q, others, "alle").tolist() == [1, -1, -1, -1, 0, -1, -1]


def test_clip_is_understood_only_if_every_step_is_confirmed_and_none_is_missing():
    a, b = [1.0, 3.0], [5.0, 8.0]
    ok = C.clip_status([a, b], {"tracker": [a], "hand": [], "zuschauer": [[1.5, 3.5], [5.2, 7.5]]}, 1, ("zuschauer",))
    assert ok["verstanden"] and ok["schritte"][0]["bestaetigt"] == ["tracker", "zuschauer"]
    alone = C.clip_status([a, b], {"tracker": [a, b], "hand": [], "zuschauer": [a]}, 1, ("zuschauer",))
    assert [s["sicher"] for s in alone["schritte"]] == [True, False] and not alone["verstanden"]
    missing = C.clip_status([a], {"tracker": [a, b], "hand": [b], "zuschauer": [a]}, 1)
    assert not missing["verstanden"] and missing["uebersehen"] == [b]
    assert not C.clip_status([], {"zuschauer": []}, 0)["verstanden"]  # nichts gesehen heißt nicht verstanden
    assert not C.clip_status([[1.0, np.nan]], {"zuschauer": [a]}, 1)["verstanden"]


def test_unchecked_clips_count_as_not_understood():
    st = {"clips": {"Video_1": {"verstanden": True}, "Video_2": {"verstanden": False}}}
    assert C.understood(st, "Video_1") and not C.understood(st, "Video_2") and not C.understood(st, "neu") and not C.understood(None, "Video_1")


def test_robot_learns_only_from_confirmed_steps():
    from vidlearn.learn.datagen import understood_only

    sure = lambda *x: {"schritte": [{"sicher": v} for v in x]}  # noqa: E731
    cert = {"A": sure(True), "B": sure(False), "C": sure(True, False, True)}
    keep, unsure, notes = understood_only([(n, n) for n in "ABCD"], cert)
    assert [n for n, _ in keep] == ["A", "C"] and unsure == {"C#2"}
    assert len(notes) == 3 and "kein Urteil" in notes[-1]  # B unsicher, C#2 unsicher, D nie geprüft
