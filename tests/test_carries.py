"""Greifzentrierte Objektverfolgung (vidlearn/video/carries.py): Tragephasen, gemeinsame Zuordnung, Ausgabe."""

import socket

import numpy as np
import pytest

from vidlearn.video import carries as C
from vidlearn.video.carries import Carry, link_carries, object_results
from vidlearn.video.segment import segmenter_available
from vidlearn.video.synthetic import make_synthetic_track


def _carry(shot, tg, tr, before, after, size=50.0, hand=0):
    ts = np.linspace(tg if tg is not None else 0.0, tr if tr is not None else 10.0, 20)
    b0 = np.asarray(before if before is not None else after, float)
    b1 = np.asarray(after if after is not None else before, float)
    boxes = np.array([b0 + (b1 - b0) * k / 19 for k in range(20)])
    return Carry(shot, tg, tr, tg, tr, None if before is None else np.asarray(before, float),
                 None if after is None else np.asarray(after, float), size, 3.0, 1.0, ts, boxes, hand=hand)  # fmt: skip


def test_link_same_camera_by_position():
    """Gleiche Kamera: Wer dort aufnimmt, wo zuletzt etwas abgelegt wurde, nimmt dasselbe Objekt."""
    a = _carry(0, 1.0, 2.0, [100, 100, 50, 50], [300, 100, 50, 50])
    b = _carry(0, 3.0, 4.0, [600, 400, 50, 50], [700, 400, 50, 50])
    c = _carry(0, 5.0, 6.0, [302, 98, 50, 50], [500, 300, 50, 50])  # nimmt a wieder auf
    assert link_carries([a, b, c], groups=[0]) == [0, 1, 0]


def test_link_continuation_in_hand_across_cut():
    a = _carry(0, 1.0, None, [100, 100, 50, 50], None)  # Einstellung endet mit dem Objekt in der Hand
    b = _carry(1, None, 6.0, None, [400, 300, 60, 60])  # nächste Einstellung beginnt damit
    c = _carry(1, 7.0, 8.0, [100, 500, 60, 60], [200, 500, 60, 60])
    assert link_carries([a, b, c], groups=[0, 1]) == [0, 0, 1]


def test_link_other_camera_by_appearance():
    """Andere Kamera: Ort nicht vergleichbar – das Aussehen entscheidet."""
    a = _carry(0, 1.0, 2.0, [100, 100, 50, 50], [300, 100, 50, 50])
    b = _carry(1, 3.0, 4.0, [600, 400, 50, 50], [700, 400, 50, 50])
    e_obj, e_other = np.eye(4)[0], np.eye(4)[1]
    same = link_carries([a, b], groups=[0, 1], emb_before=[None, e_obj], emb_after=[e_obj, None])
    diff = link_carries([a, b], groups=[0, 1], emb_before=[None, e_other], emb_after=[e_obj, None])
    assert same == [0, 0]
    assert diff == [0, 1]


def test_object_results_states_and_steps():
    from vidlearn.video.hands import HandTrack
    from vidlearn.video.object_states import combine_objects, object_steps

    n = 300
    t = np.arange(n) / 30.0
    hand = HandTrack(t, np.arange(n), np.ones(n, bool), np.zeros((n, 21, 3)), np.zeros((n, 21, 3)), np.ones(n), 1280,
                     720, 30.0, {})  # fmt: skip
    a = _carry(0, 1.0, 3.0, [100, 100, 50, 50], [300, 100, 50, 50])
    b = _carry(0, 4.0, 6.0, [600, 400, 50, 50], [310, 50, 50, 50])  # auf a gestellt (darüber, gleiche Spalte)
    res = object_results([a, b], [0, 1], hand, [(0, n)], [0])
    assert len(res) == 2
    st0 = res[0].track.state
    assert st0[int(0.5 * 30)] >= 0 and st0[int(2.0 * 30)] == -1 and st0[int(4.0 * 30)] >= 0
    assert [e[0] for e in res[1].events] == ["greifen", "loslassen"]
    steps = object_steps(res)
    assert [s["obj"] for s in steps] == [0, 1]
    assert abs(steps[1]["t_release"] - 6.0) < 1e-6
    obj = combine_objects(res, [0, 1], [["cube"], ["cylinder"]])
    assert obj.obj_state.shape == (n, 2) and len(obj.meta["steps"]) == 2


def test_hand_at_objects_follows_hand_at_mask_and_bridges_with_mask():
    """Während des Tragens zählt die Hand an der Objektmaske; ist keine zu sehen, wird die letzte Hand an der Maske
    mit der Maske mitverschoben (TT1: die greifende Hand verschwand oben aus dem Bild)."""
    from vidlearn.video.hands import HandTrack

    n, W, H = 90, 1000, 1000
    t = np.arange(n) / 30.0
    main = np.zeros((n, 21, 3))
    alt = np.zeros((n, 21, 3))
    main[:, :, :2] = 0.8  # ruhende Hand rechts unten
    alt[:, :, :2] = 0.1 + (np.arange(n) / n * 0.5)[:, None, None]  # greifende Hand wandert mit dem Objekt
    alt_valid = np.ones(n, bool)
    alt_valid[45:] = False  # ab hier nicht mehr erkannt
    hand = HandTrack(t, np.arange(n), np.ones(n, bool), main, np.zeros((n, 21, 3)), np.ones(n), W, H, 30.0, {},
                     alt_valid, alt, np.zeros((n, 21, 3)), np.ones(n))  # fmt: skip
    centers = (0.1 + np.arange(n) / n * 0.5) * 1000
    boxes = np.column_stack([centers - 20, centers - 20, np.full(n, 40), np.full(n, 40)])
    c = Carry(0, 0.0, t[-1], 0.0, t[-1], boxes[0], boxes[-1], 40.0, 5.0, 1.0, t.copy(), boxes, hand=1)
    out, choice = C.hand_at_objects(hand, [c], [(0, n)])
    assert choice == ["andere"]
    assert out.valid[60]  # mit der Maske überbrückt
    expect = (centers[60] - centers[44]) / 1000
    assert abs(out.image_lm[60, 0, 0] - (alt[44, 0, 0] + expect)) < 1e-6  # Hand mit dem Objekt verschoben
    assert out.meta["synthetic_from_object"] > 0


class _FakeSegmenter:
    """Ersatz für SAM 2: Maske = wahre Objektbox des Bildes (Bildnummer im Pixelwert kodiert); liegt die Markierung
    nicht auf dem Objekt, kommt eine tischgroße Maske (wird verworfen)."""

    def __init__(self, boxes, scale):
        self.boxes, self.s = boxes, scale

    def stream(self, frames, points, labels, box=None):
        for k, img in enumerate(frames):
            idx = int(img[0, 0, 0]) + 256 * int(img[0, 0, 1])
            m = np.zeros(img.shape[:2], bool)
            x, y, w, h = self.boxes[idx] * self.s
            if k == 0:
                px, py = points[0]
                inside = x - 2 <= px <= x + w + 2 and y - 2 <= py <= y + h + 2
                if box is not None:
                    bx0, by0, bx1, by1 = box
                    inside |= bx0 <= x + w / 2 <= bx1 and by0 <= y + h / 2 <= by1
                if not inside:
                    m[:] = True  # Tisch
                    yield m, 5.0
                    return
            m[int(y) : int(y + h), int(x) : int(x + w)] = True
            yield m, 5.0


def test_find_carries_synthetic_pick_and_place(monkeypatch):
    track, truth = make_synthetic_track()
    W, H = track.width, track.height

    def frames_with_index(video, frame_indices):
        for i in frame_indices:
            img = np.zeros((H, W, 3), np.uint8)
            img[..., 0], img[..., 1] = i % 256, i // 256
            yield img

    monkeypatch.setattr(C, "_read_frames", frames_with_index)
    seg = _FakeSegmenter(truth["object_track"].boxes, min(1.0, 960 / W))
    cs = C.find_carries("egal.mp4", track, [(0, len(track))], seg=seg, verbose=False)
    assert len(cs) == 1
    c = cs[0]
    assert abs(c.t_grasp - truth["t_grasp"]) < 0.6, c.t_grasp
    assert c.t_release is not None and abs(c.t_release - truth["t_release"]) < 0.9, c.t_release
    assert c.displacement > 1.0


@pytest.mark.skipif(not segmenter_available(), reason="SAM 2 nicht installiert (scripts/setup_assets.py)")
def test_segmenter_runs_offline(monkeypatch):
    """SAM 2 läuft ohne Netz (Gewichte lokal, HF offline)."""
    from vidlearn.video.segment import VideoSegmenter

    def no_net(*a, **k):
        raise RuntimeError("Netzzugriff verboten")

    monkeypatch.setattr(socket, "create_connection", no_net)
    monkeypatch.setattr(socket.socket, "connect", no_net)
    seg = VideoSegmenter(device="cpu")
    img = np.full((240, 320, 3), 200, np.uint8)
    img[80:160, 120:200] = (30, 120, 30)  # grünes Quadrat
    frames = [img, img.copy()]
    out = list(seg.stream(frames, [(160, 120)], [1]))
    seg.close()
    m = out[0][0]
    assert m[120, 160] and not m[10, 10]
