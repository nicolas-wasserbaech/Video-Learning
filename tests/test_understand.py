"""Gelerntes Verstehen (vidlearn/understand): Spuren, Dekodierung, Netz – ohne Modelle/Videos."""
import numpy as np
import pytest

from vidlearn.understand.decode import decode_steps, segments, viterbi_hold
from vidlearn.understand.tracklets import build_tracklets
from vidlearn.video.object_states import N_HIST, FrameDetections


def _dets(t, boxes_per_frame):
    fr, box, cen, sc, lab = [], [], [], [], []
    for i, bs in enumerate(boxes_per_frame):
        for b, l in bs:
            fr.append(i); box.append(b); cen.append([b[0] + b[2] / 2, b[1] + b[3] / 2]); sc.append(0.5); lab.append(l)  # fmt: skip
    n = len(fr)
    return FrameDetections(t, np.array(fr), np.array(box, float), np.array(cen, float), np.array(sc), np.array(lab),
                           np.zeros((n, N_HIST), np.float32), {})  # fmt: skip


def test_tracklets_follow_moving_box_and_split_at_cut_and_long_gap():
    t = np.arange(90) / 30
    frames = []
    for i in range(90):
        bs = [([100 + 2 * i, 100, 50, 50], 0), ([600, 300, 60, 60], 1)]  # bewegt sich / ruht
        if 30 <= i < 70:
            bs = bs[1:]  # bewegte Box 1,3 s unerkannt (> GAP_MAX) → zwei Spuren
        frames.append(bs)
    T = build_tracklets(t, _dets(t, frames), [(0, 45), (45, 90)], hand_size=50.0)
    rest = [x for x in T if x.label == 1]
    assert len(rest) == 2 and {x.shot for x in rest} == {0, 1}  # an der Einstellungsgrenze getrennt
    moving = [x for x in T if x.label == 0]
    assert len(moving) == 2  # vor der Lücke / danach
    assert moving[0].frames[-1] == 29 and moving[1].frames[0] == 70


def test_tracklets_drop_oversized_boxes():
    t = np.arange(30) / 30
    T = build_tracklets(t, _dets(t, [[([0, 0, 900, 900], 0)]] * 30), [(0, 30)], hand_size=50.0)
    assert T == []


def test_viterbi_suppresses_short_blips_and_keeps_long_carry():
    p = np.full(100, 0.1)
    p[20:60] = 0.9
    p[40:42] = 0.3  # kurzer Einbruch mitten im Tragen
    p[80:81] = 0.8  # einzelnes Flackern
    s = viterbi_hold(p, switch=4.0)
    assert s[20:60].all() and not s[61:].any()


def test_decode_steps_picks_source_and_target_tracks():
    t = np.arange(100) / 10
    p = np.where((t >= 3) & (t < 6), 0.9, 0.05)
    ids = np.full((100, 2), -1)
    po = np.zeros((100, 2))
    ids[:40, 0] = 7; po[20:35, 0] = 0.9  # Ausgangsspur vor dem Greifen  # fmt: skip
    ids[55:, 1] = 9; po[60:75, 1] = 0.9  # Zielspur nach dem Ablegen  # fmt: skip
    ids[:, 1][ids[:, 1] < 0] = 3
    st = decode_steps(t, p, po, ids, {"switch": 4.0, "min_carry": 1.0, "min_gap": 0.3})
    assert len(st) == 1
    assert abs(st[0]["t_grasp"] - 3.0) < 0.15 and abs(st[0]["t_release"] - 5.9) < 0.15
    assert st[0]["src"] == 7 and st[0]["dst"] == 9


def test_segments_merge_gaps_and_drop_short():
    t = np.arange(50) / 10
    s = np.zeros(50, int)
    s[5:20] = 1; s[22:30] = 1; s[40:43] = 1  # fmt: skip
    assert segments(t, s, min_carry=0.5, min_gap=0.3) == [[0.5, 2.9]]


def test_understand_net_shapes():
    torch = pytest.importorskip("torch")
    from vidlearn.understand.model import UnderstandNet

    net = UnderstandNet(10, 6)
    h = torch.randn(2, 50, 10)
    o = torch.randn(2, 50, 4, 6)
    m = torch.zeros(2, 50, 4, dtype=torch.bool)
    m[:, :, :2] = True
    lh, lo = net(h, o, m)
    assert lh.shape == (2, 50) and lo.shape == (2, 50, 4)
    assert torch.isfinite(lh).all() and torch.isfinite(lo).all()


def _reloc_feat(moved: bool, cut: float | None = None):
    """10-Hz-Raster, 10 s; Spur 0 ruht bei x=100 bis 3 s, Spur 1 ab 6 s bei x=400 (verschoben) bzw. wieder bei 100."""
    from vidlearn.understand.tracklets import Tracklet

    t = np.arange(0, 10, 0.1)
    frames = np.arange(len(t)) * 3  # 30 Bilder/s
    shot = np.zeros(len(t), int) if cut is None else (t >= cut).astype(int)
    f0 = frames[t <= 3.0]
    f1 = frames[t >= 6.0]
    x1 = 400.0 if moved else 100.0
    tr0 = Tracklet(0, f0, np.tile([100.0, 100, 50, 50], (len(f0), 1)), np.full(len(f0), 0.5), np.zeros(len(f0), int))
    tr1 = Tracklet(0, f1, np.tile([x1, 100, 50, 50], (len(f1), 1)), np.full(len(f1), 0.5), np.zeros(len(f1), int))
    ids = np.full((len(t), 8), -1)
    ids[t <= 3.0, 0] = 0
    ids[t >= 6.0, 0] = 1
    return dict(t=t, frames=frames, shot=shot, ids=ids, tracks=[tr0, tr1])


def test_relocation_filter_keeps_only_lasting_moves():
    from vidlearn.understand.selfsup import relocation

    step = {"t_grasp": 3.5, "t_release": 5.5, "src": 0, "dst": 1}
    assert relocation(_reloc_feat(True), step) == (True, "ok")
    assert relocation(_reloc_feat(False), step)[1] == "nicht verschoben"
    assert relocation(_reloc_feat(True, cut=4.5), step)[1] == "Schnitt im Schritt"
    assert relocation(_reloc_feat(True), {**step, "src": -1})[1] == "keine Spur"


def test_pseudo_labels_positive_inside_kept_step_negative_only_far_from_steps():
    from vidlearn.understand.selfsup import EDGE, NEG_PAD, pseudo_labels

    feat = _reloc_feat(True)
    t = feat["t"]
    p = np.where((t > 3.5) & (t < 5.5), 0.9, 0.05)
    step = {"t_grasp": 3.5, "t_release": 5.5, "src": 0, "dst": 1}
    lab, why = pseudo_labels(feat, [step], p)
    assert why == ["ok"] and lab["steps"] == [(3.5, 5.5, 0, 1)]
    yh = lab["y_hold"]
    assert (yh[(t >= 3.5 + EDGE + 0.05) & (t < 5.5 - EDGE - 0.05)] == 1).all()
    assert (yh[(t > 3.5 - NEG_PAD) & (t < 3.5 + EDGE)] == -1).all()  # Rand und Umgebung unbekannt
    assert (yh[t < 3.5 - NEG_PAD - 0.05] == 0).all()
    assert lab["y_obj"][int(np.argmin(np.abs(t - 3.0))), 0] == 1  # Ausgangsspur kurz vor dem Greifen
    # verworfener Schritt: keine Positive, Umgebung bleibt unbekannt
    lab2, why2 = pseudo_labels(_reloc_feat(False), [step], p)
    assert why2 == ["nicht verschoben"] and not (lab2["y_hold"] == 1).any()
    assert (lab2["y_hold"][(t > 3.0) & (t < 6.0)] == -1).all()
