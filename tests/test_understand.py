"""Gelerntes Verstehen (vidlearn/understand): Spuren, Dekodierung, Netz – ohne Modelle/Videos."""
import numpy as np
import pytest

from vidlearn.understand.decode import decode_steps, segments, viterbi_grid, viterbi_hold
from vidlearn.understand.tracklets import build_tracklets
from vidlearn.understand.train import choose_by_steps, choose_params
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


def test_viterbi_grid_equals_single_runs():
    rng = np.random.default_rng(3)
    p = np.clip(np.convolve(rng.random(300), np.ones(7) / 7, "same") * 1.8 - 0.4, 0, 1)
    sw = [0.0, 0.5, 2.0, 8.0]
    for s, row in zip(sw, viterbi_grid(p, sw)):
        assert (row == viterbi_hold(p, s)).all()


def test_values_are_chosen_by_steps_so_that_short_pauses_stay():
    """Schneller Clip: Ein Schritt ist immer falsch, der Clip also nie ganz richtig. Nach ganzen Clips gewählt überbrückt die
    Dekodierung seine kurzen Pausen; nach gefundenen Schritten bleiben sie. Der langsame Clip mit kurzem Zweifel bleibt heil."""
    t = np.arange(0, 30, 0.1)
    fast = [(1.0 + 3 * i, 3.2 + 3 * i) for i in range(9)]
    p = np.full(len(t), 0.05)
    for g, r in fast:
        p[(t >= g) & (t <= r)] = 0.95
    p[(t > 3.25) & (t < 3.95) | (t > 6.25) & (t < 6.95) | (t > 9.25) & (t < 9.95)] = 0.4  # Pause nur schwach zu sehen
    q = np.full(len(t), 0.05)
    q[(t >= 5) & (t <= 15)] = 0.95
    q[(t > 9) & (t < 9.3)] = 0.45
    ids = np.full((len(t), 1), -1)
    clips = [{"key": "schnell", "feat": {"t": t, "ids": ids}, "ann": [*fast, (28.5, 29.5)]}, {"key": "langsam", "feat": {"t": t, "ids": ids}, "ann": [(5.0, 15.0)]}]
    par = choose_by_steps(clips, {"schnell": p, "langsam": q})
    steps = lambda x: [(s["t_grasp"], s["t_release"]) for s in decode_steps(t, x, np.zeros((len(t), 1)), ids, par)]  # noqa: E731
    assert len(steps(p)) == 9 and len(steps(q)) == 1
    old = choose_params(clips, {"schnell": (p, np.zeros((len(t), 1))), "langsam": (q, np.zeros((len(t), 1)))})
    assert len(decode_steps(t, p, np.zeros((len(t), 1)), ids, old)) < 9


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


def test_all_net_sizes_run_on_longer_clips():
    torch = pytest.importorskip("torch")
    from vidlearn.understand.model import SIZES, make_net

    n_par = {}
    for size in SIZES:
        net = make_net(size, 10, 6).eval()
        m = torch.ones(1, 300, 4, dtype=torch.bool)
        lh, lo = net(torch.randn(1, 300, 10), torch.randn(1, 300, 4, 6), m)
        assert lh.shape == (1, 300) and lo.shape == (1, 300, 4) and torch.isfinite(lh).all()
        n_par[size] = sum(p.numel() for p in net.parameters())
    assert n_par["klein"] < n_par["standard"] < n_par["gross"] < n_par["sehr_gross"]


def test_open_steps_are_neither_missing_nor_extra():
    """Fehlende Zeit in der Annotation (weggeschnitten / nach dem Clip): Schritt darf erkannt sein, muss aber nicht."""
    from vidlearn.understand.train import score

    ann = [(None, 0.3), (2.0, 4.0), (8.0, None)]
    a = score(ann, [[2.1, 4.1]])
    b = score(ann, [[0.0, 0.4], [2.1, 4.1], [8.2, 9.9]])
    for s in (a, b):
        assert s["n"] == 1 and s["det"] == 1 and s["extra"] == 0 and s["count_ok"] and s["timing_ok"]
    c = score(ann, [[2.1, 4.1], [5.0, 6.0]])
    assert c["extra"] == 1 and not c["count_ok"]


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


def _second_clip(split: bool):
    """Clip mit einem echten Schritt 3,5–5,5 s; split: der erste Durchgang sieht in der Mitte eine Lücke."""
    feat = _reloc_feat(True)
    t = feat["t"]
    T, K = feat["ids"].shape
    feat |= dict(H=np.zeros((T, 4), np.float32), C=np.zeros((T, 2), np.float32), O=np.zeros((T, K, 3), np.float32))
    y = ((t >= 3.5) & (t < 5.5)).astype(np.float32)
    p = np.where(y > 0, 0.95, 0.03)
    if split:
        p[(t >= 4.2) & (t < 4.9)] = 0.05
    po = np.where(feat["ids"] >= 0, 0.8, 0.0)
    return dict(feat=feat, lab={"y_hold": y}, ann=[(3.5, 5.5)]), (np.stack([p, p]), np.stack([po, po]))


def test_second_look_checks_steps_and_gaps():
    from vidlearn.understand.refine import VERDICTS, check_features

    c, (ph, po) = _second_clip(split=False)
    par = {"switch": 1.0, "min_carry": 0.5, "min_gap": 0.3}
    f = c["feat"]
    X = check_features(f, decode_steps(f["t"], ph[0], po[0], f["ids"], par))
    mid = int(np.argmin(np.abs(f["t"] - 4.5)))
    assert X[mid, VERDICTS.index("ok")] == 1 and X[mid, len(VERDICTS)] > 0  # bleibend verschoben
    assert not X[f["t"] < 3.3].any()  # außerhalb der Schritte leer
    c, (ph, po) = _second_clip(split=True)
    steps = decode_steps(f["t"], ph[0], po[0], f["ids"], par)
    assert len(steps) == 2
    X = check_features(f, steps)
    assert X[mid, len(VERDICTS) + 1] == 1 and X[mid, -1] == 1  # Lücke; zusammengelegt wäre es eine bleibende Verschiebung


def test_refine_starts_as_first_pass_and_learns_to_close_gaps():
    pytest.importorskip("torch")
    from vidlearn.understand import refine

    par = {"switch": 1.0, "min_carry": 0.5, "min_gap": 0.3}
    data = [_second_clip(split=i % 2 == 0) for i in range(8)]
    X = [refine.second_inputs(c, pr, par) for c, pr in data]
    y = [c["lab"]["y_hold"] for c, _ in data]
    for v in refine.VARIANTS.values():
        m = [refine.train_refine(X, y, v, 0, 0, "cpu")]
        assert np.allclose(refine.predict_refine(m, X[0], "cpu"), data[0][1][0].mean(0), atol=1e-3)
    m = [refine.train_refine(X, y, refine.VARIANTS["voll"], 60, 0, "cpu")]
    t = data[0][0]["feat"]["t"]
    assert (refine.predict_refine(m, X[0], "cpu")[(t >= 4.2) & (t < 4.9)] > 0.5).all()


def test_uncertainty_flags_wrong_times():
    from vidlearn.understand.uncertainty import auc, clip_signals

    assert auc([3, 2, 1], [1, 0, 0]) == 1.0 and auc([1, 1], [1, 0]) == 0.5
    c, (ph, po) = _second_clip(split=False)
    t = c["feat"]["t"]
    par = {"switch": 1.0, "min_carry": 0.5, "min_gap": 0.3}
    good = clip_signals(c, (ph, po), par)
    assert not good["clip"]["bad"] and not good["miss"] and good["times"][1]["streuung"] < 0.1
    late = np.where((t >= 3.5) & (t < 8.5), 0.95, 0.03)  # ein Seed hält viel zu lange
    bad = clip_signals(c, (np.stack([ph[0], late]), po), {**par, "switch": 0.5})
    assert bad["times"][1]["uneinig"] > good["times"][1]["uneinig"] + 0.1
    assert bad["times"][1]["streuung"] > good["times"][1]["streuung"] + 1
