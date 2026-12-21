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


def test_link_ignores_view_that_contradicts_the_object():
    """Passt die Ansicht nach dem Ablegen nicht zur eigenen Ansicht vor dem Greifen (T22: unbrauchbare Maske in der
    Nahaufnahme), wird das Objekt über die Ansicht davor wiedererkannt."""
    a = _carry(0, 1.0, 2.0, [100, 100, 50, 50], [300, 100, 50, 50])
    b = _carry(1, 3.0, 4.0, [600, 400, 50, 50], [700, 400, 50, 50])
    e_obj, e_junk = np.eye(4)[0], np.eye(4)[1]
    assert link_carries([a, b], groups=[0, 1], emb_before=[e_obj, e_obj], emb_after=[e_junk, None]) == [0, 0]
    assert link_carries([a, b], groups=[0, 1], emb_before=[e_obj, e_junk], emb_after=[e_obj, None]) == [0, 1]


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


def _replayed_track(delay_s: float | None):
    """Synthetisches Pick-and-Place mit Schnitt bei 85 % des Clips (nach dem Ablegen); mit delay_s wiederholt die zweite Einstellung die
    letzten delay_s Sekunden vor dem Schnitt (zeitverzögerter Schnitt), sonst geht sie zeitlich durch."""
    from vidlearn.video.hands import HandTrack

    tr, truth = make_synthetic_track()
    n = len(tr)
    cut = int(0.85 * n)
    if delay_s is None:
        idx = np.arange(n)
    else:
        k = int(round(delay_s * tr.fps))
        idx = np.concatenate([np.arange(cut), np.arange(cut - k, n)])  # Wiederholung, danach weiter
    m = len(idx)
    t = np.arange(m) / tr.fps
    h = HandTrack(t, np.arange(m), tr.valid[idx], tr.image_lm[idx], tr.world_lm[idx], tr.score[idx], tr.width, tr.height,
                  tr.fps, {})  # fmt: skip
    return h, [(0, cut), (cut, m)], truth, cut


def test_replay_detected_after_delayed_cut():
    """TT2-Muster: vor dem Schnitt abgelegt und zur Ruhe gekommen, nach dem Schnitt dasselbe Objekt wieder in der Hand
    und erneut zur Ruhe – mit gleicher Handbewegung: Wiederholung von d Sekunden, die Einstellung wird geteilt."""
    from vidlearn.video.replay import detect_replays, split_for_replays

    h, ranges, truth, cut = _replayed_track(delay_s=None)
    t_cut = float(h.t[cut])
    tr = truth["t_release"]
    assert tr < t_cut  # (Ablegen liegt vor dem Schnitt)
    d = t_cut - truth["t_grasp"] + 0.5  # Wiederholung beginnt kurz vor dem Greifen
    h, ranges, _, cut = _replayed_track(delay_s=d)
    a = _carry(0, truth["t_grasp"], tr, [100, 100, 50, 50], [300, 100, 50, 50])
    a.t_stop = tr - 0.3
    b = _carry(1, None, tr + d, None, [320, 110, 50, 50])
    b.t_stop = tr - 0.3 + d
    reps = detect_replays(h, ranges, [a, b], [0, 0])
    assert len(reps) == 1 and abs(reps[0].delay - d) < 0.3, reps
    r2, g2, skip = split_for_replays(ranges, [0, 1], h.t, reps)
    assert len(r2) == 3 and skip == {1} and g2 == [0, 1, 1]
    assert abs(h.t[r2[1][1]] - (t_cut + reps[0].delay)) < 0.05
    # Gegenprobe: gleiche Ereignisse, aber die Einstellung danach zeigt andere Bewegung (kein zeitverzögerter Schnitt)
    h2, ranges2, _, _ = _replayed_track(delay_s=None)
    assert detect_replays(h2, ranges2, [a, b], [0, 0]) == []
    # anderes Objekt nach dem Schnitt: keine Wiederholung
    assert detect_replays(h, ranges, [a, b], [0, 1]) == []


def test_finger_mask_lies_in_hand():
    """Eine Maske, die nur einen Finger bedeckt, liegt ganz in der Hülle der Hand (TT6: "gehaltene" Maske war der
    Zeigefinger) – ein Objekt neben der Hand nicht."""
    from vidlearn.video.carries import _mask_in_hand

    pts = np.array([[200 + 10 * (k % 5), 200 + 12 * (k // 5), 0] for k in range(21)], float)  # Hand ≈ 40 × 48 px
    finger = np.zeros((400, 400), bool)
    finger[210:235, 215:225] = True
    obj = np.zeros((400, 400), bool)
    obj[300:350, 300:350] = True
    assert _mask_in_hand(finger, pts, 1.0, 4.0) > 0.9
    assert _mask_in_hand(obj, pts, 1.0, 4.0) < 0.05


def test_held_object_moves_with_hand():
    """Ein schon gehaltenes Objekt (Einstellungsbeginn) bewegt sich mit dem Handteller. Ein Hintergrundobjekt, das der
    Arm nur freigibt (T21), und eine Maske, die ohne die Hand wandert (TT4), sind keine Tragephasen."""
    from vidlearn.video.carries import _held_problem

    n, hs = 30, 100.0
    palm = np.column_stack([np.linspace(500, 900, n), np.full(n, 400.0)])
    valid = np.ones(n, bool)
    held = palm + [0.0, 60.0] + np.random.default_rng(0).normal(0, 5, (n, 2))  # unter dem Handteller, wandert mit
    assert _held_problem(held, valid, palm, n, hs) is None
    background = np.column_stack([np.linspace(950, 980, n), np.full(n, 150.0)])  # bleibt fast stehen
    assert "nicht mit der Hand" in _held_problem(background, valid, palm, n, hs)
    still = np.tile([600.0, 400.0], (n, 1))  # Hand steht, Maske wandert um 1,6 Handgrößen
    drifting = np.column_stack([np.linspace(700, 860, n), np.full(n, 500.0)])
    assert "ohne die Hand" in _held_problem(drifting, valid, still, n, hs)
    lost = np.full((n, 2), np.nan)  # Hand nicht zu sehen: nicht prüfbar
    assert _held_problem(background, valid, lost, n, hs) is None


def test_hand_scale_not_below_robust_size_over_foreshortening():
    """Bewegungsschwellen: altes Handmaß, aber nicht kleiner als robuste Größe / FORESHORTEN_MAX – eine Hand, die zur
    Kamera zeigt (TT8), wirkt sonst in jeder Bewegung zu schnell."""
    from vidlearn.video.carries import FORESHORTEN_MAX, _shot_hand_scale, _shot_hand_size

    n = 10
    pts = np.zeros((n, 21, 3))
    world = np.zeros((n, 21, 3))
    wrist, index_mcp, middle_mcp, pinky_mcp = 0, 5, 9, 17
    pts[:, middle_mcp, 1] = -40.0  # Längsstrecke im Bild verkürzt: 40 px
    pts[:, index_mcp, 0], pts[:, pinky_mcp, 0] = -80.0, 80.0  # Handbreite 160 px
    world[:, middle_mcp, 1] = -0.09
    world[:, index_mcp, 0], world[:, pinky_mcp, 0] = -0.04, 0.04  # metrisch: Länge / Breite = 1,125
    valid = np.ones(n, bool)
    assert _shot_hand_size(pts, valid) == pytest.approx(40.0)
    assert _shot_hand_scale(pts, valid, world) == pytest.approx(160 * 1.125 / FORESHORTEN_MAX)
    pts[:, middle_mcp, 1] = -170.0  # nicht verkürzt: altes Maß bleibt
    assert _shot_hand_scale(pts, valid, world) == pytest.approx(170.0)


def test_no_held_candidate_after_skipped_replay(monkeypatch):
    """Nach einer übersprungenen Wiederholung ist der Einstellungsbeginn kein Kamerawechsel: Die Hand hält dort, was sie
    am Schnitt hielt. War dort nichts offen, wird kein 'gehaltenes' Objekt gesucht (TT2: Fingermaske bis Videoende);
    an einem echten Schnitt schon."""
    track, _ = make_synthetic_track()
    n = len(track)
    ranges = [(0, int(0.5 * n)), (int(0.5 * n), int(0.6 * n)), (int(0.6 * n), n)]
    seen = []

    def record(video, hands, views, seg, cand, a, b, *args, **kw):
        seen.append((a, cand.held))
        return None

    monkeypatch.setattr(C, "follow_candidate", record)
    monkeypatch.setattr(C, "place_candidates", lambda *a, **k: [])
    held_at = lambda: {a for a, held in seen if held}  # noqa: E731
    C.find_carries("egal.mp4", track, ranges, seg=object(), verbose=False)
    assert ranges[2][0] in held_at()  # echter Schnitt: nachsehen, ob die Hand etwas mitbringt
    seen.clear()
    C.find_carries("egal.mp4", track, ranges, seg=object(), verbose=False, ignore={1})
    assert ranges[2][0] not in held_at()


def test_object_continuation_across_cut_when_hand_is_not_detected(monkeypatch):
    """Option zustandswechsel: Trägt die Hand das Objekt über einen Schnitt und ist danach nicht erkannt (nur Finger am
    Bildrand – TT6, TT15), wird das Objekt über die Objekterkennung weiterverfolgt und erst beim Abstellen
    losgelassen; ohne Option gilt es als am Schnitt abgelegt."""
    from vidlearn.video.object_states import FrameDetections

    track, truth = make_synthetic_track()
    W, H = track.width, track.height
    n = len(track)
    t = track.t
    cut = int(np.searchsorted(t, 3.0))  # mitten im Tragen (greifen 2,0 s, ablegen 5,2 s)
    back = int(np.searchsorted(t, 5.05))  # Hand erst > 2 s nach dem Schnitt wieder erkannt
    track.valid[cut:back] = False
    ranges = [(0, cut), (cut, n)]
    boxes = truth["object_track"].boxes
    dets = FrameDetections(t, np.arange(n), boxes.astype(float), boxes[:, :2] + boxes[:, 2:] / 2, np.full(n, 0.9),
                           np.zeros(n, int), np.zeros((n, 4)), {"prompts": ["cube"], "groups": [["cube"]]})  # fmt: skip

    def frames_with_index(video, frame_indices):
        for i in frame_indices:
            img = np.zeros((H, W, 3), np.uint8)
            img[..., 0], img[..., 1] = i % 256, i // 256
            yield img

    monkeypatch.setattr(C, "_read_frames", frames_with_index)
    seg = _FakeSegmenter(boxes, min(1.0, 960 / W))
    old = C.find_carries("egal.mp4", track, ranges, seg=seg, verbose=False, dets=dets)
    assert [abs(r - t[cut]) < 1e-6 for _, r, _ in C.steps_of(old)] == [True]  # am Schnitt abgelegt
    new = C.find_carries("egal.mp4", track, ranges, seg=seg, verbose=False, dets=dets, by_object=True)
    steps = C.steps_of(new)
    assert len(steps) == 1 and len(steps[0][2]) == 2  # eine Tragephase über den Schnitt fortgesetzt
    assert abs(steps[0][0] - truth["t_grasp"]) < 0.6
    assert abs(steps[0][1] - truth["t_release"]) < 0.9, steps[0][1]


def test_continuation_must_lie_on_the_moving_object():
    """Sieht die Objekterkennung das getragene Objekt nach dem Schnitt in Bewegung, muss die Maske der Fortsetzung darauf
    liegen (T22: statt des Würfels nahm sie Verpackung und Tisch). Ein Teil des Objekts genügt; ruht das Objekt oder ist die
    Erkennung unsicher, widerspricht sie nicht."""
    from vidlearn.video.object_states import FrameDetections

    n, cut = 90, 30
    t = np.arange(n) / 30
    boxes = np.column_stack([np.full(n, 400.0), 100 + 4.0 * np.maximum(np.arange(n) - cut, 0), np.full(n, 80.0), np.full(n, 80.0)])

    def dets(b, score=0.8):
        return FrameDetections(t, np.arange(n), b, b[:, :2] + b[:, 2:] / 2, np.full(n, score), np.zeros(n, int),
                               np.zeros((n, 4)), {"prompts": ["cube"], "groups": [["cube"]]})  # fmt: skip

    def held(b):
        c = _carry(1, None, 2.8, None, b[-1])
        c.t_track, c.boxes = t[cut:].copy(), b[cut:].copy()
        return c

    prev = _carry(0, 0.5, None, boxes[0], None)
    prev.t_track, prev.boxes = t[:cut].copy(), boxes[:cut].copy()
    table = np.tile([100.0, 450.0, 900.0, 300.0], (n, 1))
    part = boxes + [50, 50, -60, -60]
    args = (cut, n, 100.0, None)
    assert C._off_object(dets(boxes), prev, held(table), *args)
    assert not C._off_object(dets(boxes), prev, held(boxes), *args)
    assert not C._off_object(dets(boxes), prev, held(part), *args)
    still = np.tile(boxes[0], (n, 1))
    assert not C._off_object(dets(still), prev, held(table), *args)
    assert not C._off_object(dets(boxes, 0.1), prev, held(table), *args)
    lost = held(boxes)  # Maske nach wenigen Bildern verloren, das Objekt bewegt sich weiter
    lost.boxes[3:] = np.nan
    assert C._off_object(dets(boxes), prev, lost, *args)


def test_standing_on_needs_clear_overlap():
    """"auf": Überlappt das Objekt seine Stütze nur zur Hälfte, läge seine Mitte über der Kante – dann steht es daneben."""
    from vidlearn.video.object_states import _sits_on

    cube = [1010, 530, 180, 204]
    assert not _sits_on([1144, 448, 90, 214], cube)  # T22: Röhrchen hinter dem Würfel
    assert _sits_on([1110, 448, 90, 214], cube)
    assert _sits_on([1020, 340, 170, 200], cube)


def test_relocation_without_detected_hand_becomes_a_carry(monkeypatch):
    """Option ortswechsel: Wird die Hand vom Greifen bis nach dem Ablegen nicht erkannt (T15: nur Arm am Bildrand), gibt es
    keine Tragephase. Sieht die Objekterkennung das Objekt erst hier, dann dort ruhen, wird sie ergänzt – nicht aber,
    wenn schon eine Tragephase den Ortswechsel deckt oder die Erkennung unsicher ist."""
    from vidlearn.video.object_states import FrameDetections

    track, truth = make_synthetic_track()
    W, H = track.width, track.height
    n, t = len(track), track.t
    track.valid[(t > truth["t_grasp"] - 1.0) & (t < truth["t_release"] + 1.0)] = False
    if track.alt_valid is not None:
        track.alt_valid[:] = False
    boxes = truth["object_track"].boxes

    def dets(score):
        return FrameDetections(t, np.arange(n), boxes.astype(float), boxes[:, :2] + boxes[:, 2:] / 2, np.full(n, score),
                               np.zeros(n, int), np.zeros((n, 4)), {"prompts": ["cube"], "groups": [["cube"]]})  # fmt: skip

    def frames_with_index(video, frame_indices):
        for i in frame_indices:
            img = np.zeros((H, W, 3), np.uint8)
            img[..., 0], img[..., 1] = i % 256, i // 256
            yield img

    monkeypatch.setattr(C, "_read_frames", frames_with_index)
    seg = _FakeSegmenter(boxes, min(1.0, 960 / W))
    ranges, d = [(0, n)], dets(0.9)
    old = C.find_carries("egal.mp4", track, ranges, seg=seg, verbose=False, dets=d)
    assert old == []
    assert C.relocations(dets(0.2), old, ranges) == []
    moves = C.relocations(d, old, ranges)
    assert moves
    new = C.relocated_carries("egal.mp4", d, track, ranges, old, moves, seg=seg, verbose=False)
    assert len(new) == 1
    assert abs(new[0].t_grasp - truth["t_grasp"]) < 0.9, new[0].t_grasp
    assert abs(new[0].t_release - truth["t_release"]) < 0.9, new[0].t_release
    assert C.relocations(d, new, ranges) == []  # jetzt gedeckt


def test_object_already_moving_after_cut_becomes_a_carry(monkeypatch):
    """Option ortswechsel: kurz vor dem Schnitt gegriffen und keine Hand erkannt (TT3) – nach dem Schnitt ist das Objekt
    schon in Bewegung und kommt dann zur Ruhe. Greifen gilt am Schnitt; war dort schon eine Tragephase offen, entsteht
    keine zweite."""
    from vidlearn.video.object_states import FrameDetections

    track, truth = make_synthetic_track()
    W, H = track.width, track.height
    n, t = len(track), track.t
    track.valid[(t > truth["t_grasp"] - 1.0) & (t < truth["t_release"] + 1.0)] = False
    if track.alt_valid is not None:
        track.alt_valid[:] = False
    cut = int(np.searchsorted(t, 3.4))
    ranges = [(0, cut), (cut, n)]
    boxes = truth["object_track"].boxes
    dets = FrameDetections(t, np.arange(n), boxes.astype(float), boxes[:, :2] + boxes[:, 2:] / 2, np.full(n, 0.9),
                           np.zeros(n, int), np.zeros((n, 4)), {"prompts": ["cube"], "groups": [["cube"]]})  # fmt: skip

    def frames_with_index(video, frame_indices):
        for i in frame_indices:
            img = np.zeros((H, W, 3), np.uint8)
            img[..., 0], img[..., 1] = i % 256, i // 256
            yield img

    monkeypatch.setattr(C, "_read_frames", frames_with_index)
    seg = _FakeSegmenter(boxes, min(1.0, 960 / W))
    held = [m for m in C.relocations(dets, [], ranges) if m.held]
    assert [m.shot for m in held] == [1]
    new = C.relocated_carries("egal.mp4", dets, track, ranges, [], held, seg=seg, verbose=False)
    assert len(new) == 1 and new[0].t_grasp == pytest.approx(t[cut])
    assert abs(new[0].t_release - truth["t_release"]) < 0.9, new[0].t_release
    open_ = _carry(0, 2.0, None, boxes[0], None)
    assert not [m for m in C.relocations(dets, [open_], ranges) if m.held]


def test_support_refuted_if_object_stays_when_support_is_carried_away():
    """Sieht "dahinter" im Bild wie "auf" aus (T15: Tasse hinter dem Kopfhörer), widerlegt es der weitere Verlauf: Die
    vermeintliche Unterlage wird weggetragen, das Objekt bleibt liegen. Verschwindet es mit ihr, bleibt "auf"."""
    from vidlearn.video.hands import HandTrack
    from vidlearn.video.object_states import FrameDetections, combine_objects

    n = 300
    t = np.arange(n) / 30.0
    hand = HandTrack(t, np.arange(n), np.ones(n, bool), np.zeros((n, 21, 3)), np.zeros((n, 21, 3)), np.ones(n), 1280,
                     720, 30.0, {})  # fmt: skip
    a = _carry(0, 1.0, 3.0, [100, 100, 50, 50], [310, 260, 50, 50])  # scheinbar auf b (darüber, gleiche Spalte)
    b = _carry(0, 5.0, 7.0, [300, 300, 60, 60], [700, 400, 60, 60])  # b wird danach weggetragen

    def steps_with(stays):
        obj = combine_objects(object_results([a, b], [0, 1], hand, [(0, n)], [0]), [0, 1], [["cup"], ["headphones"]])
        assert obj.meta["steps"][0]["on"] == 1 and obj.meta["steps"][0]["release_level"] == 1
        fr = np.flatnonzero(t > 7.0) if stays else np.zeros(0, int)
        box = np.tile([310.0, 260, 50, 50], (len(fr), 1))
        dets = FrameDetections(t, fr, box, box[:, :2] + 25, np.full(len(fr), 0.8), np.zeros(len(fr), int),
                               np.zeros((len(fr), 4)), {"prompts": ["cup"], "groups": [["cup"]]})  # fmt: skip
        return C.refute_supports(obj, dets), obj.meta["steps"]

    changed, steps = steps_with(True)
    assert changed == [0] and steps[0]["on"] is None and steps[0]["release_level"] == 0
    changed, steps = steps_with(False)
    assert changed == [] and steps[0]["on"] == 1


def test_repeated_release_after_cut_is_dropped():
    """Option zustandswechsel: Beginnt eine Einstellung mit dem Objekt in der Hand, obwohl dasselbe Objekt kurz vor dem
    Schnitt abgelegt wurde (zeitverzögerter Schnitt – TT6), ist das eine Wiederholung: der doppelte Schritt entfällt.
    Es bleiben: ein anderes Objekt (genau am Schnitt gegriffen – Video_8), normal gegriffene Objekte, am Schnitt
    abgelegte (offene) Tragephasen und Objekte, die vor dem Schnitt lange ruhten."""
    t = np.round(np.arange(200) * 0.1, 6)
    ranges = [(0, 100), (100, 200)]  # Schnitt bei 10,0 s
    c0 = float(t[100])
    first = _carry(0, 4.0, 8.0, [100, 100, 50, 50], [300, 100, 50, 50])
    again = _carry(1, c0, 12.5, [500, 300, 60, 60], [700, 300, 60, 60])  # ab Einstellungsbeginn in der Hand
    other = _carry(1, 14.0, 17.0, [200, 400, 50, 50], [400, 400, 50, 50])
    assert C.repeated_at_cut([first, again, other], [0, 0, 1], ranges, t) == {1}
    assert C.repeated_at_cut([first, again, other], [0, 1, 2], ranges, t) == set()  # anderes Objekt
    late = _carry(1, 10.5, 12.5, [500, 300, 60, 60], [700, 300, 60, 60])  # nach dem Schnitt gegriffen
    assert C.repeated_at_cut([first, late], [0, 0], ranges, t) == set()
    at_cut = _carry(0, 4.0, c0, [100, 100, 50, 50], [300, 100, 50, 50])  # am Schnitt abgelegt = offen
    assert C.repeated_at_cut([at_cut, again], [0, 0], ranges, t) == set()
    long_ago = _carry(0, 0.5, 1.5, [100, 100, 50, 50], [300, 100, 50, 50])  # Ruhe 8,5 s vor dem Schnitt
    assert C.repeated_at_cut([long_ago, again], [0, 0], ranges, t) == set()


def test_free_view_ignores_hand_that_already_left():
    """Freier Blick: eine erkannte Hand, die die Stelle eben verlassen hat, stört nicht (Video_12); eine herankommende
    Hand innerhalb des Fensters danach schon; eine im Bild nicht erkannte Hand muss auch davor weg sein (TT1)."""
    from vidlearn.video.carries import _hands_away

    n, k = 30, 15
    L = np.array([100.0, 100.0])
    dist = lambda q: float(np.linalg.norm(q[0] - L))  # noqa: E731
    far, near = np.array([[400.0, 100.0]]), np.array([[105.0, 100.0]])

    def view(pos_at, seen=None):
        pts = np.array([pos_at(j) for j in range(n)])
        return pts, np.ones(n, bool) if seen is None else seen

    leaving = view(lambda j: near if j < k - 3 else far)
    assert _hands_away([leaving], k, 0, n, dist, 50.0, 0.1)
    coming = view(lambda j: far if j < k + 3 else near)
    assert not _hands_away([coming], k, 0, n, dist, 50.0, 0.1)
    lost = np.ones(n, bool)
    lost[k] = False  # im Bild k nicht erkannt, kurz davor an der Stelle
    assert not _hands_away([view(lambda j: near if j < k else far, lost)], k, 0, n, dist, 50.0, 0.1)


def test_mask_cache_replays_sam_results(tmp_path):
    """SAM-Masken werden je Markierung zwischengespeichert: zweiter Lauf ohne Modell, eine längere Folge rechnet SAM von
    vorn und liefert nur die neuen Bilder, gespeichert und wieder geladen."""
    from vidlearn.video.segment import CachedSegmenter

    class Fake:
        calls = 0

        def stream(self, frames, points, labels, box=None, mask=None):
            Fake.calls += 1
            for i, _ in enumerate(frames):
                m = np.zeros((6, 8), bool)
                m[1:3, i % 8] = True
                yield m, float(i)

        def proposals(self, rgb, points, labels, box=None):
            Fake.calls += 1
            return [(np.ones((6, 8), bool), 0.9, 1.0)]

        def close(self):
            pass

    frames = [np.zeros((6, 8, 3), np.uint8)] * 6
    path = tmp_path / "x_masken.pkl"
    seg = CachedSegmenter(path, inner=Fake())
    first = [m for m, _ in zip(seg.stream(iter(frames), [(1, 2)], [1], key=("folge", 10)), range(3))]
    assert Fake.calls == 1 and len(first) == 3
    again = list(zip(seg.stream(iter(frames), [(1, 2)], [1], key=("folge", 10)), range(3)))
    assert Fake.calls == 1  # aus dem Zwischenspeicher
    full = list(seg.stream(iter(frames), [(1, 2)], [1], key=("folge", 10)))
    assert Fake.calls == 2 and len(full) == 6 and [lg for _, lg in full] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert all((a[0][0] == b[0]).all() for a, b in zip(again, full))
    seg.proposals(frames[0], [(1, 2)], [1], key=("bild", 10))
    seg.close()
    seg2 = CachedSegmenter(path, inner=Fake())
    n = Fake.calls
    assert len(list(seg2.stream(iter(frames), [(1, 2)], [1], key=("folge", 10)))) == 6
    assert seg2.proposals(frames[0], [(1, 2)], [1], key=("bild", 10))[0][1] == 0.9
    assert Fake.calls == n  # nichts neu gerechnet
    list(seg2.stream(iter(frames), [(1, 3)], [1], key=("folge", 10)))  # andere Markierung: neu
    assert Fake.calls == n + 1
