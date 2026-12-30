"""Umzüge (movers.py): mehrere gleiche Gegenstände schnell hintereinander umgestellt – jeder einzeln verfolgt."""

from types import SimpleNamespace

import numpy as np

from vidlearn.video import movers as M
from vidlearn.video.carries import Carry, _told_names, link_carries
from vidlearn.video.object_states import N_HIST, FrameDetections, object_names

FPS, W = 30, 1280


def _dets(boxes, terms=("can", "pen"), label=None, score=0.8):
    """boxes: je Gegenstand (N, 4), NaN = in diesem Bild nicht erkannt."""
    n = len(boxes[0])
    rows = [(i, *b[i], k) for i in range(n) for k, b in enumerate(boxes) if not np.isnan(b[i, 0])]
    r = np.array(rows, float)
    m = len(r)
    lab = np.zeros(m, int) if label is None else np.asarray(label)[r[:, 5].astype(int)]
    return FrameDetections(np.arange(n) / FPS, r[:, 0].astype(int), r[:, 1:5], r[:, 1:3] + r[:, 3:5] / 2, np.full(m, score), lab,
                           np.full((m, N_HIST), 1 / N_HIST, np.float32), {"prompts": list(terms), "groups": [[x] for x in terms]})  # fmt: skip


def _path(n, *stops, size=(60, 90)):
    """Kasten eines Gegenstands: stops = (Zeit, x, y); dazwischen geradlinig, davor und danach still."""
    t = np.arange(n) / FPS
    s = np.array(stops, float)
    return np.c_[np.interp(t, s[:, 0], s[:, 1]), np.interp(t, s[:, 0], s[:, 2]), np.full(n, size[0]), np.full(n, size[1])]


def _row(n):
    """Drei gleiche Dosen rücken reihum weiter: jede landet dort, wo eben noch die nächste stand."""
    y = 300
    return [_path(n, (5.0, 700, y), (5.4, 900, y)), _path(n, (5.9, 500, y), (6.3, 700, y)), _path(n, (6.8, 300, y), (7.2, 500, y))]


def test_quick_moves_of_equal_objects_become_separate_steps():
    n = 14 * FPS
    found = M.moves(_dets(_row(n)), [(0, n)], W)
    assert len(found) == 3 and all(m.sure for m in found) and len({m.who for m in found}) == 3
    assert np.allclose([m.t0 for m in found], [5.0, 5.9, 6.8], atol=0.15) and np.allclose([m.t1 for m in found], [5.4, 6.3, 7.2], atol=0.15)
    assert np.allclose(found[1].box_after[:2], [700, 300], atol=2)  # nicht mit der Dose verwechselt, die vorher dort stand
    seen = {"t_grasp": 4.9, "t_release": 7.6, "einig": 2, "p": 0.9}
    other = {"t_grasp": 10.0, "t_release": 12.0, "einig": 1, "p": 0.7}
    steps, owner = M.refine_steps([seen, other], found)
    assert owner == [0, 0, 0, 1] and [s.get("umzug") for s in steps] == [*found, None] and steps[3] == other
    assert all(s["einig"] == 2 for s in steps[:3])
    # dazwischen ist die Hand leer – sonst wäre es für den Roboter ein einziger Griff
    assert all(b["t_grasp"] - a["t_release"] >= M.PAUSE - 1e-3 for a, b in zip(steps, steps[1:]))
    assert all(s["t_release"] > s["t_grasp"] for s in steps)


def test_one_object_stays_one_step():
    """Ein Gegenstand, auch mit einem Halt unterwegs, ist kein Grund zum Teilen; ohne Schritt des Gremiums entsteht keiner."""
    n = 14 * FPS
    still = _path(n, (0, 900, 500))
    dets = _dets([_path(n, (5.0, 300, 300), (5.5, 500, 300), (6.6, 500, 300), (7.1, 700, 300)), still])
    found = M.moves(dets, [(0, n)], W)
    assert len({m.who for m in found}) == 1
    step = [{"t_grasp": 4.9, "t_release": 7.5, "einig": 2, "p": 0.9}]
    assert M.refine_steps(step, found) == (step, [0])
    assert M.refine_steps([], M.moves(_dets(_row(n)), [(0, n)], W)) == ([], [])


def test_arm_in_front_and_shaking_camera_are_no_moves():
    n = 14 * FPS
    t = np.arange(n) / FPS
    hidden = _path(n, (0, 300, 300))  # der Arm schiebt sich davor: die linke Kante wandert, die rechte bleibt
    cut = np.clip(np.interp(t, [5, 5.4, 6.5, 6.9], [0, 35, 35, 0]), 0, 35)
    hidden[:, 0] += cut
    hidden[:, 2] -= cut
    assert M.moves(_dets([hidden, _path(n, (0, 900, 500))]), [(0, n)], W) == []
    shake = np.interp(t, [5, 5.5], [0, 60])  # alle Kästen rücken gemeinsam
    boxes = [_path(n, (0, x, 300)) for x in (200, 500, 800, 1000)]
    for b in boxes:
        b[:, 0] += shake
    assert M.moves(_dets(boxes), [(0, n)], W) == []


def test_track_that_jumps_to_a_neighbour_is_no_move():
    """Ein Arm verdeckt kurz einen Gegenstand; währenddessen erscheint daneben ein anderer. Taucht der erste am alten Platz wieder auf, lag er dort."""
    n = 14 * FPS
    a, b, c = (_path(n, (0, x, y)) for x, y in ((300, 300), (300, 250), (900, 500)))
    a[int(5.0 * FPS) : int(5.4 * FPS)] = np.nan
    b[: int(5.1 * FPS)] = np.nan
    assert not [m for m in M.moves(_dets([a, b, c]), [(0, n)], W) if m.sure]
    # Kommt am verlassenen Platz die nächste Dose an, ist auch eine doppelte Erkennung darauf kein Irrtum
    row = _row(n)
    twice = row[1] + [4, 3, 0, 0]
    twice[: int(6.2 * FPS)] = np.nan
    twice[int(8.0 * FPS) :] = np.nan
    assert len([m for m in M.moves(_dets([*row, twice]), [(0, n)], W) if m.sure]) == 3


def test_object_hidden_during_the_move_is_recognized_again():
    n = 14 * FPS
    row = _row(n)
    row[1][int(6.0 * FPS) : int(6.15 * FPS)] = np.nan
    found = M.moves(_dets(row), [(0, n)], W)
    assert len({m.who for m in found}) == 3 and len(found) == 3


def _carry(tg, tr, before, after, who=None, shot=0):
    ts = np.linspace(tg, tr, 10)
    b0, b1 = np.asarray(before, float), np.asarray(after, float)
    return Carry(shot, tg, tr, tg, tr, b0, b1, 50.0, 3.0, 1.0, ts, b0 + (b1 - b0) * np.linspace(0, 1, 10)[:, None], who=who)


def test_tracked_objects_are_not_confused_by_their_place():
    """Dose 2 kommt dorthin, wo Dose 1 stand, und Dose 3 wird von dort genommen, wo Dose 2 stand: Der Ort allein spräche für dieselbe."""
    p = [[x, 100, 50, 50] for x in (100, 300, 500, 700)]
    w1, w2 = (0, 1, 0.0, 20.0), (0, 2, 0.0, 20.0)
    a, b = _carry(1.0, 2.0, p[0], p[1], w1), _carry(3.0, 4.0, p[1], p[2], w2)
    assert link_carries([a, b], groups=[0]) == [0, 1]
    assert link_carries([_carry(1.0, 2.0, p[0], p[1]), _carry(3.0, 4.0, p[1], p[2])], groups=[0]) == [0, 0]  # ohne Spur zählt der Ort
    # dieselbe Spur ist derselbe Gegenstand, auch wenn der Ort nicht passt; Spuren nacheinander können derselbe sein
    assert link_carries([a, b, _carry(5.0, 6.0, p[3], p[0], w1)], groups=[0]) == [0, 1, 0]
    assert link_carries([_carry(1.0, 2.0, p[0], p[1], (0, 1, 0.0, 2.5)), _carry(3.0, 4.0, p[1], p[2], (0, 2, 2.6, 9.0))], groups=[0]) == [0, 0]


def test_equal_objects_may_share_a_name():
    """Drehbuch: Dose, Dose, Stift – jede Dose heißt Dose. Weiß es nichts oder gibt die Objekterkennung einen Namen nur
    diesem Gegenstand, gilt der."""
    n = 60
    boxes = [_path(n, (0, x, 300)) for x in (100, 300, 500)]
    res = [SimpleNamespace(track=SimpleNamespace(boxes=b, state=np.zeros(n, int), valid=np.ones(n, bool))) for b in boxes]
    dets = _dets(boxes, terms=("can", "pen", "box"), label=[0, 0, 1])
    assert object_names(res, dets, [0, 0, 1]) == [0, 0, 1]
    assert object_names(res, dets, [0, 0, 0]) == [0, 0, 1]
    assert object_names(res, _dets(boxes, terms=("can", "pen", "box"), label=[2, 2, 2]), [0, 0, 1]) == [0, 0, 1]  # alles "box": kein Widerspruch
    assert object_names(res, dets, [0, None, None]) == [0, 0, 1]
    assert sorted(object_names(res, dets)) == [0, 1, 2]  # vorgegebene Namen: jeder nur einmal
    carries = [_carry(k, k + 0.5, [0, 0, 5, 5], [9, 9, 5, 5]) for k in (1, 2, 3)]
    assert _told_names(carries, [4, 7, 4], [(1, 1.5), (2, 2.5), (3, 3.5)], [0, 1, 0]) == [0, 1]
