"""Kamerabewegung herausrechnen (camera_motion.py) und laufende Bestandsaufnahme der Plätze (inventory.py)."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from vidlearn.video import camera_motion as C
from vidlearn.video import inventory as I
from vidlearn.video.object_states import N_HIST, FrameDetections

FPS = 30


def _hand(n, w=640, h=360):
    lm = np.zeros((n, 21, 3))
    no = np.zeros(n, bool)
    return SimpleNamespace(t=np.arange(n) / FPS, valid=no, image_lm=lm, alt_valid=no, alt_image_lm=lm, width=w, height=h,
                           meta={}, __len__=lambda: n)  # fmt: skip


class _Hand(SimpleNamespace):
    def __len__(self):
        return len(self.t)


def _video(path, n, shift, moving_object=False):
    """Strukturierter Hintergrund, um shift(i) Pixel verschoben; optional wandert nur ein strukturierter Gegenstand."""
    rng = np.random.default_rng(0)
    big = cv2.GaussianBlur(rng.integers(0, 255, (560, 960, 3), np.uint8), (0, 0), 2.5)
    big = cv2.normalize(big, None, 0, 255, cv2.NORM_MINMAX)
    if moving_object:
        big[:] = 128
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 360))
    thing = cv2.resize(rng.integers(0, 255, (12, 12, 3), np.uint8), (90, 90), interpolation=cv2.INTER_NEAREST)
    for i in range(n):
        dx = int(round(shift(i)))
        img = big[80:440, 100 + (0 if moving_object else dx) :][:, :640].copy()
        if moving_object:
            img[150:240, 100 + dx : 190 + dx] = thing
        out.write(img)
    out.release()


def _real_hand(n):
    return _Hand(**{k: v for k, v in vars(_hand(n)).items() if k != "__len__"})


def test_pan_is_measured_and_removed(tmp_path):
    n = 60
    _video(tmp_path / "pan.mp4", n, lambda i: 1.5 * i)
    cam = C.load_or_estimate(tmp_path / "pan.mp4", _real_hand(n), [(0, n)], tmp_path / "k.npz")
    assert cam.moving == [True]
    # ein ruhender Punkt wandert im Bild um −1,5 px je Bild; ohne Schwenk bleibt er stehen
    p = np.column_stack([400 - 1.5 * np.arange(n), np.full(n, 200.0)])
    assert np.abs(cam.points(p, np.arange(n)) - p[0]).max() < 3
    box = np.array([300.0, 150, 40, 60])
    assert np.allclose(cam.back(cam.boxes(box, 10), 10), box) and np.allclose(cam.boxes(box, 40)[:2] - box[:2], [60, 0], atol=3)
    again = C.load_or_estimate("gibt es nicht.mp4", _real_hand(n), [(0, n)], tmp_path / "k.npz")
    assert np.array_equal(again.M, cam.M) and again.moving == cam.moving
    back = cam.reversed()
    assert np.array_equal(back.M[0], cam.M[-1]) and back.ranges == [(0, n)]


@pytest.mark.parametrize("moving_object", [False, True])
def test_still_camera_gives_exact_identity(tmp_path, moving_object):
    n = 45
    _video(tmp_path / "v.mp4", n, (lambda i: 3 * i) if moving_object else (lambda i: 0), moving_object)
    cam = C.estimate(tmp_path / "v.mp4", _real_hand(n), [(0, n)])
    assert not cam.any() and np.array_equal(cam.M, np.tile(np.eye(3), (n, 1, 1)))


def _dets(n, things, terms=("can",)):
    """things: [(Box, von [s], bis [s], Begriff)]"""
    rows = [(i, box, k) for box, a, b, k in things for i in range(n) if a <= i / FPS < b]
    m = len(rows)
    box = np.array([r[1] for r in rows], float)
    return FrameDetections(np.arange(n) / FPS, np.array([r[0] for r in rows]), box, box[:, :2] + box[:, 2:] / 2, np.full(m, 0.7),
                           np.array([r[2] for r in rows]), np.full((m, N_HIST), 1 / N_HIST, np.float32),
                           {"prompts": list(terms), "groups": [[x] for x in terms]})  # fmt: skip


A, B, D = [100, 100, 30, 50], [160, 100, 30, 50], [400, 100, 30, 50]


def test_step_with_two_new_objects_is_split():
    n = 10 * FPS
    step = [{"t_grasp": 2.0, "t_release": 6.4, "einig": 2, "p": 0.9}]
    dets = _dets(n, [(A, 3.5, 10, 0), (B, 5.7, 10, 0), (D, 0, 10, 0)])
    parts, owner = I.split_steps(step, dets, [(0, n)], 640)
    assert owner == [0, 0] and all(p["geteilt"] and p["einig"] == 2 for p in parts)
    assert parts[0]["t_grasp"] == 2.0 and 3.5 < parts[0]["t_release"] < parts[1]["t_grasp"] < 5.7 and parts[1]["t_release"] == 6.4
    # nur einer kommt neu dazu, der andere lag schon da bzw. verschwindet wieder: ein Schritt
    for other in ((B, 0, 10, 0), (B, 4.8, 6.0, 0)):
        assert I.split_steps(step, _dets(n, [(A, 3.5, 10, 0), other]), [(0, n)], 640) == (step, [0])
    # sehr verschieden groß (Teil und Ganzes, Unterlage): kein zweiter Gegenstand
    assert len(I.split_steps(step, _dets(n, [(A, 3.5, 10, 0), ([200, 60, 90, 120], 5.7, 10, 0)]), [(0, n)], 640)[0]) == 1


def test_labels_name_the_held_and_the_next_object():
    from vidlearn.video.preview import CLOSED_RGB, NEXT_RGB, REST_RGB, draw_objects

    obj = SimpleNamespace(t=np.array([0.0, 1.0]), obj_state=np.array([[0, 0, 0], [0, -1, 0]]), obj_boxes=np.tile(np.array(
        [[20, 60, 40, 40], [120, 60, 40, 40], [220, 60, 40, 40]], float), (2, 1, 1)), meta={"steps": [{"obj": 1, "t_grasp": 0.5}],
                          "objects": [{"name": f"can {k + 1}"} for k in range(3)]})  # fmt: skip
    for i, colors in enumerate([(REST_RGB, NEXT_RGB, REST_RGB), (REST_RGB, CLOSED_RGB, REST_RGB)]):
        img = np.zeros((160, 320, 3), np.uint8)
        draw_objects(img, obj, i, 1.0)
        for x, c in zip((20, 120, 220), colors):
            assert np.abs(img[98:102, x + 20].astype(int) - c).sum(1).min() < 60


def _filmed(xy, K, R, h, width=0.06):
    """Bildbox einer Dose (`width` breit) bei xy auf dem Tisch, Kamera in der Höhe h über dem Ursprung: Unterkante = vorderer Fußpunkt."""
    near = np.array([*xy, -h]) - np.array([*(np.asarray(xy) / np.linalg.norm(xy) * width / 2), 0.0])
    c = R.T @ near
    u, v, w = K.fx * c[0] / c[2] + K.cx, K.fy * c[1] / c[2] + K.cy, K.fx * width / c[2]
    return [u - w / 2, v - 2 * w, w, 2 * w]


def _row(pitch, h):
    from vidlearn.video.geometry import Intrinsics, cam_to_table_rotation

    K, R = Intrinsics.from_fov(640, 480, 60.0), cam_to_table_rotation(pitch, False)
    mid = R @ np.array([0.0, 0.0, 1.0])
    mid = (mid * (-h / mid[2]))[:2]  # Bildmitte auf dem Tisch
    side = np.array([-mid[1], mid[0]]) / np.linalg.norm(mid)
    return K, R, mid, side, {"a": 0, "b": 100, "K": (K.fx, K.fy, K.cx, K.cy), "R": R, "offset": np.array([0.0, 0.0, h])}


def test_layout_from_the_image_keeps_distances():
    """Lagen aus dem Bild: Eine Dosenreihe mit 9 cm Abstand bleibt eine; ein von weit außerhalb geholter Gegenstand rückt nur an den Rand."""
    from vidlearn.video.retarget import WS_HI, WS_LO, _shot_point, footprint, image_layout, image_to_robot

    h = 0.6
    K, R, mid, side, shot = _row(40.0, h)
    row = [mid + side * d for d in (-0.18, -0.09, 0.0, 0.09, 0.18)]
    pts = [footprint(lambda uv: _shot_point(shot, 0, uv), _filmed(p, K, R, h)) for p in row]
    lay, m = image_layout([*pts, None])
    assert lay[5] is None and m["scale"] == 1.0
    gaps = [np.linalg.norm(b - a) for a, b in zip(lay[:4], lay[1:5])]
    assert np.allclose(gaps, 0.09, atol=0.012)
    far, m2 = image_layout([*pts * 3, mid + side])
    assert m2["scale"] == 1.0 and np.allclose(far[1] - far[0], lay[1] - lay[0], atol=1e-6)
    assert ((far[-1] >= WS_LO) & (far[-1] <= WS_HI)).all()
    # dieselbe Abbildung für Bezüge und liegende Gegenstände
    frame = {"shots": [shot], "layout": m, "first": 0}
    q = R.T @ np.array([*row[1], -h])
    assert np.allclose(image_to_robot(frame, 3, (K.fx * q[0] / q[2] + K.cx, K.fy * q[1] / q[2] + K.cy), 0.0), lay[1], atol=0.012)


def test_hand_and_box_give_the_height_of_each_camera(monkeypatch):
    """Kamerahöhe (= Maßstab) aus Hand und Kasten beim Greifen und Ablegen; ein Gegenstand, der in Kamera A abgelegt und in B gegriffen wird,
    verbindet beide Kameras. Eine zu hohe Schätzung der Hand (Ausreißer) kippt den Median nicht."""
    from vidlearn.video import retarget as rt

    ha, hb = 0.5, 0.2
    (Ka, Ra, ma, sa, _), (Kb, Rb, mb, sb, _) = _row(55.0, ha), _row(20.0, hb)
    n = 100
    pos = {0: (ma, "a"), 1: (ma + 0.1 * sa, "a"), 2: (mb, "b"), 3: (mb + 0.1 * sb, "b")}  # Ereignis → Ort in der eigenen Kamera
    box = {k: _filmed(p, *((Ka, Ra, ha) if c == "a" else (Kb, Rb, hb))) for k, (p, c) in pos.items()}
    places = [{"t": 1.0, "obj": 0, "at": ((10, box[0]), (40, box[1]))}, {"t": 6.0, "obj": 0, "at": ((60, box[2]), (90, box[3]))}]
    hand = np.zeros((n, 3))
    for (i, (p, c)) in zip((10, 40, 60, 90), pos.values()):
        hand[i - 3 : i + 4] = (np.array([*p, rt.HAND_H - (ha if c == "a" else hb)]) @ (Ra if c == "a" else Rb))
    monkeypatch.setattr(rt, "grasp_points", lambda track, K: hand)
    track = SimpleNamespace(t=np.arange(n) / 10, valid=np.ones(n, bool), image_lm=np.full((n, 21, 3), 0.5))
    heights, links = rt.camera_heights(track, [(0, 50), (50, 100)], [(Ka, Ra), (Kb, Rb)], [0, 1], places)
    assert abs(heights[0] - ha) < 0.02 and abs(heights[1] - hb) < 0.01
    assert [g for g, _ in links[1]] == [0] and np.allclose(links[1][0][1], pos[1][0] - pos[2][0], atol=0.03)


def test_no_box_before_the_object_comes_into_sight():
    n = 10 * FPS
    dets = _dets(n, [(A, 5, 10, 0)])
    obj = SimpleNamespace(obj_state=np.zeros((n, 2), int), obj_boxes=np.tile(np.array([A, D], float), (n, 1, 1)))
    seen = I.in_sight(dets, obj)
    assert not seen[: 3 * FPS, 0].any() and seen[6 * FPS :, 0].all() and not seen[:, 1].any()
