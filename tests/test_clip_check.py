"""Vorprüfung für den YouTube-Pilot: Kamerabewegung wird erkannt, eine bewegte Hand allein nicht."""

import importlib.util
from pathlib import Path

import cv2
import numpy as np

_spec = importlib.util.spec_from_file_location("clip_check", Path(__file__).resolve().parents[1] / "scripts" / "clip_check.py")
clip_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clip_check)


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((360, 640), 128, np.uint8)
    for _ in range(120):  # strukturierter Hintergrund (Tischkanten, Gegenstände)
        x, y = rng.integers(0, 600), rng.integers(0, 330)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(8, 40)), int(y + rng.integers(8, 30))),
                      int(rng.integers(0, 255)), -1)  # fmt: skip
    return img


def test_camera_shift_detects_pan_but_not_a_moving_hand():
    a = _scene()
    panned = cv2.warpAffine(a, np.float32([[1, 0, 40], [0, 1, 10]]), (640, 360), borderValue=128)  # 40 px nach rechts
    assert clip_check.camera_shift(a, panned) > 0.05
    hand = a.copy()
    cv2.ellipse(hand, (320, 200), (90, 60), 0, 0, 360, 200, -1)  # "Hand" verdeckt einen Teil, Kamera steht
    assert clip_check.camera_shift(a, hand) < clip_check.MAX_SHIFT
