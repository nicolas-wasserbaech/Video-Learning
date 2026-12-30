"""Synthetische Hand-Tracks mit bekannter Wahrheit (für Tests und Vorführung ohne Video).

Eine Hand greift einen Würfel bei A und stellt ihn bei B ab. Die 21 Landmarks werden mit einer
Lochkamera (gegenüber der Person, nach unten geneigt) projiziert – im gleichen Format, das MediaPipe liefert.
"""

from __future__ import annotations

import numpy as np

from vidlearn.video.geometry import Intrinsics, cam_to_table_rotation
from vidlearn.video.hands import HandTrack
from vidlearn.video.objects import ObjectTrack


def hand_template(aperture: float) -> np.ndarray:
    """21 Landmarks im Handframe (x vorwärts entlang der Finger, y links, z oben), relativ zum Greifpunkt
    (Mitte zwischen Daumen- und Zeigefingerspitze)."""
    a = aperture / 2
    wrist = np.array([-0.13, 0.0, 0.07])
    thumb_tip, index_tip = np.array([0.0, -a, 0.0]), np.array([0.0, a, 0.0])
    lm = np.zeros((21, 3))
    lm[0] = wrist
    thumb_base = wrist + np.array([0.03, -0.03, -0.01])
    for k, s in enumerate((0.0, 1 / 3, 2 / 3, 1.0)):
        lm[1 + k] = thumb_base + s * (thumb_tip - thumb_base)
    mcp_xy = ((0.088, 0.030), (0.092, 0.009), (0.085, -0.0125), (0.075, -0.034))  # Zeige- bis Kleinfinger, ab Handgelenk (geometry.PALM)
    for f, (x, y) in enumerate(mcp_xy):
        mcp = wrist + np.array([x, y, -0.02])
        tip = index_tip if f == 0 else np.array([-0.01, y + 0.005 * f, 0.005])
        for k, s in enumerate((0.0, 1 / 3, 2 / 3, 1.0)):
            lm[5 + 4 * f + k] = mcp + s * (tip - mcp)
    return lm


def _min_jerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def demo_keyframes(A, B, open_ap=0.10, closed_ap=0.052, side_approach: bool = False):
    """(zeit, greifpunkt, öffnung) – typische Pick-and-Place-Bewegung im Tischframe.

    side_approach: Hand nähert sich seitlich in Tischhöhe (quer zur Greiferöffnung) statt von oben.
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    up = np.array([0.0, 0.0, 0.12])
    if side_approach:
        pre = [(0.0, A + np.array([-0.05, -0.20, 0.0]), open_ap), (1.2, A + np.array([0.0, -0.08, 0.0]), open_ap)]
    else:
        pre = [(0.0, A + np.array([-0.18, 0.06, 0.22]), open_ap), (1.2, A + np.array([0.0, 0.0, 0.10]), open_ap)]
    return [
        *pre,
        (2.0, A, open_ap),
        (2.5, A, closed_ap),
        (3.2, A + up, closed_ap),
        (4.5, B + up, closed_ap),
        (5.2, B, closed_ap),
        (5.6, B, open_ap),
        (6.3, B + up, open_ap),
        (6.8, B + up + np.array([-0.05, 0.0, 0.03]), open_ap),
    ]


def make_synthetic_track(
    A=(0.0, -0.10, 0.025),
    B=(0.05, 0.15, 0.025),
    fps: float = 30.0,
    width: int = 1280,
    height: int = 720,
    fov_deg: float = 66.0,
    pitch_deg: float = 30.0,
    cam_distance: float = 0.9,
    noise_px: float = 0.0,
    noise_m: float = 0.0,
    drop_rate: float = 0.0,
    seed: int = 0,
    side_approach: bool = False,
    second_camera: tuple[float, float, float] | None = None,
) -> tuple[HandTrack, dict]:
    """Synthetischer Hand-Track. truth enthält u. a. die Objektbahn (`object_table`) und die passende
    `object_track` (ObjectTrack mit projizierten Würfelboxen) für Tests der objektbasierten Greiferkennung.

    second_camera = (Schnittzeit, Neigung, Abstand): ab der Schnittzeit filmt eine zweite Kamera (Schnitt wie in
    YouTube-Videos). truth["shots"] (Indexbereiche) und truth["cameras"] ((R, cam_pos) je Einstellung)."""
    rng = np.random.default_rng(seed)
    keys = demo_keyframes(A, B, side_approach=side_approach)
    t = np.arange(0.0, keys[-1][0] + 1e-9, 1.0 / fps)
    grasp = np.zeros((len(t), 3))
    ap = np.zeros(len(t))
    for (t0, p0, a0), (t1, p1, a1) in zip(keys[:-1], keys[1:]):
        m = (t >= t0) & (t <= t1)
        s = _min_jerk((t[m] - t0) / (t1 - t0))
        grasp[m] = p0 + s[:, None] * (p1 - p0)
        ap[m] = a0 + s * (a1 - a0)

    look = 0.5 * (np.asarray(A) + np.asarray(B))

    def camera(pitch, dist):
        s_, c_ = np.sin(np.radians(pitch)), np.cos(np.radians(pitch))
        return cam_to_table_rotation(pitch), look + dist * np.array([c_, 0.0, s_])

    R, cam_pos = camera(pitch_deg, cam_distance)  # Kamera → Tisch
    cams = [(R, cam_pos)]
    i_cut = len(t)
    if second_camera is not None:
        t_cut, pitch2, dist2 = second_camera
        i_cut = int(np.searchsorted(t, t_cut))
        cams.append(camera(pitch2, dist2))
    K = Intrinsics.from_fov(width, height, fov_deg)

    n = len(t)
    image_lm = np.zeros((n, 21, 3), np.float32)
    world_lm = np.zeros((n, 21, 3), np.float32)
    for i in range(n):
        Ri, ci = cams[1] if i >= i_cut else cams[0]
        P = grasp[i] + hand_template(ap[i])  # Handframe = Tischframe-Ausrichtung
        p_cam = (P - ci) @ Ri  # = R^T (P - cam_pos)
        uv = K.project(p_cam) + rng.normal(0.0, noise_px, (21, 2))
        image_lm[i, :, 0] = uv[:, 0] / width
        image_lm[i, :, 1] = uv[:, 1] / height
        w = p_cam - p_cam.mean(0) + rng.normal(0.0, noise_m, (21, 3))
        world_lm[i] = w
    valid = rng.random(n) >= drop_rate
    valid[[0, -1]] = True
    image_lm[~valid] = 0
    world_lm[~valid] = 0
    track = HandTrack(
        t=t, frame_idx=np.arange(n), valid=valid, image_lm=image_lm, world_lm=world_lm,
        score=valid.astype(np.float32), width=width, height=height, fps=fps,
        meta={"source": "synthetic", "hand": "right", "start": 0.0, "end": None, "stride": 1},
    )  # fmt: skip

    # Objekt (Würfel, 5 cm): liegt bei A, wird ab Greifende (2,5 s) mit der Hand getragen, liegt ab 5,2 s bei B
    obj = np.where((t < 2.5)[:, None], A, np.where((t > 5.2)[:, None], B, grasp))
    p_cam = np.array([(obj[i] - (cams[1] if i >= i_cut else cams[0])[1]) @ (cams[1] if i >= i_cut else cams[0])[0]
                      for i in range(n)])  # fmt: skip
    center = K.project(p_cam)
    size = K.fx * 0.05 / p_cam[:, 2]
    boxes = np.column_stack([center - size[:, None] / 2, size, size])
    object_track = ObjectTrack(t, np.arange(n), np.ones(n, bool), boxes, width, height, fps,
                               {"method": "synthetisch", "start": 0.0, "end": None, "stride": 1})  # fmt: skip
    truth = {"A": np.asarray(A, float), "B": np.asarray(B, float), "grasp_table": grasp, "aperture": ap,
             "cam_pos": cam_pos, "t_grasp": 2.0, "t_release": 5.2, "object_table": obj,
             "object_track": object_track, "shots": [(0, i_cut)] + ([(i_cut, n)] if i_cut < n else []),
             "cameras": cams, "K": K}  # fmt: skip
    return track, truth


def render_synthetic_video(track: HandTrack, truth: dict, path, scale: float = 0.5) -> None:
    """Rendert ein einfaches Video zum Track: heller Tisch, texturierter Würfel an der Objektposition.
    (Die Hand selbst wird nicht gezeichnet – sie wird bei der Objektsuche ohnehin ausgeblendet.)"""
    import cv2
    import imageio.v2 as imageio

    W, H = int(track.width * scale), int(track.height * scale)
    rng = np.random.default_rng(0)
    texture = rng.integers(0, 255, (4, 4, 3)).astype(np.uint8)
    texture = cv2.resize(texture, (64, 64), interpolation=cv2.INTER_NEAREST)
    frames = []
    for (x, y, w, h) in truth["object_track"].boxes * scale:
        img = np.full((H, W, 3), 205, np.uint8)
        x0, y0, s = int(round(x)), int(round(y)), max(4, int(round(w)))
        patch = cv2.resize(texture, (s, s), interpolation=cv2.INTER_NEAREST)
        x1, y1 = min(W, x0 + s), min(H, y0 + s)
        if x1 > x0 >= 0 and y1 > y0 >= 0:
            img[y0:y1, x0:x1] = patch[: y1 - y0, : x1 - x0]
        frames.append(img)
    imageio.mimwrite(path, frames, fps=track.fps, macro_block_size=1)
