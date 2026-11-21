"""Vorschau-/Vergleichsvideos zur Kontrolle der Video-Pipeline.

- write_preview:    Quellvideo mit erkannten Landmarks, Greifpunkt (grün = offen, rot = geschlossen), Objektbox
                    (gelb = liegt, rot = gegriffen) und Messwerten
- write_comparison: Quellvideo (links) und Simulation (rechts) zeitlich synchron nebeneinander
Bei synthetischen Tracks (kein Video) wird auf einen neutralen Hintergrund gezeichnet.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vidlearn.sim.rollout import save_video
from vidlearn.video.hands import HAND_CONNECTIONS, INDEX_TIP, THUMB_TIP, HandTrack, iter_frames
from vidlearn.video.objects import ObjectTrack
from vidlearn.video.retarget import RetargetResult

OPEN_RGB, CLOSED_RGB = (40, 220, 80), (235, 50, 50)
MAX_WIDTH = 960


def _resize(img: np.ndarray, width: int | None = None, height: int | None = None) -> np.ndarray:
    h, w = img.shape[:2]
    if width is not None and w != width:
        return cv2.resize(img, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
    if height is not None and h != height:
        return cv2.resize(img, (int(round(w * height / h)), height), interpolation=cv2.INTER_AREA)
    return img


def _text(img, lines: list[str], org=(12, 28), scale=0.6):
    """Weißer Text auf halbtransparentem Balken (keine dicke Kontur: OpenCV 5 zeichnet dicke Schrift fett/breiter)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    step = int(26 * scale / 0.6)
    sizes = [cv2.getTextSize(line, font, scale, 1)[0] for line in lines]
    w = max(s[0] for s in sizes) + 16
    h = step * len(lines) + 8
    x0, y0 = org[0] - 8, org[1] - step + 4
    roi = img[max(y0, 0) : y0 + h, max(x0, 0) : x0 + w]
    roi[:] = (roi * 0.45).astype(img.dtype)
    for k, line in enumerate(lines):
        cv2.putText(img, line, (org[0], org[1] + k * step), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hand(img: np.ndarray, image_lm: np.ndarray, closed: bool) -> None:
    h, w = img.shape[:2]
    pts = (image_lm[:, :2] * [w, h]).astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, tuple(p), 3, (30, 120, 255), -1, cv2.LINE_AA)
    g = ((pts[THUMB_TIP] + pts[INDEX_TIP]) / 2).astype(int)
    color = CLOSED_RGB if closed else OPEN_RGB
    cv2.line(img, tuple(pts[THUMB_TIP]), tuple(pts[INDEX_TIP]), color, 2, cv2.LINE_AA)
    cv2.circle(img, tuple(g), 9, color, -1 if closed else 2, cv2.LINE_AA)


def _source_frames(track: HandTrack, video: str | Path | None):
    """(index_im_track, rgb) für jeden Track-Eintrag; ohne Video: grauer Hintergrund."""
    if video is None:
        blank = np.full((track.height, track.width, 3), 60, np.uint8)
        for i in range(len(track)):
            yield i, blank.copy()
        return
    m = track.meta
    it = iter_frames(video, m.get("start", 0.0), m.get("end"), m.get("stride", 1))
    for i, (idx, _, rgb) in enumerate(it):
        if i >= len(track):
            break
        yield i, rgb


def _annotate(img, track: HandTrack, res: RetargetResult, i: int, obj: ObjectTrack | None = None) -> np.ndarray:
    scale = min(MAX_WIDTH, img.shape[1]) / img.shape[1]
    img = _resize(img, width=min(MAX_WIDTH, img.shape[1]))
    closed = bool(res.frame_closed[i])
    if obj is not None and i < len(obj):
        x, y, w, h = (obj.boxes[i] * scale).astype(int)
        color = CLOSED_RGB if closed else (250, 210, 40)
        detected = obj.detected is None or bool(obj.detected[i])  # ohne Detektor: Tracker-Box
        thick = 3 if detected and obj.valid[i] else 1  # dünn = überbrückt (Objekt gerade nicht erkannt)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thick, cv2.LINE_AA)
    if track.valid[i]:
        draw_hand(img, track.image_lm[i], closed)
    ap = res.frame_aperture[i]
    pos = res.frame_robot_pos[i]
    lines = [
        f"t = {track.t[i]:5.2f} s   Hand {'erkannt' if track.valid[i] else '---'}",
        f"Daumen-Zeigefinger: {ap * 100:4.1f} cm" if np.isfinite(ap) else "Daumen-Zeigefinger: -",
        f"Greifer: {'ZU' if closed else 'offen'}",
    ]
    if np.isfinite(pos).all():
        lines.append(f"Roboter-TCP: x {pos[0]:.2f}  y {pos[1]:+.2f}  z {pos[2]:.2f} m")
    _text(img, lines)
    return img


def write_preview(
    track: HandTrack, res: RetargetResult, out: str | Path, video: str | Path | None = None, obj: ObjectTrack | None = None
) -> Path:
    fps = track.fps / track.meta.get("stride", 1)
    frames = [_annotate(rgb, track, res, i, obj) for i, rgb in _source_frames(track, video)]
    return save_video(frames, out, fps=fps)


def write_comparison(
    track: HandTrack,
    res: RetargetResult,
    sim_frames: list,
    out: str | Path,
    video: str | Path | None,
    fps: float,
    obj: ObjectTrack | None = None,
) -> Path:
    """sim_frames: gerenderte Frames je Steuerschritt (inkl. Haltephase am Ende)."""
    src_time = res.trajectory.extras["source_time"]
    valid_src = src_time[np.isfinite(src_time)]
    t_first, t_last = (valid_src[0], valid_src[-1]) if len(valid_src) else (track.t[0], track.t[-1])
    frames_iter = _source_frames(track, video)
    cur_i, cur_img = next(frames_iter)
    nxt = next(frames_iter, None)
    out_frames = []
    h = sim_frames[0].shape[0]
    for k, sim in enumerate(sim_frames):
        st = src_time[k] if k < len(src_time) and np.isfinite(src_time[k]) else (t_first if k < len(src_time) // 2 else t_last)
        while nxt is not None and track.t[nxt[0]] <= st + 1e-6:
            cur_i, cur_img = nxt
            nxt = next(frames_iter, None)
        left = _resize(_annotate(cur_img.copy(), track, res, cur_i, obj), height=h)
        right = sim.copy()
        phase = "Anfahrt" if k < len(src_time) and not np.isfinite(src_time[k]) and st == t_first else ""
        _text(right, ["Simulation" + (f" ({phase})" if phase else "")])
        out_frames.append(np.hstack([left, right]))
    return save_video(out_frames, out, fps=fps)
