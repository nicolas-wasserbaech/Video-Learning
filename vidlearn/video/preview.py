"""Vorschau-/Vergleichsvideos zur Kontrolle der Video-Pipeline.

- write_preview:    Quellvideo mit erkannten Landmarks, Greifpunkt (grün = offen, rot = geschlossen), Objektboxen
                    (rot = in der Hand, gelb = wird als Nächstes gegriffen, grau = liegt; dünn = in diesem Bild nicht gemessen,
                    sondern überbrückt; die Nummer ist die aus der Schrittliste) und Messwerten. Es sind genau die Boxen, mit
                    denen die Pipeline rechnet, für jedes Videobild einzeln.
- write_comparison: Quellvideo (links) und Simulation (rechts) zeitlich synchron nebeneinander; mit TaskSpec rechts daneben
                    eine Tafel mit den verstandenen Schritten in Worten (der laufende Schritt ist hervorgehoben)
Bei synthetischen Tracks (kein Video) wird auf einen neutralen Hintergrund gezeichnet.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vidlearn.sim.rollout import save_video
from vidlearn.task.language import StepText, step_texts
from vidlearn.task.spec import TaskSpec
from vidlearn.video.hands import HAND_CONNECTIONS, INDEX_TIP, THUMB_TIP, HandTrack, iter_frames
from vidlearn.video.objects import ObjectTrack
from vidlearn.video.retarget import RetargetResult

OPEN_RGB, CLOSED_RGB = (40, 220, 80), (235, 50, 50)
NEXT_RGB, REST_RGB = (250, 210, 40), (190, 195, 205)
MAX_WIDTH = 960
NO_SCENE = ["Szene NICHT aus dem Video:", "Würfel zufällig gestellt"]  # steht im Bild, wenn sich die Szene nicht nachstellen ließ
PANEL_WIDTH = 440  # Tafel mit den verstandenen Schritten [px] bei 480 px Bildhöhe
PANEL_BG, PANEL_NOW = (28, 30, 34), (52, 60, 76)
STATUS_RGB = {"erledigt": (110, 200, 130), "läuft": (255, 190, 70), "kommt noch": (140, 145, 155)}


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


def _box(img, box, scale: float, color, thick: int, label: str = "") -> None:
    x, y, w, h = (np.asarray(box) * scale).astype(int)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, thick, cv2.LINE_AA)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        x0, y0 = int(np.clip(x, 0, max(img.shape[1] - tw - 6, 0))), max(y - th - 7, 0)
        cv2.rectangle(img, (x0, y0), (x0 + tw + 6, y0 + th + 7), color, -1)
        cv2.putText(img, label, (x0 + 3, y0 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)


def draw_objects(img: np.ndarray, obj: ObjectTrack, i: int, scale: float) -> None:
    """Alle verfolgten Gegenstände in Bild i, mit Nummer wie in der Schrittliste (verschieden benannte: mit Namen)."""
    names = [str(o.get("name", "")) for o in obj.meta.get("objects") or []]
    tag = lambda k: str(k + 1) if k >= len(names) or not names[k] or names[k][-1].isdigit() else names[k]  # noqa: E731
    n = obj.obj_state.shape[1]
    held = [k for k in range(n) if obj.obj_state[i, k] == -1]
    grasps = [(s["t_grasp"], s["obj"]) for s in obj.meta.get("steps") or [] if s.get("t_grasp") is not None]
    soon = next((o for t, o in sorted(grasps) if t >= obj.t[i]), None) if not held else None
    seen = getattr(obj, "in_sight", None)  # inventory.in_sight: was gerade niemand sieht, bekommt keinen Kasten
    for k in sorted(range(n), key=lambda k: (k in held, k == soon)):  # das Wichtige zuletzt, also obenauf
        if seen is not None and k not in held and not seen[i, k]:
            continue
        color, thick, label = (CLOSED_RGB, 3, f"{tag(k)} in der Hand") if k in held else \
            (NEXT_RGB, 2, f"{tag(k)} als Nächstes") if k == soon else (REST_RGB, 1, tag(k))
        _box(img, obj.obj_boxes[i, k], scale, color, thick, label)


def _annotate(img, track: HandTrack, res: RetargetResult, i: int, obj: ObjectTrack | None = None) -> np.ndarray:
    scale = min(MAX_WIDTH, img.shape[1]) / img.shape[1]
    img = _resize(img, width=min(MAX_WIDTH, img.shape[1]))
    closed = bool(res.frame_closed[i])
    if obj is not None and i < len(obj) and obj.obj_state is not None:
        draw_objects(img, obj, i, scale)
    elif obj is not None and i < len(obj):
        x, y, w, h = (obj.boxes[i] * scale).astype(int)
        color = CLOSED_RGB if closed else NEXT_RGB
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


def _wrap(text: str, width: int, scale: float) -> list[str]:
    """Zeilenumbruch an Leerzeichen, sodass jede Zeile höchstens width Pixel breit ist."""
    lines = [""]
    for word in text.split():
        new = f"{lines[-1]} {word}".strip()
        if lines[-1] and cv2.getTextSize(new, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width:
            lines.append(word)
        else:
            lines[-1] = new
    return lines


def step_panel(steps: list[StepText], t: float, height: int) -> np.ndarray:
    """Tafel mit den verstandenen Schritten zur Videozeit t; passt nicht alles hinein, wird die Schrift kleiner und zuletzt
    nur der Ausschnitt um den laufenden (sonst nächsten) Schritt gezeigt."""
    k = height / 480
    width, pad = int(round(PANEL_WIDTH * k)), max(int(14 * k), 2)
    img = np.full((height, width, 3), PANEL_BG, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def put(text, x, y, scale, color):
        cv2.putText(img, text, (x, y), font, scale, color, 1, cv2.LINE_AA)

    put("Verstandene Schritte", pad, int(30 * k), 0.68 * k, (255, 255, 255))
    put("automatisch aus dem Video erkannt", pad, int(50 * k), 0.42 * k, STATUS_RGB["kommt noch"])
    top, room = int(64 * k), height - int(64 * k) - pad
    if not steps:
        put("Kein vollständiger Schritt erkannt.", pad, top + int(20 * k), 0.5 * k, (255, 255, 255))
        return img
    status = [s.status(t) for s in steps]
    for scale in (0.54 * k, 0.48 * k, 0.42 * k):
        row, gap = scale * 36, scale * 26
        blocks = [_wrap(f"{s.number}. {s.text}", width - 3 * pad, scale) for s in steps]
        heights = [int(row * (len(b) + 1) + gap) for b in blocks]
        if sum(heights) <= room:
            break
    first = 0
    now = next((i for i, x in enumerate(status) if x != "erledigt"), len(steps) - 1)
    while first < now and sum(heights[first:]) > room:  # Schritte davor ausblenden, bis der Rest passt
        first += 1
    y = top
    for i in range(first, len(steps)):
        if y + heights[i] > height and i > now:
            break
        color = STATUS_RGB[status[i]]
        if status[i] == "läuft":
            cv2.rectangle(img, (0, y), (width, y + heights[i] - int(gap / 2)), PANEL_NOW, -1)
        cv2.rectangle(img, (0, y), (max(int(5 * k), 1), y + heights[i] - int(gap / 2)), color, -1)
        for j, line in enumerate(blocks[i]):
            put(line, pad, int(y + row * (j + 0.85)), scale, (255, 255, 255) if status[i] == "läuft" else (195, 198, 205))
        put(f"{steps[i].times}  ·  {status[i]}", pad, int(y + row * (len(blocks[i]) + 0.85)), scale * 0.88, color)
        y += heights[i]
    return img


def write_comparison(
    track: HandTrack,
    res: RetargetResult,
    sim_frames: list,
    out: str | Path,
    video: str | Path | None,
    fps: float,
    obj: ObjectTrack | None = None,
    spec: TaskSpec | None = None,
) -> Path:
    """sim_frames: gerenderte Frames je Steuerschritt (inkl. Haltephase am Ende); spec: verstandene Schritte als Tafel."""
    steps = step_texts(spec) if spec is not None else None
    src_time = res.trajectory.extras["source_time"]
    valid_src = src_time[np.isfinite(src_time)]
    t_first, t_last = (valid_src[0], valid_src[-1]) if len(valid_src) else (track.t[0], track.t[-1])
    frames_iter = _source_frames(track, video)
    cur_i, cur_img = next(frames_iter)
    nxt = next(frames_iter, None)
    out_frames = []
    shown = res.trajectory.meta.get("scene") is not None
    h = sim_frames[0].shape[0]
    for k, sim in enumerate(sim_frames):
        st = src_time[k] if k < len(src_time) and np.isfinite(src_time[k]) else (t_first if k < len(src_time) // 2 else t_last)
        while nxt is not None and track.t[nxt[0]] <= st + 1e-6:
            cur_i, cur_img = nxt
            nxt = next(frames_iter, None)
        left = _resize(_annotate(cur_img.copy(), track, res, cur_i, obj), height=h)
        right = sim.copy()
        phase = "Anfahrt" if k < len(src_time) and not np.isfinite(src_time[k]) and st == t_first else ""
        _text(right, ["Simulation" + (f" ({phase})" if phase else "")] + ([] if shown else NO_SCENE))
        out_frames.append(np.hstack([left, right] + ([step_panel(steps, st, h)] if steps is not None else [])))
    return save_video(out_frames, out, fps=fps)
