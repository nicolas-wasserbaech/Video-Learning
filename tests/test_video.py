from dataclasses import replace

import numpy as np
import pytest

from vidlearn.paths import HAND_MODEL
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.rollout import run_trajectory
from vidlearn.video.geometry import Intrinsics, cam_to_table_rotation, lift_track, solve_translation
from vidlearn.video.hands import HandTrack
from vidlearn.video.retarget import RetargetConfig, detect_grip, retarget
from vidlearn.video.synthetic import make_synthetic_track


def _run_in_sim(res, task="pick_place"):
    env = TabletopEnv(task=task, max_steps=None)
    env.reset(seed=0, options=res.trajectory.meta["scene"])
    return run_trajectory(env, res.trajectory)


def _scene_offset(res):
    sc = res.trajectory.meta["scene"]
    cube = np.array(sc["cubes"]["red"][:2])
    goal = np.array(sc["goal"][:2]) if "goal" in sc else np.array(sc["cubes"]["blue"][:2])
    return goal - cube


# ------------------------------------------------------------------ Geometrie
def test_solve_translation_exact():
    K = Intrinsics.from_fov(1280, 720, 66)
    rng = np.random.default_rng(0)
    world = rng.normal(0, 0.04, (21, 3))
    T = np.array([0.1, -0.05, 0.8])
    uv = K.project(world + T)
    np.testing.assert_allclose(solve_translation(uv, world, K), T, atol=1e-9)


def test_cam_to_table_rotation():
    R = cam_to_table_rotation(30.0)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)
    np.testing.assert_allclose(R[:, 0], [0, 1, 0])  # Bild rechts = links aus Sicht der Person (+y)
    np.testing.assert_allclose(R[:, 2], [-np.cos(np.pi / 6), 0, -np.sin(np.pi / 6)], atol=1e-12)  # Blick zur Person, nach unten


def test_lift_track_reconstructs_synthetic_positions():
    track, truth = make_synthetic_track()
    lifted = lift_track(track, Intrinsics.from_fov(track.width, track.height, 66))
    rec = lifted.grasp_cam @ cam_to_table_rotation(30.0).T + truth["cam_pos"]
    np.testing.assert_allclose(rec, truth["grasp_table"], atol=1e-6)
    np.testing.assert_allclose(lifted.aperture, truth["aperture"], atol=1e-6)


# ------------------------------------------------------------------ Greiferkennung
def test_detect_grip_open_close_open():
    dt = 1 / 30
    a = np.r_[np.full(60, 0.10), np.full(90, 0.05), np.full(60, 0.10)]
    a = a + np.random.default_rng(0).normal(0, 0.003, len(a))
    closed, thr, *_ , note = detect_grip(a, dt, None, 0.25)
    assert note is None and 0.06 < thr < 0.09
    runs = np.flatnonzero(np.diff(closed.astype(int)))
    assert len(runs) == 2 and abs(runs[0] - 59) <= 2 and abs(runs[1] - 149) <= 2


def test_detect_grip_without_grasp():
    a = 0.07 + np.random.default_rng(0).normal(0, 0.002, 200)
    closed, *_, note = detect_grip(a, 1 / 30, None, 0.25)
    assert not closed.any() and note is not None


def test_detect_grip_ignores_closed_hand_at_start():
    a = np.r_[np.full(30, 0.04), np.full(60, 0.10), np.full(60, 0.05), np.full(60, 0.10)]
    closed, *_ = detect_grip(a, 1 / 30, None, 0.25)
    assert not closed[:90].any() and closed[95:145].all()


# ------------------------------------------------------------------ Retargeting end-to-end in der Simulation
@pytest.mark.parametrize(
    "kw",
    [
        {},
        dict(noise_px=2.0, noise_m=0.003, drop_rate=0.15, seed=1),
        dict(A=(0.0, 0.0, 0.025), B=(0.18, 0.05, 0.025), noise_px=2.0, noise_m=0.003, seed=2),  # Bewegung zur Kamera hin
        dict(pitch_deg=45.0, noise_px=2.0, seed=3),  # tatsächliche Neigung weicht von der Annahme (30°) ab
    ],
)
def test_synthetic_video_to_successful_pick_place(kw):
    """Nur aus der Handbahn: Die Entfernung aus der Handgröße (geometry.palm_depth) ist auf ~2 % genau, bei 0,9 m also auf gut 4 cm."""
    track, truth = make_synthetic_track(**kw)
    res = retarget(track, RetargetConfig())
    assert res.report["n_grasps"] == 1
    assert abs(res.report["t_grasp"] - 2.25) < 0.3 and abs(res.report["t_release"] - 5.4) < 0.3
    np.testing.assert_allclose(_scene_offset(res), (truth["B"] - truth["A"])[:2], atol=0.045)
    assert _run_in_sim(res).success


def _with_boxes(track, truth, cfg, closed):
    """Retargeting wie in der Pipeline: Lagen aus den Bildboxen des Gegenstands, Maßstab aus Hand und Box."""
    from vidlearn.video.pipeline import step_places

    obj = replace(truth["object_track"], state=np.where(closed, -1, 0))
    cams = [_cam_estimate(truth["K"], R) for R, _ in truth["cameras"]]
    return retarget(track, cfg, closed_override=closed, shots=truth.get("shots"), cameras=cams,
                    places=step_places(track, obj, None, truth.get("shots")))  # fmt: skip


@pytest.mark.parametrize("kw", [{}, dict(noise_px=2.0, noise_m=0.003, drop_rate=0.15, seed=1), dict(pitch_deg=45.0, noise_px=2.0, seed=3)])
def test_places_come_from_the_boxes_on_the_table(kw):
    """Mit den Bildboxen des Gegenstands stimmen Kamerahöhe (hier 0,9 m · sin der Neigung) und Abstand Greifen → Ablegen auf 1 cm."""
    track, truth = make_synthetic_track(**kw)
    res = _with_boxes(track, truth, RetargetConfig(), (track.t >= 2.5) & (track.t <= 5.2))
    np.testing.assert_allclose(_scene_offset(res), (truth["B"] - truth["A"])[:2], atol=0.01)
    assert abs(res.frame["shots"][0]["offset"][2] - truth["cameras"][0][1][2]) < 0.03 and _run_in_sim(res).success


def test_squeezed_3d_hand_does_not_shrink_the_scene():
    """MediaPipes 3D-Hand ist bei Griffen von oben gestaucht (hier auf die Hälfte). Bisher schrumpfte die Szene mit; die Bildpunkte sind richtig."""
    track, truth = make_synthetic_track()
    track.world_lm[:] *= 0.5
    res = _with_boxes(track, truth, RetargetConfig(), (track.t >= 2.5) & (track.t <= 5.2))
    np.testing.assert_allclose(_scene_offset(res), (truth["B"] - truth["A"])[:2], atol=0.015)


def test_robot_is_never_asked_to_move_faster_than_it_can():
    """Schnelle Stücke der Handbahn dauern länger, statt den Arm abzuhängen; jeder Schritt behält seine Videozeit."""
    from vidlearn.video.retarget import MAX_SPEED

    track, truth = make_synthetic_track()
    track.t[:] *= 0.25  # viermal so schnell
    res = _with_boxes(track, truth, RetargetConfig(), (track.t >= 0.625) & (track.t <= 1.3))
    step = np.linalg.norm(np.diff(res.trajectory.actions[:, :3], axis=0), axis=1)
    src = res.trajectory.extras["source_time"]
    assert step.max() <= MAX_SPEED * res.trajectory.dt * 1.05 and (np.diff(src[np.isfinite(src)]) >= -1e-9).all()


def test_synthetic_video_stack():
    track, _ = make_synthetic_track(noise_px=1.0, seed=4)
    res = retarget(track, RetargetConfig(task="stack"))
    assert set(res.trajectory.meta["scene"]["cubes"]) == {"red", "blue"}
    assert _run_in_sim(res, task="stack").success


def test_trajectory_structure_and_source_time():
    track, _ = make_synthetic_track()
    res = retarget(track, RetargetConfig(time_scale=1.5, grip_pause=0.5))
    traj = res.trajectory
    assert traj.control_mode == "ee_abs" and traj.dt == pytest.approx(0.05)
    st = traj.extras["source_time"]
    assert len(st) == len(traj) and np.isnan(st[0])  # Anfahrt aus der Home-Pose hat keine Videozeit
    finite = st[np.isfinite(st)]
    assert np.all(np.diff(finite) >= -1e-9) and finite[-1] == pytest.approx(track.t[-1], abs=0.05)
    np.testing.assert_allclose(traj.actions[0, :3], [0.307, 0.0, 0.487], atol=0.01)  # startet in der Home-Pose
    assert set(np.unique(traj.actions[:, 7])) <= {0.0, 1.0}


def test_hand_track_roundtrip(tmp_path):
    track, _ = make_synthetic_track(drop_rate=0.2)
    loaded = HandTrack.load(track.save(tmp_path / "h.npz"))
    np.testing.assert_array_equal(loaded.valid, track.valid)
    np.testing.assert_array_equal(loaded.image_lm, track.image_lm)
    assert loaded.meta == track.meta and loaded.fps == track.fps


def test_too_few_detections_raises():
    track, _ = make_synthetic_track()
    track.valid[5:] = False
    with pytest.raises(ValueError):
        retarget(track)


def test_preview_and_comparison_videos(tmp_path):
    from vidlearn.video.preview import write_comparison, write_preview

    track, _ = make_synthetic_track()
    res = retarget(track)
    assert write_preview(track, res, tmp_path / "p.mp4").stat().st_size > 1000
    sim_frames = [np.zeros((120, 160, 3), np.uint8)] * (len(res.trajectory) + 5)
    assert write_comparison(track, res, sim_frames, tmp_path / "c.mp4", None, fps=20).stat().st_size > 1000


def test_comparison_shows_understood_steps_beside_the_simulation(tmp_path):
    import cv2

    from vidlearn.task.spec import SpecObject, SpecStep, TaskSpec
    from vidlearn.video.preview import PANEL_WIDTH, write_comparison

    track, truth = make_synthetic_track()
    res = retarget(track)
    spec = TaskSpec([SpecObject("toy cube")], [SpecStep(0, 1.0, 2.0)])
    sim_frames = [np.zeros((480, 640, 3), np.uint8)] * 5
    size = []
    for name, kw in (("ohne", {}), ("mit", {"spec": spec})):
        cap = cv2.VideoCapture(str(write_comparison(track, res, sim_frames, tmp_path / f"{name}.mp4", None, fps=20, **kw)))
        size.append(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()
    assert abs(size[1] - size[0] - PANEL_WIDTH) <= 1  # gerade Bildbreite für H.264


@pytest.mark.skipif(not HAND_MODEL.exists(), reason="Handmodell fehlt (scripts/setup_assets.py)")
def test_mediapipe_runs_on_video_without_hands(tmp_path):
    import imageio.v2 as imageio

    from vidlearn.video.hands import extract_hand_track

    path = tmp_path / "empty.mp4"
    imageio.mimwrite(path, [np.full((240, 320, 3), 128, np.uint8)] * 10, fps=10, macro_block_size=1)
    track = extract_hand_track(path, progress=False)
    assert len(track) == 10 and not track.valid.any()


# ------------------------------------------------------------------ Objektbasierte Greiferkennung
def test_grip_from_object_matches_truth():
    from vidlearn.video.interaction import grip_from_object

    track, truth = make_synthetic_track(noise_px=1.0, seed=2)
    g = grip_from_object(track, truth["object_track"])
    assert len(g.segments) == 1
    start, end, disp = g.segments[0]
    assert abs(start - 2.5) < 0.2 and abs(end - 5.2) < 0.2 and disp > 1.0


def test_grip_from_object_ignores_resting_object():
    from vidlearn.video.interaction import grip_from_object
    from vidlearn.video.objects import ObjectTrack

    track, truth = make_synthetic_track()
    o = truth["object_track"]
    still = ObjectTrack(o.t, o.frame_idx, o.valid, np.repeat(o.boxes[:1], len(o), 0), o.width, o.height, o.fps)
    still.boxes[:, :2] += np.random.default_rng(0).normal(0, 1.0, (len(o), 2))  # Tracker-Rauschen
    g = grip_from_object(track, still)
    assert not g.closed.any() and g.segments == []


def test_resting_object_xy_with_two_moves():
    from vidlearn.video.retarget import resting_object_xy

    r = np.zeros((10, 3))
    r[:, 0] = np.arange(10)
    out = resting_object_xy(r, [(2, 4), (6, 8)])
    assert np.all(out[:2, 0] == 2) and np.isnan(out[2:4]).all()
    assert np.all(out[4:6, 0] == 4) and np.isnan(out[6:8]).all() and np.all(out[8:, 0] == 8)


def test_object_grip_whole_hand_grasp_in_sim():
    """Greifen nur am Objekt erkennbar (Fingeröffnung bleibt konstant, wie beim Griff mit der ganzen Hand)."""
    from vidlearn.video.interaction import grip_from_object

    track, truth = make_synthetic_track(noise_px=1.0, seed=3)
    track.world_lm[:] = track.world_lm[0]  # Handform konstant → Daumen-Zeigefinger-Abstand ändert sich nicht
    assert retarget(track).report["n_grasps"] == 0
    res = retarget(track, closed_override=grip_from_object(track, truth["object_track"]).closed, grip_source="Objekt")
    assert res.report["n_grasps"] == 1
    assert _run_in_sim(res).success


def test_clearance_funnel_prevents_pushing_on_side_approach():
    from vidlearn.video.interaction import grip_from_object

    track, truth = make_synthetic_track(side_approach=True, noise_px=1.0, seed=5)
    closed = grip_from_object(track, truth["object_track"]).closed
    with_funnel = retarget(track, RetargetConfig(clearance=True), closed_override=closed)
    without = retarget(track, RetargetConfig(clearance=False), closed_override=closed)
    assert _run_in_sim(with_funnel).success
    assert not _run_in_sim(without).success  # Greifer schiebt den Würfel beim seitlichen Anfahren weg


def test_find_and_track_object_in_rendered_video(tmp_path):
    from vidlearn.video.interaction import grip_from_object
    from vidlearn.video.objects import find_moved_object, track_object
    from vidlearn.video.synthetic import render_synthetic_video

    track, truth = make_synthetic_track(pitch_deg=60, width=640, height=360, noise_px=0.5, seed=2)
    path = tmp_path / "syn.mp4"
    render_synthetic_video(track, truth, path, scale=1.0)
    found = find_moved_object(path, track)
    assert found is not None
    box, t_init, _ = found
    true_box = truth["object_track"].boxes[0]
    assert np.linalg.norm((np.array(box[:2]) + np.array(box[2:]) / 2) - (true_box[:2] + true_box[2:] / 2)) < 8
    obj = track_object(path, box, t_init, progress=False)
    assert np.median(np.linalg.norm(obj.centers - truth["object_track"].centers, axis=1)) < 4
    g = grip_from_object(track, obj)
    assert len(g.segments) == 1 and abs(g.segments[0][0] - 2.5) < 0.25 and abs(g.segments[0][1] - 5.2) < 0.25


# ------------------------------------------------------------------ Objekterkennung per Prompt (ohne echtes Modell)
class _FakeDetector:
    """Liefert pro Aufruf die wahre Würfelbox des nächsten Frames (außer in Verdeckungslücken) plus ein Störobjekt."""

    def __init__(self, boxes, gaps=(), distractor=(40.0, 40.0, 30.0, 30.0), static_first=None):
        self.boxes, self.gaps, self.distractor, self.i = boxes, gaps, distractor, 0
        self.static_first = static_first  # für die Kandidatensuche: immer Frame 0 liefern

    def detect(self, rgb):
        from vidlearn.video.detector import Detection

        i = 0 if self.static_first else self.i
        self.i += 1
        dets = [Detection(self.distractor, 0.9, "cube")]
        if not any(a <= i < b for a, b in self.gaps):
            dets.append(Detection(tuple(float(v) for v in self.boxes[i]), 0.6, "cube"))
        return dets


def test_prompt_candidates_pick_object_near_hand(tmp_path):
    from vidlearn.video.objects import find_object_by_prompt
    from vidlearn.video.synthetic import render_synthetic_video

    track, truth = make_synthetic_track(pitch_deg=60, width=640, height=360, seed=2)
    path = tmp_path / "syn.mp4"
    render_synthetic_video(track, truth, path, scale=1.0)
    boxes = truth["object_track"].boxes
    found = find_object_by_prompt(path, track, _FakeDetector(boxes, static_first=True))
    assert found is not None
    np.testing.assert_allclose(found[0], boxes[0], atol=1e-3)  # Würfel statt (höher bewertetem) Störobjekt


def test_detect_and_bridge_tracking(tmp_path):
    """CSRT verfolgt, der (Fake-)Detektor bestätigt; eine Erkennungslücke (verdeckt) wird vom Tracker überbrückt."""
    from vidlearn.video.interaction import grip_from_object
    from vidlearn.video.objects import track_object_detect
    from vidlearn.video.synthetic import render_synthetic_video

    track, truth = make_synthetic_track(pitch_deg=60, width=640, height=360, seed=2)
    path = tmp_path / "syn.mp4"
    render_synthetic_video(track, truth, path, scale=1.0)
    boxes = truth["object_track"].boxes
    gap = (90, 110)  # 3,0–3,7 s: Objekt während des Tragens nicht erkannt (Hand verdeckt)
    obj = track_object_detect(path, _FakeDetector(boxes, gaps=[gap]), boxes[0], 0.0, progress=False)
    assert not obj.detected[gap[0] : gap[1]].any()  # in der Lücke nichts bestätigt …
    assert obj.detected[: gap[0]].mean() > 0.9 and obj.detected[gap[1] :].mean() > 0.9  # … sonst fast immer
    err = np.linalg.norm(obj.centers - truth["object_track"].centers, axis=1)
    assert np.median(err) < 3.0 and err.max() < 10.0  # CSRT folgt dem Würfel, auch durch die Lücke
    assert obj.valid.all()
    g = grip_from_object(track, obj)
    assert len(g.segments) == 1 and abs(g.segments[0][0] - 2.5) < 0.25 and abs(g.segments[0][1] - 5.2) < 0.25


def test_tracker_reseeded_from_detection_after_drift(tmp_path):
    """Startet der Tracker auf der falschen Stelle, korrigiert ihn die (Fake-)Erkennung nach wenigen Frames."""
    from vidlearn.video.objects import track_object_detect
    from vidlearn.video.synthetic import render_synthetic_video

    track, truth = make_synthetic_track(pitch_deg=60, width=640, height=360, seed=2)
    path = tmp_path / "syn.mp4"
    render_synthetic_video(track, truth, path, scale=1.0)
    boxes = truth["object_track"].boxes
    wrong = boxes[0] + np.array([40.0, 0.0, 0.0, 0.0])  # 40 px daneben (≈ 1,5 Objektgrößen, innerhalb des Suchfensters)
    obj = track_object_detect(path, _FakeDetector(boxes), wrong, 0.0, progress=False)
    err = np.linalg.norm(obj.centers - truth["object_track"].centers, axis=1)
    assert err[0] > 20 and err[15:].max() < 6.0  # anfangs falsch, nach spätestens reseed_after Frames korrigiert


def test_opencv_contrib_tracker_available():
    """Ultralytics installiert opencv-python, das die Contrib-Variante (CSRT) überschreiben kann – siehe setup.ps1."""
    import cv2

    assert hasattr(cv2, "TrackerCSRT")


# ------------------------------------------------------------------ Objektzustände (Viterbi mit physikalischen Regeln)
def _synthetic_detections(track, truth, distractor_offset=(1.8, 0.0), distractor_mix=0.45, seed=0):
    """Erkennungen wie im Figur-Video: Objekt bei A sichtbar, beim Tragen verdeckt (nur kurz an der Hand sichtbar),
    danach bei B mit anderem Seitenverhältnis; dazu ein ruhendes Störobjekt neben B, farblich ähnlich."""
    from vidlearn.video.object_states import N_HIST, FrameDetections

    rng = np.random.default_rng(seed)
    obj = truth["object_track"]
    size = float(np.median(np.sqrt(obj.boxes[:, 2] * obj.boxes[:, 3])))
    h_obj = rng.dirichlet(np.ones(N_HIST) * 0.3).astype(np.float32)
    h_final = (0.75 * h_obj + 0.25 * rng.dirichlet(np.ones(N_HIST))).astype(np.float32)
    h_dist = ((1 - distractor_mix) * h_obj + distractor_mix * rng.dirichlet(np.ones(N_HIST) * 0.3)).astype(np.float32)
    B_box = obj.boxes[-1]
    final_box = np.array([B_box[0] + 0.2 * size, B_box[1] - 0.3 * size, 0.6 * B_box[2], 1.6 * B_box[3]])  # "steht"
    dist_box = B_box + np.array([distractor_offset[0] * size, distractor_offset[1] * size, 0, 0])
    rows = []
    for i, t in enumerate(track.t):
        if t < 2.4:
            rows.append((i, obj.boxes[i], 0.5, h_obj))
        elif t < 5.2:
            if 3.0 < t < 3.2:  # kurz in der Hand sichtbar
                rows.append((i, obj.boxes[i], 0.2, h_obj))
        elif t > 5.6:
            rows.append((i, final_box, 0.4, h_final))
        rows.append((i, dist_box, 0.6, h_dist))  # Störobjekt durchgehend
    fr = np.array([r[0] for r in rows])
    box = np.array([r[1] for r in rows], float)
    center = box[:, :2] + box[:, 2:] / 2
    dets = FrameDetections(track.t.copy(), fr, box, center, np.array([r[2] for r in rows]), np.zeros(len(rows), int),
                           np.array([r[3] for r in rows]), {"prompts": ["x"], "start": 0.0, "end": None, "stride": 1})  # fmt: skip
    return dets, final_box, dist_box


def test_object_states_follow_object_not_distractor():
    from vidlearn.video.object_states import hist_distance, track_object_states

    track, truth = make_synthetic_track(pitch_deg=60, width=640, height=360, seed=2)
    dets, final_box, dist_box = _synthetic_detections(track, truth)
    h0 = dets.hist[0]
    assert 0.3 < hist_distance(h0, dets.hist[dets.score == 0.6][0]) < 0.55  # Störobjekt liegt unter der Farbgrenze
    res = track_object_states(dets, track, (640, 360), 30.0)
    assert res is not None
    kinds = [e[0] for e in res.events]
    assert kinds == ["greifen", "loslassen"]
    # rohe Viterbi-Zeiten (ohne refine_events, das Videobilder braucht): Wahrheit 2,5 s / 5,2 s, ±0,7 s
    assert 2.0 < res.events[0][1] < 3.2 and 4.5 < res.events[1][1] < 5.9
    np.testing.assert_allclose(res.track.boxes[-1], final_box, atol=1e-6)  # stehendes Objekt, nicht das Störobjekt
    closed = res.track.state == -1
    t = track.t
    assert closed[(t > 3.2) & (t < 4.5)].all() and not closed[t < 2.0].any() and not closed[t > 6.0].any()


def test_object_states_reject_place_seen_only_with_hand():
    """Ein Ort, an dem das Objekt nur zusammen mit der Hand gesehen wird (Hand hält es in der Luft), ist kein Ablageort."""
    from vidlearn.video.object_states import FrameDetections, track_object_states

    track, truth = make_synthetic_track(pitch_deg=60, width=640, height=360, seed=2)
    dets, final_box, _ = _synthetic_detections(track, truth, distractor_offset=(6.0, 6.0))
    obj = truth["object_track"]
    hover = (track.t > 3.5) & (track.t < 4.3)  # Hand "schwebt" mit dem Objekt: Erkennungen ortsfest an der Hand
    i0 = int(np.flatnonzero(hover)[0])
    extra_fr = np.flatnonzero(hover)
    extra_box = np.repeat(obj.boxes[i0][None], len(extra_fr), 0)
    dets = FrameDetections(
        dets.t, np.r_[dets.frame, extra_fr], np.r_[dets.box, extra_box], np.r_[dets.center, extra_box[:, :2] + extra_box[:, 2:] / 2],
        np.r_[dets.score, np.full(len(extra_fr), 0.5)], np.r_[dets.label, np.zeros(len(extra_fr), int)],
        np.r_[dets.hist, np.repeat(dets.hist[:1], len(extra_fr), 0)], dets.meta,
    )  # fmt: skip
    res = track_object_states(dets, track, (640, 360), 30.0)
    assert [e[0] for e in res.events] == ["greifen", "loslassen"]
    np.testing.assert_allclose(res.track.boxes[-1], final_box, atol=1e-6)


def test_object_states_short_shot():
    """Einstellung kürzer als das Verdeckungsfenster (±1 s) – darf nicht abstürzen (Video_15: 1,2-s-Einstellung)."""
    from vidlearn.video.object_states import _slice_dets, _slice_hand, track_object_states

    track, truth = make_synthetic_track(pitch_deg=60, width=640, height=360, seed=2)
    dets, _, _ = _synthetic_detections(track, truth)
    res = track_object_states(_slice_dets(dets, 0, 35), _slice_hand(track, 0, 35), (640, 360), 30.0)
    assert res is None or len(res.track) == 35


def test_truncated_hand_depth_is_interpolated():
    """Hand am Bildrand abgeschnitten → kleiner gemessen → falsche Tiefe. Retargeting darf dort nicht 'abstürzen'."""
    from vidlearn.video.interaction import grip_from_object

    track, truth = make_synthetic_track(noise_px=0.5, seed=7)
    closed = grip_from_object(track, truth["object_track"]).closed
    clean = retarget(track, closed_override=closed)
    bad = (track.t > 3.6) & (track.t < 4.2)  # während des Tragens
    track.world_lm[bad] *= 0.6  # Hand wirkt kleiner → weiter weg
    track.image_lm[bad, 20, 0] = 0.0  # ein Landmark am linken Bildrand
    res = retarget(track, closed_override=closed)
    z_clean, z = clean.trajectory.actions[:, 2], res.trajectory.actions[:, 2]
    n = min(len(z), len(z_clean))
    assert np.max(np.abs(z[:n] - z_clean[:n])) < 0.02  # ohne Korrektur: Sturz um viele cm
    assert any("abgeschnitten" in w for w in res.report["warnings"]) or bad.mean() <= 0.1


# ------------------------------------------------------------------ Kamerageometrie (Meilenstein 2)
def _geometry_ready() -> bool:
    from vidlearn.video.camera import geometry_available

    return geometry_available()


@pytest.mark.parametrize("pitch", [20.0, 45.0, 70.0, 90.0])
def test_table_rotation_matches_pitch_convention(pitch):
    """Allgemeine Drehung aus Normale + Vorwärtsrichtung entspricht der bisherigen Neigungs-Konvention."""
    from vidlearn.video.camera import pitch_roll, table_rotation

    R_old = cam_to_table_rotation(pitch)  # Kamera → Tisch
    normal, forward = R_old[2], R_old[0]  # Tisch-oben und Tisch-x im Kameraframe
    np.testing.assert_allclose(table_rotation(normal, forward), R_old, atol=1e-9)
    assert pitch_roll(normal)[0] == pytest.approx(pitch, abs=1e-6)


def _table_view(pitch, yaw, w=640, h=360, f=500.0):
    """Bild und Punktwolke eines Tisches mit einem Brett, dessen Kanten um `yaw` gegen die Blickrichtung der Kamera gedreht sind."""
    import cv2

    R = cam_to_table_rotation(pitch)  # Kamera → Tisch (Tisch-x zur Kamera hin)
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u)], -1)
    down = rays @ R[2]
    pts = np.where((down < -0.05)[..., None], rays * (-1.0 / np.minimum(down, -0.05))[..., None], np.nan)  # Tisch 1 unter der Kamera
    mid = pts[int(0.55 * h), w // 2]
    corners = [mid + a * (c * R[0] + s * R[1]) + b * (-s * R[0] + c * R[1]) for a, b in ((-0.25, -0.4), (-0.25, 0.4), (0.25, 0.4), (0.25, -0.4))]
    img = np.full((h, w, 3), 90, np.uint8)
    cv2.fillPoly(img, [np.array([[p[0] / p[2] * f + w / 2, p[1] / p[2] * f + h / 2] for p in corners]).round().astype(int)], (210, 190, 150))
    return img, np.nan_to_num(pts, nan=1e3), np.isfinite(pts).all(-1), K, R


@pytest.mark.parametrize("pitch,yaw", [(65, 0), (45, 20), (30, -25)])
def test_room_direction_comes_from_the_table_edges(pitch, yaw):
    """Die Hand zeigt schräg über den Tisch (12° daneben) – die Szene richtet sich trotzdem nach den Kanten auf dem Tisch."""
    from vidlearn.video.camera import align_forward, table_axis, table_edges

    img, pts, valid, K, R = _table_view(pitch, yaw)
    edges = table_edges(img, pts, valid, K, R[2], 1.0)
    assert len(edges) >= 3
    a = np.radians(yaw + 12)
    arm = np.cos(a) * R[0] + np.sin(a) * R[1]
    angle, share = table_axis(edges)
    forward, turned = align_forward(R[2], arm, angle)
    assert share > 0.8 and abs(abs(turned) - 12) < 2
    expect = np.cos(np.radians(yaw)) * R[0] + np.sin(np.radians(yaw)) * R[1]
    assert np.degrees(np.arccos(np.clip(forward @ expect, -1, 1))) < 2


def test_planes_vote_for_the_table():
    """Drei Bilder sehen den Tisch, eines nur einen Arm: Die Mehrheit zählt, nicht die einzelne Ebene mit den meisten Punkten. Eine seitlich
    kippende Ebene wiegt weniger als eine aufrechte."""
    from vidlearn.video.camera import consensus, plausible_normal, upright

    table = cam_to_table_rotation(40)[2]
    tilt = lambda deg: np.array([np.sin(np.radians(deg)), *(np.cos(np.radians(deg)) * table[1:])])  # noqa: E731
    n, agree = consensus([tilt(1), tilt(-2), tilt(2), tilt(35)], [0.6, 0.5, 0.6, 0.95])
    assert agree.tolist() == [True, True, True, False]
    assert np.degrees(np.arccos(n @ table)) < 2
    assert upright(tilt(1)) > 0.95 and upright(tilt(20)) < 0.02
    assert not plausible_normal([0.0, -0.9, 0.4])  # Kamera schaut nach oben


def test_scene_faces_away_from_the_person():
    """Alle Einstellungen einer Kamera sagen zusammen, wo die Person sitzt. Die Tischachsen bleiben: gedreht wird nur um 90°-Schritte."""
    from vidlearn.video.camera import CameraEstimate, face_person

    track, _ = make_synthetic_track(pitch_deg=35)
    R = cam_to_table_rotation(35)
    turn = lambda deg: np.array([[np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0], [-np.sin(np.radians(deg)), np.cos(np.radians(deg)), 0], [0, 0, 1]])  # noqa: E731
    make = lambda deg, axis: CameraEstimate(980, 980, 640, 360, R[2].tolist(), 0.9, (turn(deg) @ R).tolist(), 35, 0, 66, [0.0], 0.9, axis=axis)  # noqa: E731
    angle = lambda c: np.degrees(np.arctan2(c.rotation[0] @ R[1], c.rotation[0] @ R[0]))  # noqa: E731
    ranges = [(0, len(track) // 2), (len(track) // 2, len(track))]
    for wrong in (8, 98, -172, -82):  # Tisch 8° gegen die Hand gedreht, Seite beliebig falsch
        cam = face_person(make(wrong, [0.0, 0.7]), None, track, ranges)
        assert angle(cam) == pytest.approx(8, abs=0.1)
        assert cam.axis[1] == 0.7
    assert abs(angle(face_person(make(60, None), None, track, ranges))) < 10  # keine Kanten: Richtung der Hand


def test_body_shows_where_the_person_sits(monkeypatch):
    """Die Hand zeigt nach unten, der Arm kommt von rechts ins Bild: Der Körper sagt, dass die Person rechts sitzt."""
    from types import SimpleNamespace

    from vidlearn.video import camera
    from vidlearn.video.geometry import Intrinsics, lift_track

    track, _ = make_synthetic_track(pitch_deg=80)
    W, H = track.width, track.height
    K = Intrinsics(900, 900, W / 2, H / 2)
    monkeypatch.setattr(camera, "_read_frame", lambda video, t: np.zeros((H, W, 3), np.uint8))

    class Flat:  # alles liegt auf einer Wand 1 m vor der Kamera
        def infer(self, rgb):
            u, v = np.meshgrid(np.arange(0, W, 4), np.arange(0, H, 4))
            return np.stack([(u - W / 2) / 900, (v - H / 2) / 900, np.ones(u.shape)], -1), np.ones(u.shape, bool), None

    def arm(rgb):  # Unterarm vom Handgelenk bis zum rechten Bildrand
        i = arm.frames.pop(0)
        x, y = track.image_lm[i, 0, :2] * [W, H]
        return [SimpleNamespace(score=0.9, polygon=np.array([[x - 60, y - 60], [W, y - 60], [W, y + 60], [x - 60, y + 60]]))]

    idx = np.flatnonzero(track.valid)
    arm.frames = list(idx[np.linspace(0, len(idx) - 1, camera.BODY_FRAMES + 2).astype(int)[1:-1]])
    basis = (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    d = camera.body_direction(Flat(), SimpleNamespace(detect=arm), "x", track, [lift_track(track, K)], [(0, len(track))], (0, 0, W, H), basis)
    assert d[0] < -0.2 and abs(d[1]) < 0.5 * abs(d[0]) and np.linalg.norm(d) <= 1
    none = camera.body_direction(Flat(), SimpleNamespace(detect=lambda rgb: []), "x", track, [lift_track(track, K)], [(0, len(track))], (0, 0, W, H), basis)
    assert np.allclose(none, 0)


def test_content_box_finds_pillarboxed_insert():
    """Eingeblendete Hochkant-Aufnahme: schwarze Seitenbalken (mit 5-px-Schnittartefakt am Rand) werden erkannt."""
    from vidlearn.video.camera import content_box

    rng = np.random.default_rng(0)
    frames = []
    for _ in range(5):
        f = np.zeros((1080, 1920, 3), np.uint8)
        f[:, 658:1262] = rng.integers(40, 255, (1080, 604, 3))
        f[:, 1915:] = 140  # heller Streifen am rechten Rand
        frames.append(f)
    frames[0][:, :] = 120  # ein Bild vom Schnittrand (Vollbild) ändert nichts
    assert content_box(frames) == (658, 0, 1262, 1080)
    full = [rng.integers(0, 255, (720, 1280, 3)).astype(np.uint8) for _ in range(3)]
    full[0][:, :20] = 0  # dunkler Rand, kein Balken
    assert content_box(full) == (0, 0, 1280, 720)


def test_fit_plane_with_outliers():
    from vidlearn.video.camera import fit_plane

    rng = np.random.default_rng(0)
    n_true = np.array([0.0, -0.6, -0.8])
    c_true = 0.5
    xy = rng.uniform(-0.3, 0.3, (2000, 2))
    u = np.cross(n_true, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n_true, u)
    pts = -c_true * n_true + xy[:, :1] * u + xy[:, 1:] * v + rng.normal(0, 0.002, (2000, 3))
    pts[:400] += rng.uniform(-0.2, 0.2, (400, 3))  # 20 % Ausreißer (Objekte, Hand)
    n, c, ratio = fit_plane(pts)
    assert np.degrees(np.arccos(np.clip(n @ n_true, -1, 1))) < 1.0
    assert c == pytest.approx(c_true, abs=0.01) and ratio > 0.7


def test_retarget_with_camera_estimate_equals_pitch_path():
    """Mit einer (hier exakten) Kameraschätzung liefert retarget dasselbe wie mit der passenden Neigung."""
    from vidlearn.video.camera import CameraEstimate
    from vidlearn.video.interaction import grip_from_object

    track, truth = make_synthetic_track(pitch_deg=45.0, noise_px=0.5, seed=4)
    closed = grip_from_object(track, truth["object_track"]).closed
    K = Intrinsics.from_fov(track.width, track.height, 66.0)
    R = cam_to_table_rotation(45.0)
    cam = CameraEstimate(K.fx, K.fy, K.cx, K.cy, R[2].tolist(), 0.9, R.tolist(), 45.0, 0.0, 66.0, [0.0], 1.0)
    a = retarget(track, RetargetConfig(pitch_deg=45.0), closed_override=closed)
    b = retarget(track, RetargetConfig(), closed_override=closed, camera=cam)
    np.testing.assert_allclose(a.trajectory.actions, b.trajectory.actions, atol=1e-6)
    assert "automatisch" in b.report["camera"]


@pytest.mark.skipif(not _geometry_ready(), reason="MoGe nicht installiert (Extra [geometry])")
def test_pitch_estimation_on_rendered_scene():
    """MuJoCo-Szene aus Kameras bekannter Neigung rendern; Schätzung auf ±6° genau (Tisch mit Textur – auf einer
    völlig strukturlosen Fläche fehlen jegliche Perspektivhinweise)."""
    import mujoco

    from vidlearn.sim.env import TabletopEnv
    from vidlearn.video.camera import GeometryEstimator, pitch_roll, plane_from_image

    env = TabletopEnv(task="pick_place")
    env.reset(seed=0, options={"cubes": {"red": [0.48, 0.0, 0.0], "blue": [0.62, 0.25, 0.0]}, "goal": [0.4, 0.2, 0.0]})
    m = env.model
    m.geom_matid[m.geom("table").id] = m.material("floor_mat").id
    renderer = mujoco.Renderer(m, 480, 640)
    f = 240 / np.tan(np.radians(m.vis.global_.fovy / 2))
    est = GeometryEstimator()
    for pitch in (20, 50, 80):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.48, 0.0, 0.025]
        cam.distance, cam.azimuth, cam.elevation = 0.7, 180, -pitch
        renderer.update_scene(env.data, camera=cam)
        s = f * 0.05 / 0.7 * 1.6
        res = plane_from_image(est, renderer.render().copy(), (320 - s / 2, 240 - s / 2, s, s))
        assert abs(pitch_roll(res[0])[0] - pitch) < 6.0


@pytest.mark.skipif(not _geometry_ready(), reason="MoGe nicht installiert (Extra [geometry])")
def test_geometry_model_loads_offline(monkeypatch):
    """MoGe-Gewichte kommen aus dem lokalen Zwischenspeicher – keine Anfrage an den Hub (wie SAM, DINOv2, VLM)."""
    import socket

    from vidlearn.video.camera import MODEL_DIR, GeometryEstimator

    if not any((MODEL_DIR / "moge").rglob("model.pt")):
        pytest.skip("MoGe-Gewichte nicht geladen (scripts/setup_assets.py)")

    def no_net(*a, **k):
        raise RuntimeError("Netzzugriff verboten")

    monkeypatch.setattr(socket, "create_connection", no_net)
    monkeypatch.setattr(socket.socket, "connect", no_net)
    import moge.model.v2 as mv2

    calls = []
    real = mv2.hf_hub_download
    monkeypatch.setattr(mv2, "hf_hub_download", lambda *a, **k: calls.append(k.get("local_files_only")) or real(*a, **k))
    GeometryEstimator(device="cpu")
    assert calls == [True]  # nur lokal (ohne local_files_only fragt hf_hub_download am Hub nach einer neueren Version)


# ------------------------------------------------------------------ Schnitte (Meilenstein 3)
def _cam_estimate(K, R):
    from vidlearn.video.camera import CameraEstimate, pitch_roll

    pitch, roll = pitch_roll(R[2])
    return CameraEstimate(K.fx, K.fy, K.cx, K.cy, R[2].tolist(), 1.0, R.tolist(), pitch, roll, 66.0, [0.0], 1.0)


@pytest.mark.parametrize("t_cut", [1.5, 3.6, 6.0])  # Schnitt vor dem Greifen, beim Tragen, nach dem Ablegen
def test_cut_between_camera_views_gives_same_trajectory(t_cut):
    """Gleiche Bewegung, ab t_cut aus einer zweiten Kamera (70° statt 30° Neigung) gefilmt: Mit je einer Kamera pro
    Einstellung entsteht im Tischframe dieselbe Roboterbahn wie ohne Schnitt. (Die zweite Kamera ist so weit weg,
    dass die Hand im Bild bleibt – sonst greift gewollt die Tiefen-Interpolation für abgeschnittene Hände.)"""
    t_rel = lambda tr: tr.t  # noqa: E731
    ref_track, ref = make_synthetic_track(noise_px=0.5, seed=6)
    cut_track, cut = make_synthetic_track(noise_px=0.5, seed=6, second_camera=(t_cut, 70.0, 0.9))
    closed = (t_rel(ref_track) >= 2.5) & (t_rel(ref_track) <= 5.2)
    # Gleiche Glättung in alle Richtungen: Normalerweise wird die (verrauschtere) Tiefe stärker geglättet – "Tiefe"
    # ist aber je Kamera eine andere Raumrichtung, das würde die beiden Bahnen gewollt unterschiedlich machen.
    cfg = RetargetConfig(smooth_depth=0.04)
    a, b = _with_boxes(ref_track, ref, cfg, closed), _with_boxes(cut_track, cut, cfg, closed)
    assert b.report["shots"] == 2
    at = np.arange(0.0, 6.7, 0.05)  # (gleiche Videozeit vergleichen: schnelle Stücke werden gestreckt)
    path = [np.column_stack([np.interp(at, r.trajectory.extras["source_time"][ok], r.trajectory.actions[ok, j]) for j in range(3)])
            for r in (a, b) for ok in [np.isfinite(r.trajectory.extras["source_time"])]]  # fmt: skip
    dev = np.linalg.norm(path[0] - path[1], axis=1)
    assert np.median(dev) < 0.015 and dev.max() < 0.05, (np.median(dev), dev.max())
    np.testing.assert_allclose(_scene_offset(b), _scene_offset(a), atol=0.012)
    assert _run_in_sim(b).success


def test_shot_detection_finds_cut(tmp_path):
    """Zwei Sim-Kameraansichten aneinandergehängt: der Schnitt wird auf ±1 Frame gefunden."""
    import imageio.v2 as imageio

    from vidlearn.sim.env import TabletopEnv
    from vidlearn.video.shots import detect_shots, shots_available

    if not shots_available():
        pytest.skip("PySceneDetect nicht installiert")
    env = TabletopEnv(task="pick_place", control_mode="joint_pos")
    env.reset(seed=1)
    frames = []
    for cam in ("front", "overhead"):
        for i in range(30):
            a = np.append(env.q_cmd + 0.01 * np.sin(i / 5), 0.0)  # leichte Bewegung
            env.step(a)
            frames.append(env.render_rgb(cam, (240, 320)))
    path = tmp_path / "cut.mp4"
    imageio.mimwrite(path, frames, fps=30, macro_block_size=1)
    shots = detect_shots(path)
    assert len(shots) == 2 and abs(shots[1][0] * 30 - 30) <= 1


def test_scene_relaxation_keeps_finger_clearance():
    """Mehrschritt-Szene: Stellvertreter-Würfel stehen mindestens SCENE_MIN_DIST auseinander (offene Finger dürfen den
    Nachbarn nicht treffen – T14: Tasse, Verpackung und Würfel lagen 2–3 cm auseinander); minimal verschoben, gestapelte
    Objekte bleiben, wo sie sind; Ablagen werden nur von ruhenden Objekten weggeschoben."""
    from vidlearn.video.retarget import SCENE_MIN_DIST, _keep_clear, _relax_layout

    start = {0: np.array([0.47, 0.03]), 1: np.array([0.49, 0.04]), 2: np.array([0.48, 0.06]), 3: np.array([0.30, -0.25])}
    out = _relax_layout(start, SCENE_MIN_DIST, skip={3})
    keys = [0, 1, 2]
    for i in keys:
        for j in keys:
            if i < j:
                assert np.linalg.norm(out[i] - out[j]) >= SCENE_MIN_DIST - 1e-3
    assert np.allclose(out[3], start[3])  # (liegt auf etwas – unverändert)
    centroid0 = np.mean([start[k] for k in keys], axis=0)
    assert np.linalg.norm(np.mean([out[k] for k in keys], axis=0) - centroid0) < 0.01  # symmetrisch auseinander
    far = {0: np.array([0.40, 0.0]), 1: np.array([0.55, 0.0])}
    assert all(np.allclose(_relax_layout(far, SCENE_MIN_DIST)[k], far[k]) for k in far)  # genug Platz: unverändert
    p = _keep_clear(np.array([0.50, 0.01]), [np.array([0.50, 0.0])], SCENE_MIN_DIST)
    assert abs(np.linalg.norm(p - [0.50, 0.0]) - SCENE_MIN_DIST) < 1e-6 and p[1] > 0  # weg vom ruhenden Objekt


def test_hand_size_robust_to_foreshortening():
    """Zeigt die Hand zur Kamera, schrumpft die Strecke Handgelenk–Mittelfinger-Grundgelenk im Bild; die quer dazu
    liegende Handbreite (über das metrische Verhältnis aus den 3D-Landmarks umgerechnet) hält die Handgröße (TT8: Hand
    76 px, Würfel 200 px galt als "zu groß")."""
    from vidlearn.video.hands import INDEX_MCP, MIDDLE_MCP, PINKY_MCP, WRIST, hand_sizes_px

    world = np.zeros((2, 21, 3))
    world[:, MIDDLE_MCP] = [0.0, -0.09, 0.0]  # 9 cm Handgelenk → Grundgelenk
    world[:, INDEX_MCP], world[:, PINKY_MCP] = [-0.04, -0.085, 0.0], [0.035, -0.075, 0.0]  # Handbreite ≈ 7,5 cm
    img = np.zeros((2, 21, 3))
    img[:, WRIST] = [0.5, 0.6, 0]
    img[0, MIDDLE_MCP] = [0.5, 0.6 - 0.09, 0]  # flach: 90 px bei 1000 px Bildhöhe
    img[1, MIDDLE_MCP] = [0.5, 0.6 - 0.03, 0]  # zur Kamera geneigt: nur 30 px
    for k in (0, 1):
        img[k, INDEX_MCP] = img[k, MIDDLE_MCP] + [-0.04, 0.0, 0]
        img[k, PINKY_MCP] = img[k, MIDDLE_MCP] + [0.035, 0.0, 0]
    hs = hand_sizes_px(img, world, 1000, 1000)
    assert abs(hs[0] - 90) < 1.0
    assert hs[1] > 80  # verkürzt, aber über die Handbreite ≈ 75 px × 1,2
    assert hand_sizes_px(img, None, 1000, 1000)[1] < 31  # ohne 3D-Landmarks: wie bisher
