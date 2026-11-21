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
    track, truth = make_synthetic_track(**kw)
    res = retarget(track, RetargetConfig())
    assert res.report["n_grasps"] == 1
    assert abs(res.report["t_grasp"] - 2.25) < 0.3 and abs(res.report["t_release"] - 5.4) < 0.3
    np.testing.assert_allclose(_scene_offset(res), (truth["B"] - truth["A"])[:2], atol=0.025)
    assert _run_in_sim(res).success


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
