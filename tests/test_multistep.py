"""Mehrschritt-Aufgaben (Meilenstein 3.2): mehrere Objekte im Video, Stapeln, generische Mehrschritt-Aufgabe in der
Simulation – ohne echte Videos (synthetische Hand-/Objektspuren)."""

import mujoco
import numpy as np
import pytest

from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.scene import CUBE_HALF
from vidlearn.sim.tasks import spec_task_desc
from vidlearn.video.hands import INDEX_TIP, MIDDLE_MCP, THUMB_TIP, WRIST, HandTrack


# ------------------------------------------------------------------ Simulation: generische Mehrschritt-Aufgabe
def _tower_env():
    desc = spec_task_desc(3, [{"obj": 0, "goal": "zone"}, {"obj": 1, "goal": "on", "ref": 0}, {"obj": 2, "goal": "on", "ref": 1}])
    env = TabletopEnv(task=desc, max_steps=None)
    env.reset(seed=3)
    return env


def _place(env, color, xy, level):
    env.task.set_cube(env.data, color, xy[0], xy[1], z=CUBE_HALF + 2 * CUBE_HALF * level)
    mujoco.mj_forward(env.model, env.data)
    for _ in range(60):
        mujoco.mj_step(env.model, env.data)


def test_spec_task_tower_predicates_and_order():
    env = _tower_env()
    t = env.task
    assert env.task_name == "spec" and t.scene.cubes == ("red", "blue", "yellow") and t.scene.zones == 1
    z = t.zones[0, :2]
    _place(env, "blue", z + [0.0, 0.0], 0)  # falsche Reihenfolge: blau in der Zone zählt nicht
    assert t.update_progress(env.data) == 0
    _place(env, "blue", [0.6, -0.2], 0)
    _place(env, "red", z, 0)
    _place(env, "blue", z, 1)
    _place(env, "yellow", z, 2)
    assert [t.step_done(env.data, k) for k in range(3)] == [True, True, True]
    assert t.success(env.data) and t.update_progress(env.data) == 3
    np.testing.assert_allclose(t.step_target(env.data, 2), t.cube_xyz(env.data, 1) + [0, 0, 2 * CUBE_HALF])
    env.close()


def test_spec_task_same_object_twice_counts_last_placement():
    desc = spec_task_desc(1, [{"obj": 0, "goal": "zone"}, {"obj": 0, "goal": "zone"}])
    env = TabletopEnv(task=desc, max_steps=None)
    env.reset(seed=1)
    t = env.task
    assert t.scene.zones == 2
    _place(env, "red", t.zones[0, :2], 0)
    assert t.update_progress(env.data) == 1 and not t.success(env.data)
    _place(env, "red", t.zones[1, :2], 0)  # erste Zone ist danach leer – zählt trotzdem (der Reihe nach erreicht)
    assert t.update_progress(env.data) == 2 and t.success(env.data)
    env.close()


def test_spec_task_desc_validation():
    with pytest.raises(ValueError):
        spec_task_desc(2, [{"obj": 0, "goal": "fly"}])
    with pytest.raises(ValueError):
        spec_task_desc(9, [{"obj": 0, "goal": "zone"}])


# ------------------------------------------------------------------ Verstehen: mehrere Objekte, Stapeln
W, H, FPS = 640, 360, 30.0


def _hand_at(g):
    """21 Bild-Landmarks [px] einer Hand, deren Greifpunkt (Daumen/Zeigefinger) bei g liegt (Handgröße 35 px)."""
    rng = np.random.default_rng(0)
    pts = np.asarray(g, float) + np.array([0.0, 30.0]) + rng.uniform(-15, 15, (21, 2))
    pts[WRIST], pts[MIDDLE_MCP] = g + np.array([0.0, 60.0]), g + np.array([0.0, 25.0])
    pts[THUMB_TIP], pts[INDEX_TIP] = g + np.array([-5.0, 0.0]), g + np.array([5.0, 0.0])
    return pts


def _two_step_scene(hand_gap=None):
    """Objekt A (links) wird frei abgelegt, danach B auf A gestellt (der Detektor sieht dann eine hohe Turm-Box);
    dazu ein statisches Störobjekt. hand_gap=(t0, t1): Hand in dieser Zeit nicht erkannt (z. B. am Bildrand)."""
    from vidlearn.video.object_states import N_HIST, FrameDetections

    rng = np.random.default_rng(1)
    t = np.arange(0.0, 8.0, 1 / FPS)
    A0, B0, P, C = np.array([100, 200, 40, 40.0]), np.array([420, 200, 40, 40.0]), np.array([250, 220, 40, 40.0]), np.array([560, 60, 40, 40.0])
    tower = np.array([250, 200, 40, 60.0])  # B auf A: gleiche Unterkante, 1,5-fache Höhe
    ctr = lambda b: b[:2] + b[2:] / 2  # noqa: E731
    rest = np.array([320.0, 330.0])
    keys = [(0.0, rest), (0.9, ctr(A0)), (1.3, ctr(A0)), (2.1, ctr(P)), (2.4, ctr(P)), (3.0, rest), (3.4, ctr(B0)),
            (3.8, ctr(B0)), (4.6, ctr(P) - [0, 20]), (4.9, ctr(P) - [0, 20]), (5.6, rest), (8.0, rest)]  # fmt: skip
    kt = np.array([k[0] for k in keys])
    g = np.stack([np.interp(t, kt, [k[1][j] for k in keys]) for j in (0, 1)], axis=1)
    lm = np.zeros((len(t), 21, 3))
    for i in range(len(t)):
        lm[i, :, :2] = _hand_at(g[i]) / [W, H]
    valid = np.ones(len(t), bool)
    if hand_gap is not None:
        valid[(t >= hand_gap[0]) & (t <= hand_gap[1])] = False
    hand = HandTrack(t, np.arange(len(t)), valid, lm, np.zeros((len(t), 21, 3)), np.ones(len(t)), W, H, FPS, {})
    hA, hB, hC = (rng.dirichlet(np.ones(N_HIST) * 0.3).astype(np.float32) for _ in range(3))
    rows = []
    for i, ti in enumerate(t):
        if ti < 1.3:
            rows.append((i, A0, 0.5, hA))
        elif 2.3 < ti < 4.8:
            rows.append((i, P, 0.5, hA))
        elif ti >= 4.8:
            rows.append((i, tower, 0.45, (0.5 * hA + 0.5 * hB).astype(np.float32)))
        if ti < 3.8:
            rows.append((i, B0, 0.5, hB))
        rows.append((i, C, 0.6, hC))  # Störobjekt durchgehend
    fr = np.array([r[0] for r in rows])
    box = np.array([r[1] for r in rows], float)
    dets = FrameDetections(t.copy(), fr, box, box[:, :2] + box[:, 2:] / 2, np.array([r[2] for r in rows]),
                           np.zeros(len(rows), int), np.array([r[3] for r in rows]),
                           {"prompts": ["x"], "groups": [["x"]], "start": 0.0, "end": None, "stride": 1})  # fmt: skip
    return hand, dets


@pytest.mark.parametrize("hand_gap", [None, (3.6, 6.0)], ids=["hand_sichtbar", "hand_beim_stapeln_unsichtbar"])
def test_track_objects_finds_free_placement_then_stacking(hand_gap):
    from vidlearn.video.object_states import combine_objects, object_steps, track_objects

    hand, dets = _two_step_scene(hand_gap)
    res = track_objects(dets, hand, (W, H), FPS)
    assert len(res) == 2  # das Störobjekt bewegt sich nicht
    steps = object_steps(res)
    assert [s["obj"] for s in steps] == [0, 1]
    assert steps[0]["on"] is None and steps[0]["release_level"] == 0
    assert steps[1]["on"] == 0 and steps[1]["release_level"] == 1  # B auf A
    # rohe Viterbi-Zeiten (ohne refine_events, das Videobilder braucht): Ablegen eher früh
    assert 0.8 < steps[0]["t_grasp"] < 1.6 and 1.6 < steps[0]["t_release"] < 2.8
    assert 3.2 < steps[1]["t_grasp"] < 4.2 and 4.0 < steps[1]["t_release"] < 5.3
    obj = combine_objects(res, [0, 0], [["x"]])  # ein Prompt für beide Objekte (z. B. zwei gleichartige Würfel)
    assert obj.n_objects == 2 and obj.meta["steps"] == steps
    assert [o["name"] for o in obj.meta["objects"]] == ["x 1", "x 2"]
    closed = obj.state == -1
    assert closed[(dets.t > 1.6) & (dets.t < 1.8)].all() and not closed[(dets.t > 2.6) & (dets.t < 3.2)].any()
    np.testing.assert_array_equal(obj.single(1).state, obj.obj_state[:, 1])


def test_stack_place_needs_object_seen_alone_first():
    """Steht von Anfang an etwas hinter dem Objekt (hohe gemeinsame Box), ist das kein Stapel."""
    from vidlearn.video.object_states import build_places, stack_places

    hand, dets = _two_step_scene()
    n = len(dets.t)
    places = build_places(dets, n)
    assert any(p.support is not None for p in stack_places(dets, places, n, 9))
    late = dets.t >= 4.8
    early_tower = dets.box.copy()
    early_tower[(dets.frame < 40) & (dets.box[:, 0] == 250)] = [250, 200, 40, 60]  # Turm schon ab Beginn …
    m0 = np.isin(dets.frame, np.flatnonzero(dets.t < 1.3)) & (dets.box[:, 0] == 100)
    early_tower[m0] = [100, 180, 40, 60]  # … am Startort von A
    dets.box = early_tower
    dets.center = dets.box[:, :2] + dets.box[:, 2:] / 2
    sp = stack_places(dets, build_places(dets, n), n, 9)
    assert all(abs(p.center[0] - 120) > 30 for p in sp)  # kein Stapelort über A's Startort
    assert late.any()


# ------------------------------------------------------------------ Retargeting + Simulation: zweistufiger Stapel
def _concat_tracks(a: HandTrack, b: HandTrack, pause: float = 0.4) -> HandTrack:
    dt = 1.0 / a.fps
    tb = b.t - b.t[0] + a.t[-1] + pause + dt
    return HandTrack(np.concatenate([a.t, tb]), np.arange(len(a) + len(b)), np.concatenate([a.valid, b.valid]),
                     np.concatenate([a.image_lm, b.image_lm]), np.concatenate([a.world_lm, b.world_lm]),
                     np.concatenate([a.score, b.score]), a.width, a.height, a.fps, dict(a.meta))  # fmt: skip


def test_two_step_stack_from_synthetic_video_succeeds_in_sim():
    """Zwei Demos hintereinander (A frei ablegen, dann C auf A): Retargeting mit Schrittfolge erzeugt eine
    Mehrschritt-Szene (ein Würfel je Objekt, Zielscheibe, "auf"), und die Bahn löst sie in der Simulation."""
    from vidlearn.sim.rollout import run_trajectory
    from vidlearn.video.retarget import RetargetConfig, retarget
    from vidlearn.video.synthetic import make_synthetic_track

    A, B, C = (0.0, -0.10, 0.025), (0.05, 0.12, 0.025), (-0.08, 0.06, 0.025)
    tr1, tru1 = make_synthetic_track(A=A, B=B, pitch_deg=60, seed=1)
    tr2, tru2 = make_synthetic_track(A=C, B=(B[0], B[1], B[2] + 2 * CUBE_HALF), pitch_deg=60, seed=2)
    track = _concat_tracks(tr1, tr2)
    closed = np.zeros(len(track), bool)
    t1 = track.t[: len(tr1)]
    t2 = track.t[len(tr1) :] - track.t[len(tr1)]
    closed[: len(tr1)] = (t1 >= 2.5) & (t1 < 5.6)
    closed[len(tr1) :] = (t2 >= 2.5) & (t2 < 5.6)
    t_g2 = float(track.t[len(tr1) + int(np.argmax(t2 >= 2.5))])
    steps = [{"obj": 0, "t_grasp": 2.5, "on": None, "grasp_level": 0, "release_level": 0},
             {"obj": 1, "t_grasp": t_g2, "on": 0, "grasp_level": 0, "release_level": 1}]  # fmt: skip
    res = retarget(track, RetargetConfig(pitch_deg=60), closed_override=closed, steps_info=steps)
    traj = res.trajectory
    desc = traj.meta["task_desc"]
    assert desc["steps"] == [{"obj": 0, "goal": "zone", "ref": 0}, {"obj": 1, "goal": "on", "ref": 0}]
    assert len(traj.meta["scene"]["cubes"]) == 2 and len(traj.meta["scene"]["zones"]) == 1
    env = TabletopEnv(task=desc, max_steps=None)
    env.reset(seed=0, options=traj.meta["scene"])
    out = run_trajectory(env, traj, hold_s=1.0)
    assert out.success, f"Mehrschritt-Bahn gescheitert (Fortschritt {env.task.progress})"
    env.close()


# ------------------------------------------------------------------ Annotationen
def test_annotations_per_step_labels_goals_and_cuts(tmp_path):
    from vidlearn.video.evaluation import load_annotations

    p = tmp_path / "a.csv"
    p.write_text(
        "Video;Aufnahme 1. Lauf / 2. Lauf;Ablage 1. Lauf / 2. Lauf;Label;Ziel;Schnitt / Perspektivwechsel\n"
        "V1;00:01.00 / 00:05.00;00:02.00 / 00:06.00;rubics cube / blue rubics cube ;frei / auf bunter Würfel;0\n"
        "V2;00:01.00 / 00:05.00;00:02.00 / 00:06.00;Toy Car;frei;2\n",
        encoding="utf-8",
    )
    a = load_annotations(p)
    assert [s.label for s in a["V1"].steps] == ["rubics cube", "blue rubics cube"]
    assert [s.goal_type for s in a["V1"].steps] == ["free", "on"]
    assert a["V1"].objects == ["rubics cube", "blue rubics cube"] and a["V1"].cuts == 0
    assert [s.label for s in a["V2"].steps] == ["Toy Car", "Toy Car"] and a["V2"].objects == ["Toy Car"]
    assert [s.goal_type for s in a["V2"].steps] == ["free", "free"] and a["V2"].cuts == 2


# ------------------------------------------------------------------ Handeln: Sequenzer + Fähigkeit
def _spec_two_objects(ref_moved: bool = True):
    from vidlearn.task.spec import SpecObject, SpecStep, TaskSpec

    objs = [SpecObject("cube"), SpecObject("blue cube"), SpecObject("box", role="reference")]
    on_ref = 0 if ref_moved else 2
    steps = [SpecStep(0, 1.0, 2.0, {"type": "next_to", "ref": 1}), SpecStep(1, 3.0, 4.0, {"type": "on", "ref": on_ref})]
    return TaskSpec(objs, steps)


def test_ground_steps_maps_objects_to_cubes_and_relations():
    from vidlearn.learn.sequencer import ground_steps
    from vidlearn.sim.tasks import NEAR_MIN

    desc, notes = ground_steps(_spec_two_objects())
    assert desc["cubes"] == 2
    # "neben" ohne gemessenen Versatz: Stelle im Standardabstand neben dem Bezugswürfel
    assert desc["steps"] == [{"obj": 0, "goal": "near", "ref": 1, "offset": [NEAR_MIN, 0.0]},
                             {"obj": 1, "goal": "on", "ref": 0}]  # fmt: skip
    assert any("Standardabstand" in n for n in notes)
    desc, notes = ground_steps(_spec_two_objects(ref_moved=False))  # Unterlage wird nie bewegt: eigener Würfel
    assert desc["cubes"] == 3 and desc["steps"][1] == {"obj": 1, "goal": "on", "ref": 2}


def test_ground_steps_next_to_resting_reference_with_measured_offset():
    """"neben Maus" mit gemessenem Versatz: Die nie bewegte Maus wird ein ruhender Würfel, das Ziel liegt im Versatz
    aus dem Video neben ihr; in der Simulation folgt das Ziel dem Bezugswürfel."""
    from vidlearn.learn.sequencer import ground_steps, make_seq_agent, run_spec_episode
    from vidlearn.task.spec import SpecObject, SpecStep, TaskSpec

    spec = TaskSpec([SpecObject("figure"), SpecObject("computer mouse", role="reference", xy=[0.46, -0.11])],
                    [SpecStep(0, 1.0, 2.0, {"type": "next_to", "ref": 1, "ref_xy": [0.46, -0.11],
                                            "offset_xy": [0.0, 0.09]})])  # fmt: skip
    desc, notes = ground_steps(spec)
    assert desc == {"name": "spec", "cubes": 2, "steps": [{"obj": 0, "goal": "near", "ref": 1, "offset": [0.0, 0.09]}]}
    assert any("ruhender Würfel" in n for n in notes)
    env = TabletopEnv(task=desc, max_steps=None)
    r = run_spec_episode(env, make_seq_agent({"kind": "seq_scripted"}), 10003, 300)
    env.close()
    assert r["success"]


def test_near_goal_follows_reference_and_ignores_moved_reference_at_end():
    env = TabletopEnv(task=spec_task_desc(2, [{"obj": 0, "goal": "near", "ref": 1, "offset": [0.0, 0.02]}]), max_steps=None)
    env.reset(seed=2)
    t = env.task
    assert t.near[0][0] == (0.0, 0.065)  # zu nah: auf den Mindestabstand gesetzt (Würfel überlappen nicht)
    tgt = t.step_target(env.data, 0)
    np.testing.assert_allclose(tgt[:2], t.cube_xyz(env.data, 1)[:2] + [0.0, 0.065])
    np.testing.assert_allclose(t.zones[0, :2], tgt[:2])  # Markierungsscheibe am Ziel
    _place(env, "red", tgt[:2], 0)
    assert t.step_done(env.data, 0) and t.success(env.data)
    env.close()
    # Bezugswürfel wird danach noch bewegt: "neben" musste nur zu seinem Zeitpunkt gelten
    env = TabletopEnv(task=spec_task_desc(2, [{"obj": 0, "goal": "near", "ref": 1, "offset": [0.08, 0.0]},
                                              {"obj": 1, "goal": "zone"}]), max_steps=None)  # fmt: skip
    assert env.task.final_steps == [1]
    env.close()


def test_image_to_robot_matches_hand_positions():
    """Bildpunkt → Roboterframe mit derselben Transformation wie die Handbahn: Die projizierte Objektbox am Anfang
    und am Ende liegt dort, wo die Hand greift bzw. ablegt (synthetisch, bekannte Kamera)."""
    from vidlearn.video.retarget import RetargetConfig, image_to_robot, retarget
    from vidlearn.video.synthetic import make_synthetic_track

    for pitch in (30, 60):
        track, truth = make_synthetic_track(pitch_deg=pitch, seed=1)
        obj = truth["object_track"]
        closed = obj.state == -1 if obj.state is not None else None
        res = retarget(track, RetargetConfig(pitch_deg=pitch), closed_override=closed)
        scene = res.trajectory.meta["scene"]
        for f, want in ((0, scene["cubes"]["red"][:2]), (len(obj) - 1, scene["goal"][:2])):
            b = obj.boxes[f]
            xy = image_to_robot(res.frame, f, b[:2] + b[2:] / 2)
            assert np.linalg.norm(np.asarray(xy) - want) < 0.02, (pitch, f, xy, want)


def test_clear_obstacles_lifts_path_over_reference_but_not_release_beside_it():
    from vidlearn.sim.ik import topdown_quat
    from vidlearn.video.retarget import GRASP_Z, clear_obstacles

    q = topdown_quat(0.0)
    xs = np.linspace(0.35, 0.60, 60)
    carry = np.array([[x, 0.0, 0.04, *q, 1.0] for x in xs])  # getragen, tief, mitten über das Hindernis
    lifted, lift = clear_obstacles(carry, [(0.48, 0.0)])
    assert lift > 0.04 and lifted[np.argmin(abs(xs - 0.48)), 2] >= 0.089  # Oberkante + Fingerspitzen + Würfel
    place = np.array([[0.48, 0.065, GRASP_Z, *q, 1.0]] * 10)  # Ablegen 6,5 cm daneben: nicht anheben
    assert clear_obstacles(place, [(0.48, 0.0)])[1] < 1e-6


def _reference_case(ref_xy):
    """Ein Objekt von (0.40, -0.10) nach (0.47, 0.05) "neben" einem nie bewegten Bezugsobjekt bei ref_xy."""
    from types import SimpleNamespace as NS

    from vidlearn.sim.ik import topdown_quat
    from vidlearn.sim.trajectory import Trajectory

    q = topdown_quat(0.0)
    path = np.linspace([0.40, -0.10], [0.47, 0.05], 40)
    acts = np.array([[x, y, 0.15, *q, 1.0] for x, y in path])
    traj = Trajectory(control_mode="ee_abs", dt=0.05, actions=acts,
                      meta={"task": "pick_place", "scene": {"cubes": {"red": [0.40, -0.10, 0.0]},
                                                            "goal": [0.47, 0.05, CUBE_HALF]}})  # fmt: skip
    step = NS(t_release=2.0, traj_idx=(0, 39), goal_type="next_to", goal={"ref": 1, "ref_xy": list(ref_xy)})
    spec = NS(steps=[step], objects=[NS(role="moved", name="cup"), NS(role="reference", name="computer mouse")])
    return NS(retarget=NS(trajectory=traj)), spec, traj


def test_reference_object_closer_than_near_min_is_placed_beside_release():
    from vidlearn.sim.tasks import NEAR_MIN
    from vidlearn.video.pipeline import add_reference_objects

    result, spec, traj = _reference_case((0.43, 0.08))  # 5 cm vom Ablagepunkt: auf NEAR_MIN geschoben, nicht verworfen
    notes = add_reference_objects(result, spec)
    assert any("als ruhender Würfel" in n for n in notes), notes
    step = traj.meta["task_desc"]["steps"][0]
    assert step["goal"] == "near" and step["ref"] == 1
    assert abs(np.linalg.norm(step["offset"]) - NEAR_MIN) < 1e-6
    ref = np.asarray(traj.meta["scene"]["cubes"]["blue"][:2])
    assert np.allclose(ref + step["offset"], [0.47, 0.05]) and traj.meta["scene"]["zones"] == []

    result, spec, traj = _reference_case((0.41, -0.08))  # auf dem Startplatz des bewegten Objekts: Schein-Bezug
    notes = add_reference_objects(result, spec)
    assert any("nicht aufgestellt" in n for n in notes), notes
    assert traj.meta["task_desc"]["steps"][0]["goal"] == "zone"


def test_step_predicate_from_obs_matches_sim_task():
    from vidlearn.learn.sequencer import step_done_obs

    env = _tower_env()
    t = env.task
    z = t.zones[0, :2]
    _place(env, "red", z, 0)
    _place(env, "blue", z + [0.005, 0.0], 1)
    obs = env.unwrapped._get_obs()
    for k, (o, g, r) in enumerate(t.steps):
        assert step_done_obs(obs, {"obj": o, "goal": g, "ref": r}, t.zones) == t.step_done(env.data, k)
    env.close()


def test_sequencer_with_scripted_skill_builds_tower():
    """Obergrenze: Der Sequenzer mit dem programmierten Experten je Schritt baut den 3er-Turm in neuen Szenen."""
    from vidlearn.learn.sequencer import make_seq_agent, run_spec_episode

    desc = spec_task_desc(3, [{"obj": 0, "goal": "zone"}, {"obj": 1, "goal": "on", "ref": 0}, {"obj": 2, "goal": "on", "ref": 1}])
    env = TabletopEnv(task=desc, max_steps=None)
    agent = make_seq_agent({"kind": "seq_scripted"})
    res = [run_spec_episode(env, agent, 10000 + i, 750) for i in range(2)]
    env.close()
    assert all(r["success"] and r["steps_done"] == 3 for r in res)


def test_skill_scene_tower_and_goal_grounding():
    """Fähigkeitsdaten: vorgestapelter Turm (Ziel auf Ebene 2), Ziel kommt aus obs["goal"]."""
    from vidlearn.learn.skills import SKILL_GROUNDING, setup_scene, skill_desc

    env = TabletopEnv(task=skill_desc(3, "on"), max_steps=None)
    obs = setup_scene(env, {"seed": 4, "tower": True, "start": True}, np.random.default_rng(0))
    b, y = env.task.cube_xyz(env.data, 1), env.task.cube_xyz(env.data, 2)
    assert np.linalg.norm(b[:2] - y[:2]) < 0.01 and abs(b[2] - 3 * CUBE_HALF) < 0.005  # Würfel 1 steht auf Würfel 2
    goal = SKILL_GROUNDING.goal_from_obs(obs, env.task.scene.cubes)
    np.testing.assert_allclose(goal, b + [0, 0, 2 * CUBE_HALF], atol=0.003)  # Ziel = Ebene 2
    assert obs["tcp_pos"][2] > 0.08  # zufällige Startpose über dem Tisch
    env.close()
