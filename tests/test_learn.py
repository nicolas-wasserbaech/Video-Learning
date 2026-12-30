"""Tests für Phase 3: objektbezogene Umrechnung, Datenmaschine, Merkmale, Policy und Auswertung."""

import numpy as np
import pytest

from vidlearn.learn.segments import _rot, make_source, map_carry, retime, transfer, yaw_from_quat
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.ik import quat_from_axis_angle
from vidlearn.sim.scene import CUBE_HALF
from vidlearn.task.grounding import ground


@pytest.fixture(scope="module")
def expert_source():
    """Experten-Demo (Seed 0) als Quelle – unabhängig von Videomodellen."""
    from vidlearn.sim.scripted import plan

    env = TabletopEnv(task="pick_place", max_steps=None)
    env.reset(seed=0)
    g = ground(None, "pick_place")
    p, _ = g.object_pose(env)
    src = make_source(plan(env), p, g.place_pos(env), "experte")
    env.close()
    return src


# ------------------------------------------------------------------ Umrechnung
def test_map_carry_identity_endpoints_and_metric_overshoot():
    a, b = np.array([0.4, 0.0, 0.03]), np.array([0.5, 0.0, 0.03])
    path = np.array([[0.4, 0.0, 0.03], [0.45, 0.01, 0.10], [0.55, 0.0, 0.08], [0.5, 0.0, 0.03]])
    np.testing.assert_allclose(map_carry(path, a, b, a, b, 0.0, 0.0), path, atol=1e-12)
    a2, b2 = np.array([0.4, 0.1, 0.03]), np.array([0.4, -0.2, 0.03])  # dreimal so lang, andere Richtung
    out = map_carry(path, a, b, a2, b2, 0.0, 0.0)
    np.testing.assert_allclose(out[[0, -1]], [a2, b2], atol=1e-12)
    np.testing.assert_allclose(out[1, :2], [0.4 + 0.01, 0.1 - 0.15], atol=1e-12)  # Mitte: skaliert, seitlich in m
    np.testing.assert_allclose(out[2, :2], [0.4, -0.2 - 0.05], atol=1e-12)  # 5 cm über das Ende hinaus bleiben 5 cm
    assert out[1, 2] == pytest.approx(0.10)


def test_retime_removes_hesitation_but_keeps_grip_hold():
    dt = 0.05
    move = np.linspace([0.3, 0.0, 0.2], [0.4, 0.0, 0.03], 20)
    pause = np.repeat(move[-1:], 20, axis=0)  # 1 s Verweilen vor dem Greifen
    hold = np.repeat(move[-1:], 8, axis=0)  # 0,4 s Greifer schließen
    lift = np.linspace([0.4, 0.0, 0.03], [0.4, 0.0, 0.15], 20)
    pos = np.vstack([move, pause, hold, lift])
    grip = np.r_[np.zeros(40), np.ones(48)]
    p, _, g, ratio = retime(pos, np.zeros(len(pos)), grip, dt)
    assert ratio < 0.85 and len(p) < len(pos) - 15  # Verweilen entfällt
    closed = np.flatnonzero(g > 0.5)
    z = p[closed, 2]
    assert (z[:7] < 0.035).all()  # nach dem Schließen wird zuerst gehalten, dann angehoben
    assert z[-1] == pytest.approx(0.15)


def test_transfer_places_grasp_and_release_relative_to_new_object_and_goal(expert_source):
    src = expert_source
    yaw_new = np.radians(20.0)
    obj = src.obj_pos + [0.08, -0.12, 0.0]
    place = np.array([0.42, 0.18, CUBE_HALF])
    tr = transfer(src, obj, quat_from_axis_angle([0, 0, yaw_new]), place, [0.3, 0.0, 0.48], [0, 1, 0, 0], 0.05)
    a = tr.traj.actions
    grip = a[:, 7] > 0.5
    ig = int(np.argmax(grip))
    ir = ig + int(np.argmin(grip[ig:]))
    dpsi = yaw_from_quat(a[ig, 3:7]) - src.yaw[src.i_grasp]
    R = _rot(dpsi)
    np.testing.assert_allclose(a[ig, :3] - obj, R @ (src.pos[src.i_grasp] - src.obj_pos), atol=0.005)
    np.testing.assert_allclose(a[ir, :3] - place, R @ (src.pos[src.i_release] - src.place_pos), atol=0.005)
    from vidlearn.learn.features import wrap_quarter

    assert abs(wrap_quarter(yaw_from_quat(a[ig, 3:7]) - yaw_new)) < 0.01  # Greifer an den Würfelflächen ausgerichtet


def test_datagen_transfers_expert_demo_into_new_scenes_and_dataset_roundtrip(expert_source, tmp_path):
    from vidlearn.learn.datagen import generate, make_jobs
    from vidlearn.learn.dataset import load_dataset, save_dataset

    g = ground(None, "pick_place")
    eps, stats = generate(make_jobs("transfer", 6, 1, seed0=100), "pick_place", g, [expert_source], workers=1, progress=False)
    assert stats["experte"]["ok"] >= 5
    save_dataset(tmp_path / "ds", eps, {"name": "t", "task": "pick_place", "grounding": g.to_dict(), "cubes": ["red", "blue"]})
    data = load_dataset(tmp_path / "ds")
    assert len(data.episodes) == len(eps) and len(data) == sum(len(e["target"]) for e in eps)
    x, y = data.training_arrays(horizon=4)
    assert x.shape == (len(data), 20) and y.shape == (len(data), 4, 5)
    sub = data.subset(max_episodes=2)
    assert len(sub.episodes) == 2 and sub.episode.max() == 1


def test_synthetic_video_trajectory_transfers():
    """Videobahn aus dem synthetischen Pfad (ohne echte Videomodelle) → Quelle → gelingt in neuen Szenen."""
    from vidlearn.learn.datagen import generate, make_jobs
    from vidlearn.learn.segments import source_from_trajectory
    from vidlearn.video.pipeline import PipelineOptions, process_track
    from vidlearn.video.synthetic import make_synthetic_track

    track, truth = make_synthetic_track(noise_px=1.0, seed=2)
    res = process_track(track, truth["object_track"], PipelineOptions(pitch=30.0, fov=66.0))
    assert res.sim.success
    src = source_from_trajectory(res.retarget.trajectory, "synthetisch")
    _, stats = generate(make_jobs("transfer", 4, 1, seed0=200), "pick_place", ground(None, "pick_place"), [src], workers=1,
                        progress=False)  # fmt: skip
    assert stats["synthetisch"]["ok"] >= 3


# ------------------------------------------------------------------ Merkmale und Aktionen
def test_features_are_translation_invariant_except_tcp_position():
    from vidlearn.learn.features import FEATURE_NAMES, state_features

    q = quat_from_axis_angle([0, 0, 0.3])
    obs = {"tcp_pos": np.array([0.35, 0.02, 0.3]), "tcp_quat": np.array([0.0, 1.0, 0.0, 0.0]), "gripper_width": np.array([0.08]),
           "object_poses": np.array([[0.5, 0.1, CUBE_HALF, *q], [0.4, -0.1, CUBE_HALF, 1, 0, 0, 0]]),
           "goal": np.array([0.45, 0.15, 0.0])}  # fmt: skip
    shift = np.array([0.07, -0.05, 0.0])
    moved = {**obs, "tcp_pos": obs["tcp_pos"] + shift, "goal": obs["goal"] + shift,
             "object_poses": obs["object_poses"] + np.r_[shift, np.zeros(4)]}  # fmt: skip
    g = ground(None, "pick_place")
    f0, f1 = state_features(obs, g, ("red", "blue")), state_features(moved, g, ("red", "blue"))
    differs = [FEATURE_NAMES[i] for i in np.flatnonzero(np.abs(f0 - f1) > 1e-6)]
    assert differs == ["tcp_x", "tcp_y"]



def test_features_v2_see_the_surface_of_a_large_neighbour():
    """Version 2: Nachbar = nächste Oberfläche (gedrehter Quader) + Ausdehnung; ohne Maße 5-cm-Würfel; verschiebungsinvariant."""
    from vidlearn.learn.features import FEATURE_NAMES_V2, state_features

    yaw = 0.4
    q = quat_from_axis_angle([0, 0, yaw])
    tcp = np.array([0.50, 0.00, 0.06])
    plat = np.array([0.50, 0.12, 0.015])  # Mitte 12 cm entfernt, Kante (halbe Breite ~9,5 cm in Richtung TCP) nah
    obs = {"tcp_pos": tcp, "tcp_quat": np.array([0.0, 1.0, 0.0, 0.0]), "gripper_width": np.array([0.08]),
           "object_poses": np.array([[0.40, -0.10, CUBE_HALF, 1, 0, 0, 0], [*plat, *q]]),
           "object_half": np.array([[CUBE_HALF] * 3, [0.10, 0.07, 0.015]]), "goal": np.array([0.45, 0.15, 0.0])}  # fmt: skip
    g = ground(None, "pick_place")
    f1, f2 = state_features(obs, g, ("red", "blue"), 1), state_features(obs, g, ("red", "blue"), 2)
    assert len(f1) == 20 and len(f2) == len(FEATURE_NAMES_V2) == 22
    other1, other2 = f1[17:20], f2[17:20]
    np.testing.assert_allclose(other1, plat - tcp, atol=1e-6)  # Version 1: Mittelpunkt
    assert np.linalg.norm(other2[:2]) < 0.06 < np.linalg.norm(other1[:2])  # Version 2: Rand der Unterlage
    assert abs(other2[2] - (2 * 0.015 - tcp[2])) < 1e-6  # Oberseite unter dem TCP
    # nächster Punkt liegt auf dem Rand des gedrehten Quaders
    d = tcp + other2 - plat
    local = [np.cos(yaw) * d[0] + np.sin(yaw) * d[1], -np.sin(yaw) * d[0] + np.cos(yaw) * d[1]]
    assert np.isclose(abs(local[0]), 0.10, atol=1e-6) or np.isclose(abs(local[1]), 0.07, atol=1e-6)
    np.testing.assert_allclose(f2[20:], [0.10, 0.015], atol=1e-6)
    # ohne Maße: Würfel (Ausdehnung 2,5 cm)
    f0 = state_features({k: v for k, v in obs.items() if k != "object_half"}, g, ("red", "blue"), 2)
    np.testing.assert_allclose(f0[20:], [CUBE_HALF, CUBE_HALF], atol=1e-6)
    shift = np.array([0.07, -0.05, 0.0])
    moved = {**obs, "tcp_pos": tcp + shift, "goal": obs["goal"] + shift,
             "object_poses": obs["object_poses"] + np.r_[shift, np.zeros(4)]}  # fmt: skip
    differs = [FEATURE_NAMES_V2[i] for i in np.flatnonzero(np.abs(f2 - state_features(moved, g, ("red", "blue"), 2)) > 1e-6)]
    assert differs == ["tcp_x", "tcp_y"]
    # ohne anderes Objekt (Einzelwürfel-Szene): Vektor 0 wie in Version 1, Ausdehnung eines Würfels – nicht 0, das lag
    # weit außerhalb der Trainingsverteilung (Nachbar immer vorhanden) und ließ jede Einzelwürfel-Szene scheitern
    single = {**obs, "object_poses": obs["object_poses"][:1], "object_half": obs["object_half"][:1]}
    fs = state_features(single, g, ("red",), 2)
    np.testing.assert_allclose(fs[17:20], 0.0)
    np.testing.assert_allclose(fs[20:], [CUBE_HALF, CUBE_HALF], atol=1e-6)
    np.testing.assert_allclose(fs[:20], state_features(single, g, ("red",), 1))


def test_features_v3_put_a_missing_neighbour_far_away():
    from vidlearn.learn.features import CORNERS, state_features
    from vidlearn.sim.ik import topdown_quat
    from vidlearn.task.grounding import Grounding

    g = Grounding(task="spec", target="red", goal_kind="goal")
    rng = np.random.default_rng(0)
    n = 50
    poses = np.zeros((n, 2, 7))
    poses[..., :2], poses[..., 2], poses[..., 3] = rng.uniform([0.35, -0.22], [0.62, 0.22], (n, 2, 2)), CUBE_HALF, 1.0
    goal = np.column_stack([rng.uniform([0.35, -0.22], [0.62, 0.22], (n, 2)), np.full(n, CUBE_HALF)])
    obs = {"tcp_pos": poses[:, 0, :3] + [0.0, 0.0, 0.1], "tcp_quat": np.tile(topdown_quat(0.0), (n, 1)), "gripper_width": np.full((n, 1), 0.08),
           "object_poses": poses, "goal": goal}  # fmt: skip
    # mit Nachbar: genau Version 1 (Fähigkeitsdaten haben immer einen) – die Policies sind austauschbar
    np.testing.assert_array_equal(state_features(obs, g, ("red", "blue"), 3), state_features(obs, g, ("red", "blue"), 1))
    # ohne: weit weg von Objekt und Ziel statt "genau am Greifer"; einzeln und als Stapel gleich
    single = {**obs, "object_poses": poses[:, :1]}
    f = state_features(single, g, ("red",), 3)
    far = f[:, 17:20] + obs["tcp_pos"]
    for q in (poses[:, 0, :3], goal):
        assert np.linalg.norm(far[:, :2] - q[:, :2], axis=1).min() > 0.15
    assert all(np.abs(CORNERS - p[:2]).sum(1).min() < 1e-6 for p in far) and np.allclose(far[:, 2], CUBE_HALF)
    np.testing.assert_allclose(f[7], state_features({k: v[7] for k, v in single.items()}, g, ("red",), 3))


def test_policy_feature_version_is_saved_and_old_files_load_as_v1(tmp_path):
    import torch

    from vidlearn.learn.policy import Policy, PolicyConfig, fit_arrays

    n = 40
    x, y = np.random.default_rng(0).normal(size=(n, 22)).astype(np.float32), np.zeros((n, 2, 5), np.float32)
    assert PolicyConfig().features == 1  # Standard (Version 2 ist Option)
    cfg = PolicyConfig(horizon=2, steps=2, hidden=16, layers=1, features=2)
    pol, _ = fit_arrays(x, y, np.arange(n) // 10, cfg, "cpu", progress=False)
    assert pol.cfg.features == 2
    assert Policy.load(pol.save(tmp_path / "p.pt")).cfg.features == 2
    d = torch.load(tmp_path / "p.pt", weights_only=False)
    d["cfg"].pop("features")  # Datei von vor den Merkmalsversionen
    torch.save(d, tmp_path / "alt.pt")
    assert Policy.load(tmp_path / "alt.pt").cfg.features == 1


def test_policy_file_says_whether_it_needs_the_fixed_lift(tmp_path):
    from vidlearn.learn.policy import Policy, PolicyConfig, fit_arrays
    from vidlearn.learn.sequencer import LIFT_CLEAR, make_seq_agent

    n = 40
    x, y = np.random.default_rng(0).normal(size=(n, 20)).astype(np.float32), np.zeros((n, 2, 5), np.float32)
    for own, given, used in ((None, None, LIFT_CLEAR), (0.0, None, 0.0), (0.0, 0.05, 0.05), (None, 0.0, 0.0)):
        pol, _ = fit_arrays(x, y, np.arange(n) // 10, PolicyConfig(horizon=2, steps=2, hidden=16, layers=1, lift=own), "cpu", progress=False)
        spec = {"kind": "seq_bc", "path": str(pol.save(tmp_path / "p.pt")), **({} if given is None else {"lift": given})}
        assert make_seq_agent(spec).lift == used and Policy.load(tmp_path / "p.pt").cfg.lift == own


def test_chunk_labels_and_actions_roundtrip():
    from vidlearn.learn.features import chunk_targets, chunk_to_actions

    tcp = np.array([[0.3, 0.0, 0.3], [0.31, 0.0, 0.29], [0.32, 0.0, 0.28]])
    tyaw = np.array([0.0, 0.05, 0.1])
    target = np.array([[0.31, 0.0, 0.29, 0.05, 0.0], [0.32, 0.0, 0.28, 0.1, 1.0], [0.33, 0.0, 0.27, 0.1, 1.0]])
    y = chunk_targets(tcp, tyaw, target, np.zeros(3, int), np.full(3, 3), horizon=3)
    acts = chunk_to_actions(y[0], tcp[0], tyaw[0])
    np.testing.assert_allclose(acts[:, :3], target[[0, 1, 2], :3], atol=1e-6)
    np.testing.assert_allclose([yaw_from_quat(a) for a in acts[:, 3:7]], target[:, 3], atol=1e-6)
    np.testing.assert_allclose(y[2, 1:, :3], y[2, :1, :3].repeat(2, 0))  # am Episodenende wird das Ziel gehalten


# ------------------------------------------------------------------ Policy und Auswertung
def test_flow_head_keeps_two_styles_apart():
    """Gleiche Beobachtung, zwei Antworten (+a oder −a, je zur Hälfte): Flow Matching erzeugt beide sauber und jede
    Stichprobe ist in sich stimmig; die L1-Regression kann nur eine Antwort je Zustand geben. Mit Temperatur 0
    (ohne Startrauschen) landet Flow Matching bei diesen exakt symmetrischen Stilen in der Mitte – deshalb ist der
    Standard 0,5."""
    import torch

    from vidlearn.learn.policy import PolicyConfig, fit_arrays

    rng = np.random.default_rng(0)
    n = 4000
    x = rng.normal(size=(n, 4)).astype(np.float32)
    y = (rng.choice([-1.0, 1.0], n)[:, None, None] * np.full((n, 4, 5), 0.1)).astype(np.float32)
    cfg = dict(horizon=4, steps=1500, batch=256, hidden=128, obs_noise=0.0)
    flow, _ = fit_arrays(x, y, np.arange(n) // 20, PolicyConfig(head="flow", **cfg), "cpu", progress=False)
    s = flow.predict(np.repeat(x[:1], 200, 0), torch.Generator().manual_seed(1)).reshape(200, -1)
    m = s.mean(1)
    assert 0.3 < (m > 0).mean() < 0.7  # beide Stile kommen vor
    assert np.abs(m).mean() > 0.06  # kein Mittelwert nahe 0
    assert ((np.sign(s) == np.sign(m)[:, None]).mean(1) > 0.9).mean() > 0.8  # Stichproben (fast) durchweg stimmig
    flow.cfg.flow_temp = 0.0
    d = flow.predict(np.repeat(x[:1], 20, 0), torch.Generator().manual_seed(1)).reshape(20, -1).mean(1)
    assert np.ptp(d) < 1e-6 and abs(d[0]) < 0.03  # deterministisch, aber gemittelt
    l1, _ =fit_arrays(x, y, np.arange(n) // 20, PolicyConfig(head="l1", **cfg), "cpu", progress=False)
    r = l1.predict(np.repeat(x[:1], 200, 0)).reshape(200, -1).mean(1)
    assert np.ptp(r) < 1e-6  # Regression: immer dieselbe Antwort


@pytest.mark.parametrize("head", ["l1", "flow"])
def test_policy_learns_demo_chunks_end_to_end(tmp_path, head):
    """Training → Speichern/Laden → Agent: Im Startzustand einer gelernten Demo plant der Agent deren nächste Ziele.
    (Ob die Policy im geschlossenen Regelkreis robust ist, misst scripts/run_phase3.py auf vielen Szenen.)"""
    from vidlearn.learn.datagen import generate, make_jobs
    from vidlearn.learn.dataset import load_dataset, save_dataset
    from vidlearn.learn.policy import BCAgent, Policy, PolicyConfig, train_policy

    g = ground(None, "pick_place")
    eps, _ = generate(make_jobs("scripted", 1, seed0=5), "pick_place", g, [], workers=1, progress=False)
    save_dataset(tmp_path / "ds", eps, {"name": "eins", "task": "pick_place", "grounding": g.to_dict(), "cubes": ["red", "blue"]})
    pol, hist = train_policy(load_dataset(tmp_path / "ds"), PolicyConfig(steps=1500, batch=256, hidden=256, obs_noise=0.0,
                             head=head), device="cpu", log_every=500, progress=False)  # fmt: skip
    assert hist[-1]["train"] < hist[0]["train"]
    if head == "l1":
        assert hist[-1]["train"] < 0.05
    agent = BCAgent(Policy.load(pol.save(tmp_path / "p.pt")))
    assert agent.policy.cfg.head == head
    env = TabletopEnv(task="pick_place", max_steps=None)
    obs, _ = env.reset(seed=5)
    agent.reset(env, obs)
    acts = np.array([agent.act(obs) for _ in range(agent.exec_steps)])
    env.close()
    want = eps[0]["target"][: agent.exec_steps, :3]
    # nach kurzem Training nicht exakt, aber nah. Flow Matching passt sich einer einzelnen Demo viel langsamer an als
    # die Regression (auch nach 4000 Schritten noch ≈ 6 cm Abweichung am Ende des Chunks) – die Präzision im
    # geschlossenen Regelkreis misst scripts/run_phase3.py, hier geht es um die Kette Training → Datei → Agent.
    # l1: 2,2 cm mit Merkmalen v1, 2,5 cm mit v2 bei gleichem Verlust (nur andere Startgewichte) → 3 cm Toleranz.
    np.testing.assert_allclose(acts[:, :3], want, atol=0.03 if head == "l1" else 0.1)
    assert np.dot(acts[-1, :3] - obs["tcp_pos"], want[-1] - obs["tcp_pos"]) > 0  # gleiche Richtung (Bezugssystem stimmt)
    assert (acts[:, 7] == 0).all()  # Greifer bleibt bei der Anfahrt offen


def test_wilson_and_push_perturbation():
    from vidlearn.learn.evaluate import push_object, wilson

    lo, hi = wilson(47, 60)
    assert 0.65 < lo < 0.78 < hi < 0.88
    assert wilson(0, 10)[0] == 0.0
    env = TabletopEnv(task="pick_place", max_steps=None)
    env.reset(seed=3)
    before = env.task.cube_pos(env.data, "red")
    d = push_object(env, "red", np.random.default_rng(0))
    after = env.task.cube_pos(env.data, "red")
    assert 0.03 <= np.linalg.norm(d) <= 0.05
    np.testing.assert_allclose(after[:2] - before[:2], d, atol=1e-6)
    env.close()


def test_critical_moments_count_more_often_in_training():
    """Offener Greifer dicht an einem anderen Objekt: solche Beispiele kommen im Training öfter vor; sonst ändert sich nichts."""
    from vidlearn.learn.features import FEATURE_NAMES, critical_moments
    from vidlearn.learn.policy import PolicyConfig, fit_arrays

    i = {n: k for k, n in enumerate(FEATURE_NAMES)}
    x = np.zeros((4, len(FEATURE_NAMES)), np.float32)
    x[:, i["width"]], x[:, i["other_dx"]] = [0.8, 0.8, 0.45, 0.8], [0.05, 0.2, 0.05, -0.07]  # Öffnung ×10; zuletzt: dicht, offen
    assert critical_moments(x).tolist() == [True, False, False, True]
    # Selten und heikel (jedes 20.): mit Gewicht trifft ein kurz gelerntes Netz genau diese Beispiele besser
    rng = np.random.default_rng(0)
    n = 400
    x = rng.normal(0, 1, (n, len(FEATURE_NAMES))).astype(np.float32) * 0.01
    x[:, i["other_dx"]] = np.where(np.arange(n) % 20 == 0, 0.05, 0.3)
    x[:, i["width"]] = 0.8
    y = np.zeros((n, 2, 5), np.float32)
    y[:, :, 0] = np.where(np.arange(n) % 20 == 0, 0.1, 0.0)[:, None]
    near = critical_moments(x)
    assert near.sum() == n // 20
    err = {}
    for k in (1, 8):
        cfg = PolicyConfig(horizon=2, exec_steps=2, head="l1", steps=60, hidden=16, layers=1, seed=0, obs_noise=0.3, val_frac=0.0, critical=k)
        pol, _ = fit_arrays(x, y, np.arange(n) // 10, cfg, "cpu", progress=False)
        err[k] = float(np.abs(pol.predict(x[near])[:, :, 0] - 0.1).mean())
    assert err[8] < err[1]
