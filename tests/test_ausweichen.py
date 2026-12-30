"""Ausweichen lernen: Anfangslagen, Umwege der Datenmaschine und Schrittwechsel ohne festes Abheben."""
import numpy as np
import pytest

from vidlearn.learn import segments, skills
from vidlearn.learn.sequencer import SequenceAgent
from vidlearn.sim.scripted import plan_pick_place

SOURCE = "quelle"


@pytest.fixture(scope="module")
def source():
    """Einfache Bewegung (greifen, flach hinübertragen, ablegen, seitlich weg) als Ersatz für eine Videobahn."""
    from vidlearn.sim.trajectory import Trajectory

    a, b = np.array([0.45, -0.1, 0.025]), np.array([0.55, 0.1, 0.025])
    plan = plan_pick_place(np.array([0.45, 0.0, 0.3]), segments.topdown_quat(0.0), a, np.array([1.0, 0, 0, 0]), b, 0.05, {})
    return segments.make_source(Trajectory("ee_abs", 0.05, plan.actions, {}), a, b, SOURCE)


def test_way_leaves_and_arrives_in_the_given_directions():
    a, b = np.array([0.4, 0.0, 0.03]), np.array([0.6, 0.1, 0.05])
    line = segments.connect(a, b, 0.05)
    assert np.allclose(line[-1], b) and np.allclose(np.cross(line - a, b - a), 0, atol=1e-9)  # ohne Umweg gerade
    bow = segments.connect(a, b, 0.05, leave=[0, 0, 0.2], arrive=[0, 0, 0.15])
    first = bow[1] - a
    assert np.allclose(bow[-1], b) and first[2] > 5 * np.linalg.norm(first[:2]) and bow[:, 2].max() > 0.12


def test_carry_detour_keeps_grasp_and_release_place():
    way = np.linspace([0.4, 0, 0.05], [0.6, 0, 0.05], 40)
    out = segments.vary_carry(way, side=0.08, rise=0.1)
    assert np.allclose(out[[0, -1]], way[[0, -1]]) and np.isclose(out[20, 2], 0.15, atol=0.01) and np.isclose(abs(out[20, 1]), 0.08, atol=0.01)
    assert segments.vary_carry(way) is way


def _job(**want):
    jobs = skills.make_avoid_jobs(200, 1)
    assert jobs == skills.make_avoid_jobs(200, 1)
    return [j for j in jobs if all(j.get(k, False) == v for k, v in want.items())]


def test_arm_starts_low_at_the_placed_cube_without_moving_it():
    job = _job(start_at="abgelegt", goal="on", tower=True)[0]
    env = skills._env_for(skills.job_desc(job))
    obs = skills.setup_scene(env, job, np.random.default_rng(1))
    top = env.task.cube_xyz(env.data, 1)
    d = np.asarray(obs["tcp_pos"]) - top  # am oberen Würfel des Turms, wie beim Loslassen etwas über seiner Mitte
    assert np.linalg.norm(d[:2]) < 0.012 and -0.005 < d[2] < 0.025 and np.isclose(top[2], 0.075, atol=0.003)
    assert 0.07 < float(obs["gripper_width"][0]) < 0.078  # hat gerade erst losgelassen, öffnet sich noch


def test_exercise_beside_a_finished_stack():
    """Ablegen neben einem Stapel: Er steht, und das Ziel liegt dicht daneben (kam in den Fähigkeitsdaten nie vor)."""
    job = _job(stacked=True, goal="near", start_at="rand")[0]
    env = skills._env_for(skills.job_desc(job))
    skills.setup_scene(env, job, np.random.default_rng(1))
    low, high, z = env.task.cube_xyz(env.data, 2), env.task.cube_xyz(env.data, 1), env.task.zones[0, :2]
    assert np.allclose(low[:2], high[:2], atol=0.005) and np.isclose(high[2] - low[2], 0.05, atol=0.003)
    assert 0.06 < np.linalg.norm(z - low[:2]) < 0.125 and "Stapel" in skills.job_kind(job)


def test_way_must_also_work_when_shaken(source, monkeypatch):
    """Ein Weg, der nur haargenau gefahren gelingt, taugt nicht als Vorbild."""
    skills._K["sources"] = [source]
    job, seen, real = _job(start_at="rand", goal="zone", in_the_way=False, stacked=False)[0], [], skills._try

    def tried(env, job, src, variant, sigma=0.0, rng=None):
        seen.append(sigma)
        ep, _ = real(env, job, src, variant, 0.0)
        return {**ep, "success": sigma == 0}, False  # verwackelt gelingt er nie

    monkeypatch.setattr(skills, "_try", tried)
    r = skills._krun({**job, "variants": 2})
    assert seen == [0.0, skills.AVOID_JITTER] * 2 and not r["success"] and r["shaky"] == 2 and "obs" not in r


def test_cube_stands_in_the_way():
    job = _job(in_the_way=True, start_at="rand")[0]
    env = skills._env_for(skills.job_desc(job))
    obs = skills.setup_scene(env, job, np.random.default_rng(1))
    a, m, z = (env.task.cube_xyz(env.data, 0)[:2], env.task.cube_xyz(env.data, 2)[:2], env.task.zones[0, :2])
    u = np.dot(m - a, z - a) / np.dot(z - a, z - a)
    assert 0.2 < u < 0.8 and np.linalg.norm(m - a - u * (z - a)) < 0.08
    assert (np.abs(np.asarray(obs["tcp_pos"])[:2] - [0.5, 0.0]) > [0.2, 0.3]).any()


def test_simulation_finds_a_way_where_the_direct_one_knocks_something_over(source):
    """Vom gerade abgelegten Würfel weg: Die direkte Bewegung nimmt ihn mit, ein Umweg gelingt – behalten wird nur der."""
    skills._K["sources"] = [source]
    jobs = _job(start_at="abgelegt", goal="zone", in_the_way=False, stacked=False)[:4]
    direct, tried = [skills._krun({**j, "variants": 1}) for j in jobs], [skills._krun(j) for j in jobs]
    assert sum(r["success"] for r in tried) > sum(r["success"] for r in direct)
    for r in tried:
        assert not r["success"] or (not r["disturbed"] and len(r["obs"]["tcp_pos"]) == len(r["target"]))


def test_without_fixed_lift_the_policy_plans_on_from_the_placed_cube():
    from types import SimpleNamespace

    from vidlearn.learn import sequencer as Q

    up = {}
    for lift in (Q.LIFT_CLEAR, 0.0):
        ag = SequenceAgent("bc", None, lift)
        ag.steps = [{"obj": i, "goal": "zone", "ref": i, "offset": None, "h_obj": 0.025} for i in (0, 1)]
        ag.zones, ag.cubes, ag.env, ag.k = np.array([[0.5, 0.0, 0.001], [0.6, 0.1, 0.001]]), ("red", "blue"), SimpleNamespace(dt=0.05), 0
        obs = {"object_poses": np.array([[0.5, 0, 0.025, 1, 0, 0, 0], [0.4, 0.2, 0.025, 1, 0, 0, 0]]), "gripper_width": np.array([0.08]),
               "tcp_pos": np.array([0.5, 0.0, 0.03]), "tcp_quat": segments.topdown_quat(0.0), "goal": np.zeros(3)}  # fmt: skip
        ag._advance(obs)
        up[lift] = (ag.k, len(ag.queue))
    assert up[0.0] == (1, 0) and up[Q.LIFT_CLEAR][0] == 1 and up[Q.LIFT_CLEAR][1] > 5
