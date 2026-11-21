import numpy as np
import pytest

from vidlearn.sim import scripted
from vidlearn.sim.env import TabletopEnv
from vidlearn.sim.rollout import run_trajectory
from vidlearn.sim.trajectory import Trajectory


@pytest.mark.parametrize("task", ["reach", "pick_place", "stack"])
def test_scripted_expert_success_rate(task):
    env = TabletopEnv(task=task, max_steps=None)
    results = []
    for seed in range(10):
        env.reset(seed=seed)
        results.append(run_trajectory(env, scripted.plan(env, {"seed": seed})))
    assert np.mean([r.success for r in results]) >= 0.9
    assert max(r.tracking_err_max for r in results) < 0.01  # Soll-/Ist-Abweichung < 1 cm


def test_saved_trajectory_replays_identically(tmp_path):
    env = TabletopEnv(task="pick_place", max_steps=None)
    env.reset(seed=5)
    traj = scripted.plan(env, {"seed": 5})
    first = run_trajectory(env, traj)
    loaded = Trajectory.load(traj.save(tmp_path / "demo.npz"))
    env.reset(seed=5)
    second = run_trajectory(env, loaded)
    assert first.success and second.success
    assert second.tracking_err_mean == pytest.approx(first.tracking_err_mean, abs=1e-6)


def test_counter_check_other_scene_fails():
    """Gegenprobe: dieselbe offene Trajektorie in einer anderen Szene darf nicht als Erfolg gewertet werden."""
    env = TabletopEnv(task="pick_place", max_steps=None)
    env.reset(seed=0)
    traj = scripted.plan(env, {"seed": 0})
    env.reset(seed=0)
    assert run_trajectory(env, traj).success
    failures = 0
    for seed in range(1, 6):
        env.reset(seed=seed)
        failures += not run_trajectory(env, traj).success
    assert failures >= 4


def test_hold_after_trajectory_without_grasp_is_not_success():
    """Würfel nur über die Zone halten (nicht loslassen) zählt nicht als Erfolg."""
    env = TabletopEnv(task="pick_place", max_steps=None)
    env.reset(seed=2)
    traj = scripted.plan(env, {"seed": 2})
    cut = Trajectory("ee_abs", traj.dt, traj.actions[:120])  # endet nach dem Transport, vor dem Absetzen
    assert not run_trajectory(env, cut).success
