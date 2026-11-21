import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import vidlearn  # noqa: F401  (registriert vidlearn/Tabletop-v0)
from vidlearn.sim.env import CONTROL_MODES, TabletopEnv
from vidlearn.sim.tasks import TASKS


@pytest.mark.parametrize("task", list(TASKS))
@pytest.mark.parametrize("mode", CONTROL_MODES)
def test_spaces(task, mode):
    env = TabletopEnv(task=task, control_mode=mode)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert "is_success" in info
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)
    assert np.isfinite(reward)
    env.close()


def test_gymnasium_checker():
    env = gym.make("vidlearn/Tabletop-v0", task="pick_place", control_mode="ee_delta")
    check_env(env.unwrapped, skip_render_check=True)


def test_seed_determinism():
    env = TabletopEnv(task="pick_place")
    actions = [env.action_space.sample() for _ in range(20)]

    def run(seed):
        obs, _ = env.reset(seed=seed)
        start = obs["object_poses"].copy()
        for a in actions:
            obs, *_ = env.step(a)
        return start, obs["qpos"].copy(), obs["object_poses"].copy()

    a, b, c = run(3), run(3), run(4)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    assert not np.allclose(a[0], c[0])


def test_explicit_layout():
    env = TabletopEnv(task="pick_place")
    obs, _ = env.reset(options={"cubes": {"red": [0.5, -0.1, 0.0], "blue": [0.4, 0.15, 0.0]}, "goal": [0.55, 0.2, 0.0]})
    np.testing.assert_allclose(obs["object_poses"][0][:2], [0.5, -0.1], atol=1e-3)
    np.testing.assert_allclose(obs["goal"], [0.55, 0.2, 0.0])


def test_truncation_at_horizon():
    env = TabletopEnv(task="reach", control_mode="joint_pos", max_steps=5)
    env.reset(seed=0)
    hold = np.append(env.q_cmd, 0.0)
    truncated = [env.step(hold)[3] for _ in range(5)]
    assert truncated == [False] * 4 + [True]


def test_rgb_rendering():
    env = TabletopEnv(task="pick_place", image_obs=True, image_size=(64, 80))
    obs, _ = env.reset(seed=0)
    assert obs["image_front"].shape == (64, 80, 3)
    assert obs["image_wrist"].dtype == np.uint8
    assert obs["image_front"].std() > 5  # nicht leer/einfarbig
    env.close()
