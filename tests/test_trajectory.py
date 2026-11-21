import numpy as np
import pytest

from vidlearn.sim.ik import quat_from_axis_angle, quat_normalize
from vidlearn.sim.trajectory import Trajectory


def _ee_traj(n=31, dt=1 / 30):
    t = np.arange(n) * dt
    pos = np.stack([0.4 + 0.1 * t, 0.05 * np.sin(t), 0.2 + 0 * t], axis=1)
    quats = np.stack([quat_from_axis_angle([0, 0, 0.5 * ti]) for ti in t])
    grip = (t > 0.5).astype(float)[:, None]
    return Trajectory("ee_abs", dt, np.hstack([pos, quats, grip]), {"task": "pick_place", "seed": 1})


def test_save_load_roundtrip(tmp_path):
    traj = _ee_traj()
    traj.extras = {"obs_image_front": np.zeros((len(traj), 8, 8, 3), np.uint8)}
    loaded = Trajectory.load(traj.save(tmp_path / "t.npz"))
    assert loaded.control_mode == "ee_abs" and loaded.dt == pytest.approx(traj.dt)
    np.testing.assert_array_equal(loaded.actions, traj.actions)
    assert loaded.meta == traj.meta
    assert loaded.extras["obs_image_front"].shape == (len(traj), 8, 8, 3)


def test_resample_30fps_to_20hz():
    traj = _ee_traj(n=31, dt=1 / 30)  # 1 s
    res = traj.resample(0.05)
    assert len(res) == 21
    np.testing.assert_allclose(res.actions[0], traj.actions[0], atol=1e-6)
    np.testing.assert_allclose(res.actions[-1, :3], traj.actions[-1, :3], atol=1e-5)
    # Orientierung in der Mitte (t = 0.5 s): Drehung 0.25 rad um z
    np.testing.assert_allclose(res.actions[10, 3:7], quat_from_axis_angle([0, 0, 0.25]), atol=1e-4)
    norms = np.linalg.norm(res.actions[:, 3:7], axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_invalid_shape_rejected():
    with pytest.raises(ValueError):
        Trajectory("ee_abs", 0.05, np.zeros((10, 7)))


def test_ee_delta_resample_not_supported():
    traj = Trajectory("ee_delta", 0.05, np.zeros((5, 7)))
    with pytest.raises(NotImplementedError):
        traj.resample(0.1)


def test_quat_normalize_degenerate():
    np.testing.assert_array_equal(quat_normalize([0, 0, 0, 0]), [1, 0, 0, 0])
