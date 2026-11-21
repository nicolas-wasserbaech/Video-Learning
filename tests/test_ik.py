import numpy as np

from vidlearn.sim.ik import DiffIK, quat_error, quat_from_axis_angle, quat_mul, quat_slerp, topdown_quat
from vidlearn.sim.scene import HOME_QPOS, SceneConfig, build_model


def test_home_pose_points_down():
    ik = DiffIK(build_model(SceneConfig(cubes=())))
    pos, quat = ik.forward(HOME_QPOS)
    assert 0.25 < pos[0] < 0.35 and abs(pos[1]) < 1e-3 and 0.4 < pos[2] < 0.55
    assert np.linalg.norm(quat_error(topdown_quat(0.0), quat)) < 1e-2


def test_ik_converges_on_random_targets():
    ik = DiffIK(build_model(SceneConfig(cubes=())))
    rng = np.random.default_rng(0)
    for _ in range(25):
        target = rng.uniform([0.3, -0.3, 0.03], [0.65, 0.3, 0.4])
        quat = topdown_quat(rng.uniform(-np.pi / 2, np.pi / 2))
        q, pos_err, rot_err = ik.solve(target, quat, HOME_QPOS, max_iters=300)
        assert pos_err < 5e-3, (target, pos_err)
        assert rot_err < 2e-2
        assert np.all(q >= ik.lo - 1e-9) and np.all(q <= ik.hi + 1e-9)


def test_quaternion_helpers():
    q = quat_from_axis_angle([0, 0, np.pi / 2])
    np.testing.assert_allclose(quat_error(q, [1, 0, 0, 0]), [0, 0, np.pi / 2], atol=1e-9)
    np.testing.assert_allclose(quat_mul(q, q), quat_from_axis_angle([0, 0, np.pi]), atol=1e-9)
    half = quat_slerp([1, 0, 0, 0], q, 0.5)
    np.testing.assert_allclose(half, quat_from_axis_angle([0, 0, np.pi / 4]), atol=1e-9)
