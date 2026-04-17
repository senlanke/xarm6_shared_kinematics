from pathlib import Path
import sys

import numpy as np
import pinocchio as pin


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


from xarm6_shared_kinematics import (  # noqa: E402,F401
    XArm6CasadiIKSolver,
    build_target_tf,
    default_xarm6_mjcf_path,
)

EE_SITE_TEST_ROTATION = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)
START_Q = np.array([0.0, -1.7453292519943295, -0.5235987755982988, 0.0, 0.6981317007977318, 0.0], dtype=np.float64)


def test_default_xarm6_mjcf_path_exists():
    path = default_xarm6_mjcf_path()

    assert path.exists()
    assert path.name == "xarm6.xml"
    assert "improved_rrt_robot/assets/ufactory_xarm6" in str(path)


def test_solver_builds_from_default_mjcf():
    solver = XArm6CasadiIKSolver(ee_frame="ee_site")

    solver.build_from_mjcf(default_xarm6_mjcf_path())


def test_solver_reachable_pose_returns_success():
    solver = XArm6CasadiIKSolver(ee_frame="ee_site")
    solver.build_from_mjcf(default_xarm6_mjcf_path())
    T = build_target_tf(
        np.array([0.30, 0.0, 0.10], dtype=np.float64),
        rotation_matrix=EE_SITE_TEST_ROTATION,
    )

    q, info = solver.solve(T, q_init=START_Q)

    assert q.shape == (6,)
    assert bool(info["success"]) is True


def test_solver_unreachable_pose_reports_failure_without_debugger():
    solver = XArm6CasadiIKSolver(ee_frame="ee_site")
    solver.build_from_mjcf(default_xarm6_mjcf_path())
    T = build_target_tf(
        np.array([10.0, 10.0, 10.0], dtype=np.float64),
        rotation_matrix=EE_SITE_TEST_ROTATION,
    )

    q, info = solver.solve(T, q_init=START_Q)

    assert q.shape == (6,)
    assert bool(info["success"]) is False
    assert info["failure_reason"] in {"position_tolerance_exceeded", "solver_exception"}
    assert np.isfinite(float(info["pos_error"]))
    assert np.allclose(q, info["q_solution"])


def test_default_xarm6_mjcf_builds_single_chain_with_ee_site():
    robot = pin.RobotWrapper.BuildFromMJCF(str(default_xarm6_mjcf_path()))
    frame_names = [frame.name for frame in robot.model.frames]

    assert robot.model.nq == 6
    assert robot.model.nv == 6
    assert "ee_site" in frame_names
