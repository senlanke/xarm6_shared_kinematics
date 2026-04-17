from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


from xarm6_shared_kinematics import build_target_tf  # noqa: E402,F401


def test_build_target_tf_writes_position_into_last_column():
    pos = np.array([0.2, -0.1, 0.5], dtype=np.float64)

    T = build_target_tf(pos)

    assert T.shape == (4, 4)
    assert np.allclose(T[:3, 3], pos)
    assert np.allclose(T[3], [0.0, 0.0, 0.0, 1.0])


def test_build_target_tf_uses_explicit_rotation_matrix():
    pos = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    R = np.eye(3, dtype=np.float64)

    T = build_target_tf(pos, rotation_matrix=R)

    assert np.allclose(T[:3, :3], R)
    assert np.allclose(T[:3, 3], pos)
