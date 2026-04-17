from __future__ import annotations

import numpy as np


def build_target_tf(position, rotation_matrix=None) -> np.ndarray:
    pos = np.asarray(position, dtype=np.float64).reshape(3)
    if rotation_matrix is None:
        rotation = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
    else:
        rotation = np.asarray(rotation_matrix, dtype=np.float64).reshape(3, 3)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rotation
    T[:3, 3] = pos
    return T
