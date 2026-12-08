from typing import Tuple
import numpy as np
from scipy.spatial.transform import Rotation


def get_rotation_translation_from_transform(transform: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    r"""Get rotation matrix and translation vector from rigid transform matrix.

    Args:
        transform (array): (4, 4)

    Returns:
        rotation (array): (3, 3)
        translation (array): (3,)
    """
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    return rotation, translation


def random_sample_rotation(rotation_factor: float = 1.0) -> np.ndarray:
    """Return a 3-by-3 rotation sampled from independent ZYX Euler angles in [0,
    2*pi*rotation_factor) for positive rotation_factor.
    """
    # angle_z, angle_y, angle_x
    euler = np.random.rand(3) * np.pi * 2 * rotation_factor  # (0, 2 * pi / rotation_range)
    rotation = Rotation.from_euler('zyx', euler).as_matrix()
    return rotation
