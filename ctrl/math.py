import numpy as np

# Quaternion utilities implemented in NumPy. All quaternions are in (w, x, y, z) format.


def quat_inv(q: np.ndarray) -> np.ndarray:
    """Return quaternion inverse for an array of quaternions.

    Args:
        q: Quaternion(s) in (w, x, y, z) with shape (..., 4).

    Returns:
        Quaternion inverse with same shape.
    """

    q = np.asarray(q)
    # Conjugate
    q_conj = q.copy()
    q_conj[..., 1:] *= -1.0
    # Norm squared
    norm_sq = np.sum(q * q, axis=-1, keepdims=True)
    return q_conj / norm_sq


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions.

    Args:
        q1: First quaternion(s) (w, x, y, z) with shape (..., 4).
        q2: Second quaternion(s) (w, x, y, z) with shape (..., 4).

    Returns:
        Product quaternion(s) with shape (..., 4).
    """

    q1 = np.asarray(q1)
    q2 = np.asarray(q2)

    w1, x1, y1, z1 = np.split(q1, 4, axis=-1)
    w2, x2, y2, z2 = np.split(q2, 4, axis=-1)

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return np.concatenate([w, x, y, z], axis=-1)


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vectors by quaternion(s).

    Args:
        q: Quaternion(s) (w, x, y, z) with shape (..., 4).
        v: Vector(s) with shape (..., 3).

    Returns:
        Rotated vector(s) with shape (..., 3).
    """

    q = np.asarray(q)
    v = np.asarray(v)

    # Convert vectors to pure imaginary quaternions (0, v)
    zeros = np.zeros((*v.shape[:-1], 1), dtype=v.dtype)
    v_quat = np.concatenate([zeros, v], axis=-1)

    q_inv = quat_inv(q)
    # q * v * q^{-1}
    return quat_mul(quat_mul(q, v_quat), q_inv)[..., 1:]


def subtract_frame_transforms(
    t01: np.ndarray,
    q01: np.ndarray,
    t02: np.ndarray | None = None,
    q02: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract transformations between two reference frames into a stationary frame using NumPy.

    This mirrors the Isaac Lab Torch implementation but operates on NumPy arrays.

    It performs the transformation operation: ``T_12 = T_01^{-1} x T_02``,
    where ``T_AB`` is the homogeneous transformation matrix from frame A to B.

    Args:
        t01: Position of frame 1 w.r.t. frame 0. Shape is (N, 3).
        q01: Quaternion orientation of frame 1 w.r.t. frame 0 in (w, x, y, z). Shape is (N, 4).
        t02: Position of frame 2 w.r.t. frame 0. Shape is (N, 3). If ``None``, position is assumed zero.
        q02: Quaternion orientation of frame 2 w.r.t. frame 0 in (w, x, y, z). Shape is (N, 4).
             If ``None``, orientation is assumed identity.

    Returns:
        Tuple ``(t12, q12)`` where both are NumPy arrays with shapes (N, 3) and (N, 4).
    """

    # compute orientation
    q10 = quat_inv(q01)
    if q02 is not None:
        q12 = quat_mul(q10, q02)
    else:
        q12 = q10

    # compute translation
    if t02 is not None:
        t12 = quat_apply(q10, t02 - t01)
    else:
        t12 = quat_apply(q10, -t01)

    return t12, q12


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """
    Convert quaternion(s) (w, x, y, z) to 3x3 rotation matrix/matrices.

    Args:
        q: Array of quaternions with shape (..., 4).

    Returns:
        Array of rotation matrices with shape (..., 3, 3).
    """
    q = np.asarray(q)
    w, x, y, z = np.split(q, 4, axis=-1)

    # Normalize to be safe (no-op if already unit)
    norm = np.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    ww, xx, yy, zz = w*w, x*x, y*y, z*z
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z

    r00 = ww + xx - yy - zz
    r01 = 2 * (xy - wz)
    r02 = 2 * (xz + wy)

    r10 = 2 * (xy + wz)
    r11 = ww - xx + yy - zz
    r12 = 2 * (yz - wx)

    r20 = 2 * (xz - wy)
    r21 = 2 * (yz + wx)
    r22 = ww - xx - yy + zz

    return np.concatenate(
        [
            np.concatenate([r00, r01, r02], axis=-1)[..., None, :],
            np.concatenate([r10, r11, r12], axis=-1)[..., None, :],
            np.concatenate([r20, r21, r22], axis=-1)[..., None, :],
        ],
        axis=-2,
    )