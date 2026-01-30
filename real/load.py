import numpy as np
from models.booster_t1_pgnd.booster_ids import ids as bids
joint_names = [
    "AAHead_yaw",
    "Head_pitch",
    "Left_Shoulder_Pitch",
    "Left_Shoulder_Roll",
    "Left_Elbow_Pitch",
    "Left_Elbow_Yaw",
    "Left_Wrist_Pitch",
    "Left_Wrist_Yaw",
    "Left_Hand_Roll",
    "Right_Shoulder_Pitch",
    "Right_Shoulder_Roll",
    "Right_Elbow_Pitch",
    "Right_Elbow_Yaw",
    "Right_Wrist_Pitch",
    "Right_Wrist_Yaw",
    "Right_Hand_Roll",
    "Waist",
    "Left_Hip_Pitch",
    "Left_Hip_Roll",
    "Left_Hip_Yaw",
    "Left_Knee_Pitch",
    "Left_Ankle_Pitch",
    "Left_Ankle_Roll",
    "Right_Hip_Pitch",
    "Right_Hip_Roll",
    "Right_Hip_Yaw",
    "Right_Knee_Pitch",
    "Right_Ankle_Pitch",
    "Right_Ankle_Roll",
]

# Quaternion convention in this project: wxyz

def _quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    n = np.clip(n, 1e-12, None)
    return q / n


def _quat_conj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], axis=-1)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product for wxyz quaternions."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    w = aw * bw - ax * bx - ay * by - az * bz
    x = aw * bx + ax * bw + ay * bz - az * by
    y = aw * by - ax * bz + ay * bw + az * bx
    z = aw * bz + ax * by - ay * bx + az * bw
    return np.stack([w, x, y, z], axis=-1)


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vectors v by wxyz quaternion q."""
    q = _quat_normalize(q)
    v = np.asarray(v, dtype=np.float64)
    v_as_quat = np.concatenate([np.zeros(v.shape[:-1] + (1,), dtype=np.float64), v], axis=-1)
    return _quat_mul(_quat_mul(q, v_as_quat), _quat_conj(q))[..., 1:]


def _mat3_to_quat_wxyz_batch(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrices (N,3,3) to quaternions (N,4) in wxyz order."""
    R = np.asarray(R, dtype=np.float64)
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]

    t = m00 + m11 + m22
    q = np.empty((R.shape[0], 4), dtype=np.float64)

    # t > 0
    mask = t > 0.0
    if np.any(mask):
        S = np.sqrt(t[mask] + 1.0) * 2.0
        q[mask, 0] = 0.25 * S
        q[mask, 1] = (m21[mask] - m12[mask]) / S
        q[mask, 2] = (m02[mask] - m20[mask]) / S
        q[mask, 3] = (m10[mask] - m01[mask]) / S

    # m00 is largest
    mask = (~mask) & (m00 > m11) & (m00 > m22)
    if np.any(mask):
        S = np.sqrt(1.0 + m00[mask] - m11[mask] - m22[mask]) * 2.0
        q[mask, 0] = (m21[mask] - m12[mask]) / S
        q[mask, 1] = 0.25 * S
        q[mask, 2] = (m01[mask] + m10[mask]) / S
        q[mask, 3] = (m02[mask] + m20[mask]) / S

    # m11 is largest
    mask = (~(t > 0.0)) & ~(m00 > m11) & (m11 > m22)
    if np.any(mask):
        S = np.sqrt(1.0 + m11[mask] - m00[mask] - m22[mask]) * 2.0
        q[mask, 0] = (m02[mask] - m20[mask]) / S
        q[mask, 1] = (m01[mask] + m10[mask]) / S
        q[mask, 2] = 0.25 * S
        q[mask, 3] = (m12[mask] + m21[mask]) / S

    # m22 is largest
    mask = (~(t > 0.0)) & ~((m00 > m11) & (m00 > m22)) & ~(~(m00 > m11) & (m11 > m22))
    if np.any(mask):
        S = np.sqrt(1.0 + m22[mask] - m00[mask] - m11[mask]) * 2.0
        q[mask, 0] = (m10[mask] - m01[mask]) / S
        q[mask, 1] = (m02[mask] + m20[mask]) / S
        q[mask, 2] = (m12[mask] + m21[mask]) / S
        q[mask, 3] = 0.25 * S

    # Fix sign ambiguity for continuity: ensure w >= 0
    q = _quat_normalize(q)
    neg = q[:, 0] < 0
    q[neg] *= -1.0
    return q


class RealDataLoader:
    def __init__(self, path, isaac_data):
        data = np.genfromtxt(path, delimiter=',')
        # Get initial timestamp
        st = data.shape[0]
        for c in range(data.shape[0]):
            if data[c, 0] != 0:
                st = c
                break
        self.timestamp = data[st:, 0] - data[st, 0]
        self.joint_pos = data[st:, 1:30]
        self.joint_vel = data[st:, 30:59]
        self.root_linvel_b = data[st:, 59:62]
        self.root_angvel_b = data[st:, 62:65]
        global_pos_raw = data[st:, 65:68]
        global_ori_raw = data[st:, 68:77]

        self.real_torque = data[st:, 77+5:77+5+29]
        
        dof_targets = data[st:, -29*2 - 30 - 12:-29 - 30 - 12]
        self.u_ff = data[st:, -29 - 30 - 12: -30 - 12]
        self.f = data[st:, -30 - 12: -12]
        self.com_accs = data[st:, -12:-6]
        self.com_desvel = data[st:, -6:]

        # Convert real global orientation (flattened 3x3) into wxyz quaternions
        R_real = global_ori_raw.reshape(-1, 3, 3)
        q_real = _mat3_to_quat_wxyz_batch(R_real)

        # Align real initial pose to Isaac initial pose
        if isaac_data is not None and hasattr(isaac_data, "global_pos") and hasattr(isaac_data, "global_ori"):
            p0_sim = np.asarray(isaac_data.global_pos[0], dtype=np.float64)
            q0_sim = _quat_normalize(np.asarray(isaac_data.global_ori[0], dtype=np.float64))
            p0_real = np.asarray(global_pos_raw[0], dtype=np.float64)
            q0_real = _quat_normalize(np.asarray(q_real[0], dtype=np.float64))

            # q_delta ⊗ q0_real = q0_sim  =>  q_delta = q0_sim ⊗ conj(q0_real)
            q_delta = _quat_normalize(_quat_mul(q0_sim, _quat_conj(q0_real)))

            # p_sim = R_delta * p_real + t, with t chosen to match initial positions
            p0_real_rot = _quat_rotate(q_delta, p0_real)
            t = p0_sim - p0_real_rot

            self.global_pos = _quat_rotate(q_delta, global_pos_raw) + t
            self.global_ori = _quat_normalize(_quat_mul(q_delta[None, :], q_real))
        else:
            self.global_pos = global_pos_raw
            self.global_ori = q_real

        self.dof_targets = dof_targets
        self.joint_names = joint_names
        self.name_to_idx = {name: i for i, name in enumerate(joint_names)}

class IsaacDataLoader:
    def __init__(self, path):
        data = np.load(path)
        self.joint_names = joint_names
        self.name_to_idx = {name: i for i, name in enumerate(joint_names)}
        self.timestamp = np.arange(data["sim_action"].shape[0]) * 0.02
        self.joint_pos = data["joint_pos"][:, 0, :][:, bids["isaac_to_mj"]]
        self.joint_vel = data["joint_vel"][:, 0, :][:, bids["isaac_to_mj"]]
        self.obs = data["sim_obs"][:, 0, :]
        e_ = 29
        base_linvel = self.obs[:, e_ * 2: e_ * 2 + 3]
        base_angvel = self.obs[:, e_ * 2 + 3: e_ * 2 + 6]
        self.global_pos = data["sim_pos"][:, 0, 0, :]
        self.global_ori = data["sim_ori"][:, 0, :]
        self.root_linvel_b = base_linvel
        self.root_angvel_b = base_angvel
        self.dof_targets = data["sim_des_joint_pos"][:, 0, :29]