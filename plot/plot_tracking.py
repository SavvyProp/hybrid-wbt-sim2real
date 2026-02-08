import numpy as np
import matplotlib.pyplot as plt

run = "lafan_jumps"


def _quat_normalize(q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    q = np.asarray(q)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.clip(n, eps, None)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q)
    return np.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product for wxyz quaternions."""
    a = np.asarray(a)
    b = np.asarray(b)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    w = aw * bw - ax * bx - ay * by - az * bz
    x = aw * bx + ax * bw + ay * bz - az * by
    y = aw * by - ax * bz + ay * bw + az * bx
    z = aw * bz + ax * by - ay * bx + az * bw
    return np.stack([w, x, y, z], axis=-1)


def _quat_rotate(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector(s) v by quaternion(s) q (wxyz)."""
    q_wxyz = _quat_normalize(q_wxyz)
    v = np.asarray(v)
    vq = np.concatenate([np.zeros(v.shape[:-1] + (1,), dtype=v.dtype), v], axis=-1)
    return _quat_mul(_quat_mul(q_wxyz, vq), _quat_conj(q_wxyz))[..., 1:]


def compute_base_local_velocity(world_vel: np.ndarray, base_ori_wxyz: np.ndarray) -> np.ndarray:
    """Convert world linear velocity to base-frame (local) linear velocity.

    Assumes base_ori_wxyz rotates vectors from base->world. Then world->base uses conj(q).

    Args:
        world_vel: (..., 3) linear velocity in world frame.
        base_ori_wxyz: (..., 4) base orientation quaternion (wxyz) in world.

    Returns:
        (..., 3) linear velocity expressed in base frame.
    """
    q = _quat_normalize(base_ori_wxyz)
    return _quat_rotate(_quat_conj(q), world_vel)


def load_data(model, run):
    isaac_data = np.load("data/{}/{}/tracking_play_data.npz".format(model, run))
    mj_data = np.load("data/{}/{}/mj_track.npz".format(model, run))

    print(isaac_data)
    print(mj_data)

    ref_pos = isaac_data["ref_pos"][:, 0, :, :]
    ref_vel = isaac_data["ref_vel"][:, 0, :, :]
    ref_angvel = isaac_data["ref_angvel"][:, 0, :, :]

    is_pos = np.mean(isaac_data["sim_pos"], axis=1)
    is_vel = np.mean(isaac_data["sim_vel"], axis=1)
    is_angvel = np.mean(isaac_data["sim_angvel"], axis=1)

    is_joint_pos = np.mean(isaac_data["joint_pos"], axis=1)
    is_joint_torque = np.mean(isaac_data["joint_torque"], axis=1)

    mj_pos = mj_data["body_pos"]  # - mj_data["body_pos"][0:1, :, :] + is_pos[0:1, :, :]
    mj_vel = mj_data["body_vel"]
    mj_angvel = mj_data["body_angvel"]

    mj_joint_pos = mj_data["joint_pos"]
    mj_joint_torque = mj_data["joint_torque"]

    mj_base_ori = mj_data["body_ori"]
    is_base_ori = np.mean(isaac_data["sim_ori"], axis=1)
    is_base_ori = is_base_ori / np.linalg.norm(is_base_ori, axis=-1, keepdims=True)

    # Base-frame local linear velocity: rotate world velocity into base frame using inverse orientation.
    # Assumes base quaternion is wxyz (consistent with existing normalization usage).
    is_base_local_vel = compute_base_local_velocity(is_vel[:, 0, :], is_base_ori)
    mj_base_local_vel = compute_base_local_velocity(mj_vel[:, 0, :], mj_base_ori)

    output_dict = {
        "ref_pos": ref_pos,
        "ref_vel": ref_vel,
        "ref_angvel": ref_angvel,
        "is_pos": is_pos,
        "is_vel": is_vel,
        "is_angvel": is_angvel,
        "mj_pos": mj_pos,
        "mj_vel": mj_vel,
        "mj_angvel": mj_angvel,
        "is_joint_pos": is_joint_pos,
        "is_joint_torque": is_joint_torque,
        "mj_joint_pos": mj_joint_pos,
        "mj_joint_torque": mj_joint_torque,
        "is_base_ori": is_base_ori,
        "mj_base_ori": mj_base_ori,
        "is_base_local_vel": is_base_local_vel,
        "mj_base_local_vel": mj_base_local_vel,
    }
    return output_dict

pd_data = load_data("pd", run)
ft_data = load_data("ft", run)


pd_mse = np.mean(np.square(np.linalg.norm(pd_data["mj_vel"][:, 0, :] - pd_data["is_vel"][:, 0, :], axis = -1)))
ft_mse = np.mean(np.square(np.linalg.norm(ft_data["mj_vel"][:, 0, :] - ft_data["is_vel"][:, 0, :], axis = -1)))

def eef_feature_error(key, eef_num):
    pd_error = np.linalg.norm(pd_data["mj_{}".format(key)][:, eef_num, :]
                           - pd_data["is_{}".format(key)][:, eef_num, :], axis = -1)
    ft_error = np.linalg.norm(ft_data["mj_{}".format(key)][:, eef_num, :]
                           - ft_data["is_{}".format(key)][:, eef_num, :], axis = -1)
    rms_pd = np.sqrt((np.mean(np.square(pd_error[:300])) / 3))
    rms_ft = np.sqrt((np.mean(np.square(ft_error[:300])) / 3))
    print("PD Error: ", rms_pd)
    print("FT Error: ", rms_ft)

def base_local_vel_error():
    pd_error = np.linalg.norm(pd_data["mj_base_local_vel"]
                              - pd_data["is_base_local_vel"], axis=-1)
    ft_error = np.linalg.norm(ft_data["mj_base_local_vel"]
                              - ft_data["is_base_local_vel"], axis=-1)
    rms_pd = np.sqrt((np.mean(np.square(pd_error[:300])) / 3))
    rms_ft = np.sqrt((np.mean(np.square(ft_error[:300])) / 3))
    print("PD Error: ", rms_pd)
    print("FT Error: ", rms_ft)

def eef_ref_err(key, eef_num):
    pd_error = np.linalg.norm(pd_data["mj_{}".format(key)][:, eef_num, :]
                           - pd_data["ref_{}".format(key)][:, eef_num, :], axis = -1)
    ft_error = np.linalg.norm(ft_data["mj_{}".format(key)][:, eef_num, :]
                           - ft_data["ref_{}".format(key)][:, eef_num, :], axis = -1)
    rms_pd = np.sqrt((np.mean(np.square(pd_error[0:])) / 3))
    rms_ft = np.sqrt((np.mean(np.square(ft_error[0:])) / 3))
    print("PD Error: ", rms_pd)
    print("FT Error: ", rms_ft)

def eef_is_ref_err(key, eef_num):
    pd_error = np.linalg.norm(pd_data["is_{}".format(key)][:, eef_num, :]
                           - pd_data["ref_{}".format(key)][:, eef_num, :], axis = -1)
    ft_error = np.linalg.norm(ft_data["is_{}".format(key)][:, eef_num, :]
                           - ft_data["ref_{}".format(key)][:, eef_num, :], axis = -1)
    rms_pd = np.sqrt((np.mean(np.square(pd_error[0:])) / 3))
    rms_ft = np.sqrt((np.mean(np.square(ft_error[0:])) / 3))
    print("PD Error: ", rms_pd)
    print("FT Error: ", rms_ft)


def quat_angular_error_rad(q_a: np.ndarray, q_b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Angular distance between two quaternions in radians.

    Supports shapes (..., 4). Uses |dot(q1, q2)| to make it sign-invariant.
    Returns shape (...,).
    """
    q_a = _quat_normalize(q_a, eps=eps)
    q_b = _quat_normalize(q_b, eps=eps)
    dot = np.sum(q_a * q_b, axis=-1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def plot_base_orientation_error(range=None, title: str = "Base orientation angular error", dt: float = 0.02):
    """Plot base orientation angular error (radians) between Isaac and MuJoCo.

    Plots two curves: PD and LCC (ft), where each is the angular error between
    is_base_ori and mj_base_ori.

    Args:
        range: Optional (start, end) indices within the trajectory.
        title: Plot title.
        dt: Timestep for x-axis.
    """
    n = pd_data["is_base_ori"].shape[0]
    if range is None:
        start, end = 0, n
    else:
        if len(range) != 2:
            raise ValueError("range must be a tuple (start, end)")
        start, end = int(range[0]), int(range[1])

    if not (0 <= start < end <= n):
        raise ValueError(f"Invalid range {(start, end)} for trajectory length {n}.")

    t = np.arange(start, end) * dt

    pd_err = quat_angular_error_rad(pd_data["is_base_ori"][start:end], pd_data["mj_base_ori"][start:end])
    ft_err = quat_angular_error_rad(ft_data["is_base_ori"][start:end], ft_data["mj_base_ori"][start:end])

    fig, axp = plt.subplots(figsize=(10, 4))
    axp.plot(t, pd_err, label="PD", color="tab:orange", linewidth=1.8)
    axp.plot(t, ft_err, label="LCC (ft)", color="tab:green", linewidth=1.8)

    axp.set_title(title)
    axp.set_xlabel("Time (s)")
    axp.set_ylabel("Angular error (rad)")

    axp.grid(True, which="major", linestyle="--", linewidth=0.8, alpha=0.6)
    axp.minorticks_on()
    axp.grid(True, which="minor", linestyle=":", linewidth=0.5, alpha=0.35)

    axp.legend(loc="best", frameon=True)
    fig.tight_layout()
    plt.show()


def plot_base_local_velocity_component(
    axis: int,
    range=None,
    title: str | None = None,
    dt: float = 0.02,
):
    """Plot base-frame (local) linear velocity component for Isaac vs MuJoCo.

    Uses precomputed entries in pd_data/ft_data:
      - is_base_local_vel: (T, 3)
      - mj_base_local_vel: (T, 3)

    Plots four curves:
      - PD (Isaac), PD (MuJoCo)
      - LCC (Isaac), LCC (MuJoCo)

    Args:
        axis: Component index {0,1,2} corresponding to {x,y,z} in the base frame.
        range: Optional (start, end) indices within the trajectory.
        title: Optional plot title. If None, a default title is used.
        dt: Timestep for x-axis.
    """
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1, or 2")

    n = pd_data["is_base_local_vel"].shape[0]
    if range is None:
        start, end = 0, n
    else:
        if len(range) != 2:
            raise ValueError("range must be a tuple (start, end)")
        start, end = int(range[0]), int(range[1])

    if not (0 <= start < end <= n):
        raise ValueError(f"Invalid range {(start, end)} for trajectory length {n}.")

    t = np.arange(start, end) * dt

    pd_is = pd_data["is_base_local_vel"][start:end, axis]
    pd_mj = pd_data["mj_base_local_vel"][start:end, axis]
    ft_is = ft_data["is_base_local_vel"][start:end, axis]
    ft_mj = ft_data["mj_base_local_vel"][start:end, axis]

    fig, axp = plt.subplots(figsize=(10, 4))

    pd_color = "tab:orange"
    lcc_color = "tab:green"
    is_style = "--"
    mj_style = ":"

    axp.plot(t, pd_is, label="PD (Isaac)", color=pd_color, linestyle=is_style, linewidth=1.6)
    axp.plot(t, pd_mj, label="PD (MuJoCo)", color=pd_color, linestyle=mj_style, linewidth=1.6)
    axp.plot(t, ft_is, label="LCC (Isaac)", color=lcc_color, linestyle=is_style, linewidth=1.6)
    axp.plot(t, ft_mj, label="LCC (MuJoCo)", color=lcc_color, linestyle=mj_style, linewidth=1.6)

    axis_name = ("x", "y", "z")[axis]
    if title is None:
        title = f"Base local linear velocity ({axis_name})"

    axp.set_title(title)
    axp.set_xlabel("Time (s)")
    axp.set_ylabel("Local linear velocity (m/s)")

    axp.grid(True, which="major", linestyle="--", linewidth=0.8, alpha=0.6)
    axp.minorticks_on()
    axp.grid(True, which="minor", linestyle=":", linewidth=0.5, alpha=0.35)

    axp.legend(loc="best", frameon=True)
    fig.tight_layout()
    plt.show()


def plot_base_local_velocity(range=None, dt: float = 0.02, title_prefix: str = ""):
    """Convenience wrapper to plot x/y/z base local linear velocity components."""
    prefix = f"{title_prefix} - " if title_prefix else ""
    plot_base_local_velocity_component(0, range=range, dt=dt, title=f"{prefix}Base local linear velocity (x)")
    plot_base_local_velocity_component(1, range=range, dt=dt, title=f"{prefix}Base local linear velocity (y)")
    plot_base_local_velocity_component(2, range=range, dt=dt, title=f"{prefix}Base local linear velocity (z)")


def plot_eef_feature(key, eef_num, axis, range=None, title_prefix: str = ""):
    """Plot end-effector feature time series with labeled axes, units, and grid.

    Args:
        key: One of {"vel", "angvel", "pos"}.
        eef_num: End-effector index.
        axis: Component index (0, 1, 2).
        range: Optional (start, end) indices within the trajectory.
        title_prefix: Optional string prepended to the plot title.
    """
    key_to_unit = {
        "vel": "m/s",
        "angvel": "rad/s",
        "pos": "position",
    }
    if key not in key_to_unit:
        raise ValueError(f"Unknown key '{key}'. Expected one of {list(key_to_unit.keys())}.")

    n = pd_data[f"ref_{key}"].shape[0]
    if range is None:
        idx = (0, n)
    else:
        if len(range) != 2:
            raise ValueError("range must be a tuple (start, end)")
        idx = (int(range[0]), int(range[1]))

    start, end = idx
    if not (0 <= start < end <= n):
        raise ValueError(f"Invalid range {idx} for trajectory length {n}.")

    dt = 0.02
    t = np.arange(start, end) * dt

    fig, axp = plt.subplots(figsize=(10, 4))

    # Styling rules:
    # - Reference is always blue.
    # - PD curves share one color; LCC (ft) curves share another color.
    # - Within PD/LCC, Isaac vs MuJoCo are distinguished by dash patterns.
    ref_color = "tab:blue"
    pd_color = "tab:orange"
    lcc_color = "tab:green"

    # Isaac vs MuJoCo style within a controller color group
    is_style = "--"
    mj_style = ":"

    axp.plot(
        t,
        pd_data[f"ref_{key}"][start:end, eef_num, axis],
        label="ref",
        color=ref_color,
        linestyle="-",
        linewidth=2.0,
    )

    axp.plot(
        t,
        pd_data[f"is_{key}"][start:end, eef_num, axis],
        label="PD (Isaac)",
        color=pd_color,
        linestyle=is_style,
        linewidth=1.6,
    )
    axp.plot(
        t,
        pd_data[f"mj_{key}"][start:end, eef_num, axis],
        label="PD (MuJoCo)",
        color=pd_color,
        linestyle=mj_style,
        linewidth=1.6,
    )

    axp.plot(
        t,
        ft_data[f"is_{key}"][start:end, eef_num, axis],
        label="LCC (Isaac)",
        color=lcc_color,
        linestyle=is_style,
        linewidth=1.6,
    )
    axp.plot(
        t,
        ft_data[f"mj_{key}"][start:end, eef_num, axis],
        label="LCC (MuJoCo)",
        color=lcc_color,
        linestyle=mj_style,
        linewidth=1.6,
    )

    unit = key_to_unit[key]
    prefix = f"{title_prefix} - " if title_prefix else ""
    axp.set_title(f"{prefix}")
    axp.set_xlabel("Time (s)")
    axp.set_ylabel(f"{key} ({unit})")

    axp.grid(True, which="major", linestyle="--", linewidth=0.8, alpha=0.6)
    axp.minorticks_on()
    axp.grid(True, which="minor", linestyle=":", linewidth=0.5, alpha=0.35)

    axp.legend(loc="best", frameon=True)
    fig.tight_layout()
    plt.show()
    


eef_feature_error("pos", 0)
base_local_vel_error()
#eef_ref_err("pos", 0)
#eef_is_ref_err("pos", 0)
plot_eef_feature("pos", 0, 0, title_prefix = "Base X Axis Position")
plot_eef_feature("pos", 0, 1, title_prefix = "Base Y Axis Position")
plot_base_orientation_error(title="Base orientation error: Isaac vs MuJoCo")
plot_base_local_velocity(title_prefix="Isaac vs MuJoCo")
