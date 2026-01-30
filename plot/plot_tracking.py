import numpy as np
import matplotlib.pyplot as plt

run = "CMU_41_02"

def load_data(model, run):
    isaac_data = np.load("data/{}/{}/tracking_play_data.npz".format(model, run))
    mj_data = np.load("data/{}/{}/mj_track.npz".format(model, run))

    print(isaac_data)
    print(mj_data)

    ref_pos = isaac_data["ref_pos"][:, 0, :, :]
    ref_vel = isaac_data["ref_vel"][:, 0, :, :]
    ref_angvel = isaac_data["ref_angvel"][:, 0, :, :]

    is_pos = isaac_data["sim_pos"][:, 0, :, :]
    is_vel = np.mean(isaac_data["sim_vel"], axis = 1)
    is_angvel = np.mean(isaac_data["sim_angvel"], axis = 1)

    is_joint_pos = np.mean(isaac_data["joint_pos"], axis = 1)
    is_joint_torque = np.mean(isaac_data["joint_torque"], axis = 1)

    mj_pos = mj_data["body_pos"]# - mj_data["body_pos"][0:1, :, :] + is_pos[0:1, :, :]
    mj_vel = mj_data["body_vel"]
    mj_angvel = mj_data["body_angvel"]

    mj_joint_pos = mj_data["joint_pos"]
    mj_joint_torque = mj_data["joint_torque"]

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
    rms_pd = np.sqrt((np.mean(np.square(pd_error[0:450])) / 3))
    rms_ft = np.sqrt((np.mean(np.square(ft_error[0:450])) / 3))
    print("PD Error: ", rms_pd)
    print("FT Error: ", rms_ft)

def eef_ref_err(key, eef_num):
    pd_error = np.linalg.norm(pd_data["mj_{}".format(key)][:, eef_num, :]
                           - pd_data["ref_{}".format(key)][:, eef_num, :], axis = -1)
    ft_error = np.linalg.norm(ft_data["mj_{}".format(key)][:, eef_num, :]
                           - ft_data["ref_{}".format(key)][:, eef_num, :], axis = -1)
    rms_pd = np.sqrt((np.mean(np.square(pd_error[0:450])) / 3))
    rms_ft = np.sqrt((np.mean(np.square(ft_error[0:450])) / 3))
    print("PD Error: ", rms_pd)
    print("FT Error: ", rms_ft)

def eef_is_ref_err(key, eef_num):
    pd_error = np.linalg.norm(pd_data["is_{}".format(key)][:, eef_num, :]
                           - pd_data["ref_{}".format(key)][:, eef_num, :], axis = -1)
    ft_error = np.linalg.norm(ft_data["is_{}".format(key)][:, eef_num, :]
                           - ft_data["ref_{}".format(key)][:, eef_num, :], axis = -1)
    rms_pd = np.sqrt((np.mean(np.square(pd_error[0:450])) / 3))
    rms_ft = np.sqrt((np.mean(np.square(ft_error[0:450])) / 3))
    print("PD Error: ", rms_pd)
    print("FT Error: ", rms_ft)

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

def max_angacc(angvel_series, dt: float = 0.02, *, smooth_window: int | None = None, return_series: bool = False):
    """Compute maximum angular acceleration from an angular-velocity time series.

    Args:
        angvel_series: Array shaped (T, 3) or (T,) containing angular velocity.
        dt: Timestep in seconds.
        smooth_window: Optional odd window length for a simple moving-average
            applied to the computed acceleration (helps reduce noise).
        return_series: If True, also return the full angular-acceleration series.

    Returns:
        If return_series is False:
            (max_acc, max_idx, max_time)
        Else:
            (max_acc, max_idx, max_time, angacc)
        where max_acc is the peak magnitude (same units as angvel/dt).
    """
    angvel = np.asarray(angvel_series)
    if angvel.ndim not in (1, 2):
        raise ValueError(f"angvel_series must be 1D or 2D, got shape {angvel.shape}")
    if angvel.shape[0] < 2:
        raise ValueError("Need at least 2 timesteps to compute acceleration")
    if dt <= 0:
        raise ValueError("dt must be > 0")

    # Central differences for interior points, first differences at boundaries.
    angacc = np.gradient(angvel, dt, axis=0)

    if smooth_window is not None:
        w = int(smooth_window)
        if w < 1 or w % 2 == 0:
            raise ValueError("smooth_window must be a positive odd integer")
        kernel = np.ones(w, dtype=float) / w
        if angacc.ndim == 1:
            angacc = np.convolve(angacc, kernel, mode="same")
        else:
            angacc = np.vstack(
                [np.convolve(angacc[:, i], kernel, mode="same") for i in range(angacc.shape[1])]
            ).T

    mag = np.abs(angacc) if angacc.ndim == 1 else np.linalg.norm(angacc, axis=-1)
    max_idx = int(np.argmax(mag))
    max_acc = float(mag[max_idx])
    max_time = max_idx * float(dt)

    if return_series:
        return max_acc, max_idx, max_time, angacc
    return max_acc, max_idx, max_time

def plot_joint_pos(joint_index):
    plt.plot(pd_data["is_joint_pos"][:, joint_index], label = "pd_is")
    plt.plot(pd_data["mj_joint_pos"][:, joint_index], label = "pd_mj")
    plt.plot(ft_data["is_joint_pos"][:, joint_index], label = "ft_is")
    plt.plot(ft_data["mj_joint_pos"][:, joint_index], label = "ft_mj")
    plt.plot()
    plt.legend()
    plt.show()

result = max_angacc(ft_data["ref_angvel"][0:400, 0, :])
print("Max angular acceleration (|dω/dt|):", result[0], "at index", result[1], "time", result[2], "s")

eef_feature_error("pos", 0)
eef_ref_err("pos", 0)
eef_is_ref_err("pos", 0)
plot_eef_feature("pos", 0, 0, range = [0, 450], title_prefix = "Base X Axis Position")
plot_joint_pos(17)