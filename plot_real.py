import numpy as np
from real.load import IsaacDataLoader, RealDataLoader
import matplotlib.pyplot as plt

ref_data = IsaacDataLoader("data/pd/CMU_41_02/tracking_play_data.npz")
real_data = RealDataLoader("data/real_ft/CMU_41_02/booster_obs_log.csv", ref_data)


to_plot = [
    "Left_Ankle_Pitch",
    "Right_Ankle_Pitch",
    "Left_Knee_Pitch",
    "Right_Knee_Pitch",
]


def _get_joint_indices(data: RealDataLoader, joint_names):
    missing = [n for n in joint_names if n not in data.name_to_idx]
    if missing:
        raise KeyError(f"Unknown joint names: {missing}. Available: {list(data.name_to_idx.keys())}")
    return [data.name_to_idx[n] for n in joint_names]


def _overlay_series(ax, t, y, label, *, linestyle="-", alpha=1.0):
    ax.plot(t, y, label=label, linestyle=linestyle, alpha=alpha)


def plot_joint_pos(
    real: RealDataLoader = real_data,
    ref: IsaacDataLoader | None = ref_data,
    joint_names=to_plot,
    *,
    show: bool = True,
    plot_targets: bool = True,
):
    """Plot joint positions (rad) for the given joints vs time, overlaying real and reference.

    If plot_targets=True, also plot dof_targets for each joint (if present).
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=120)

    t_r = real.timestamp
    idxs_r = _get_joint_indices(real, joint_names)
    for name, i in zip(joint_names, idxs_r):
        _overlay_series(ax, t_r, real.joint_pos[:, i], f"real:{name}", linestyle="-")
        if plot_targets and hasattr(real, "dof_targets") and real.dof_targets is not None:
            _overlay_series(ax, t_r, real.u_ff[:, i], f"real:target:{name}", linestyle=":", alpha=0.9)

    if ref is not None:
        t_ref = ref.timestamp
        idxs_ref = _get_joint_indices(ref, joint_names)
        for name, i in zip(joint_names, idxs_ref):
            _overlay_series(ax, t_ref, ref.joint_pos[:, i], f"ref:{name}", linestyle="--", alpha=0.85)
            if plot_targets and hasattr(ref, "dof_targets") and ref.dof_targets is not None:
                _overlay_series(ax, t_ref, ref.dof_targets[:, i], f"ref:target:{name}", linestyle="-.", alpha=0.85)

    ax.set_title("Joint positions")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position [rad]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", ncol=2, fontsize=8)
    fig.tight_layout()

    if show:
        plt.show()
    return fig, ax


def plot_joint_vel(
    real: RealDataLoader = real_data,
    ref: IsaacDataLoader | None = ref_data,
    joint_names=to_plot,
    *,
    show: bool = True,
):
    """Plot joint velocities (rad/s) for the given joints vs time, overlaying real and reference."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=120)

    t_r = real.timestamp
    idxs_r = _get_joint_indices(real, joint_names)
    for name, i in zip(joint_names, idxs_r):
        _overlay_series(ax, t_r, real.joint_vel[:, i], f"real:{name}", linestyle="-")

    if ref is not None:
        t_ref = ref.timestamp
        idxs_ref = _get_joint_indices(ref, joint_names)
        for name, i in zip(joint_names, idxs_ref):
            _overlay_series(ax, t_ref, ref.joint_vel[:, i], f"ref:{name}", linestyle="--", alpha=0.85)

    ax.set_title("Joint velocities")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("velocity [rad/s]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", ncol=2, fontsize=8)
    fig.tight_layout()

    if show:
        plt.show()
    return fig, ax


def plot_base_linvel(
    real: RealDataLoader = real_data,
    ref: IsaacDataLoader | None = ref_data,
    *,
    show: bool = True,
    components=("x", "y", "z"),
):
    """Plot base linear velocity in base frame (m/s) vs time, overlaying real and reference."""
    comp_to_col = {"x": 0, "y": 1, "z": 2}
    cols = [comp_to_col[c] for c in components]

    fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=120)

    t_r = real.timestamp
    for c, col in zip(components, cols):
        _overlay_series(ax, t_r, real.root_linvel_b[:, col], f"real:v_{c}", linestyle="-")

    if ref is not None:
        t_ref = ref.timestamp
        for c, col in zip(components, cols):
            _overlay_series(ax, t_ref, ref.root_linvel_b[:, col], f"ref:v_{c}", linestyle="--", alpha=0.85)

    ax.set_title("Base linear velocity (body frame)")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("linvel [m/s]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", ncol=2, fontsize=8)
    fig.tight_layout()

    if show:
        plt.show()
    return fig, ax


def plot_com_vel_acc_and_root_linvel(
    real: RealDataLoader = real_data,
    *,
    show: bool = True,
    components=("x", "y", "z"),
    plot_com_desvel: bool = True,
):
    """Overlay COM velocity command, COM linear acceleration, and measured base linear velocity.

    Plots (body frame):
      - real.root_linvel_b[:, 0:3]
      - real.com_accs[:, 0:3]
      - real.com_desvel[:, 0:3] (if present and plot_com_desvel=True)
    """
    comp_to_col = {"x": 0, "y": 1, "z": 2}
    cols = [comp_to_col[c] for c in components]

    fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=120)
    t = real.timestamp

    for c, col in zip(components, cols):
        _overlay_series(ax, t, real.root_linvel_b[:, col], f"root_linvel_b[{c}]", linestyle="-")
        if hasattr(real, "com_accs") and real.com_accs is not None:
            _overlay_series(ax, t, real.com_accs[:, col], f"com_acc[{c}]", linestyle=":", alpha=0.9)
        if plot_com_desvel and hasattr(real, "com_desvel") and real.com_desvel is not None:
            _overlay_series(ax, t, real.com_desvel[:, col], f"com_vel_cmd[{c}]", linestyle="--", alpha=0.9)

    ax.set_title("COM vel/acc vs measured base linvel (body frame)")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("m/s and m/s^2")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", ncol=2, fontsize=8)
    fig.tight_layout()

    if show:
        plt.show()
    return fig, ax


def plot_ground_reaction_force(
    real: RealDataLoader = real_data,
    *,
    sl: slice = slice(18, 21),
    t: np.ndarray | None = None,
    dt: float | None = None,
    title: str | None = None,
    show: bool = True,
):
    """Plot ground reaction force components from real log using real.f[:, 18:21].

    Args:
        real: RealDataLoader instance.
        sl: slice in real.f to plot (default: 18:21).
        t: optional time array.
        dt: if t is None, builds t = arange(T)*dt if provided, else use real.timestamp.
    """
    if not hasattr(real, "f") or real.f is None:
        raise AttributeError("real_data has no force field 'f'")

    f_all = np.asarray(real.f)
    if f_all.ndim != 2:
        raise ValueError(f"Expected real.f to be 2D (T, F), got shape {f_all.shape}")

    f = f_all[:, sl]
    if f.shape[1] != 3:
        raise ValueError(f"Expected real.f[:, {sl.start}:{sl.stop}] to have 3 columns, got shape {f.shape}")

    T = f.shape[0]
    if t is None:
        if dt is not None:
            t = np.arange(T) * dt
        else:
            t = np.asarray(real.timestamp)
    else:
        t = np.asarray(t)
        if t.shape[0] != T:
            raise ValueError(f"t length ({t.shape[0]}) must match T ({T})")

    fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=120)
    ax.plot(t, f[:, 0], label=f"f_x (idx {sl.start})")
    ax.plot(t, f[:, 1], label=f"f_y (idx {sl.start + 1})")
    ax.plot(t, f[:, 2], label=f"f_z (idx {sl.start + 2})")

    ax.set_title(title or f"Ground reaction force (real) f[{sl.start}:{sl.stop}]")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("force")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    if show:
        plt.show()
    return fig, ax


def plot_base_pos(
    real: RealDataLoader = real_data,
    ref: IsaacDataLoader | None = ref_data,
    *,
    show: bool = True,
    components=("x", "y", "z"),
):
    """Plot base global position (m) vs time, overlaying real and reference."""
    comp_to_col = {"x": 0, "y": 1, "z": 2}
    cols = [comp_to_col[c] for c in components]

    fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=120)

    t_r = real.timestamp
    for c, col in zip(components, cols):
        _overlay_series(ax, t_r, real.global_pos[:, col], f"real:p_{c}", linestyle="-")

    if ref is not None:
        t_ref = ref.timestamp
        for c, col in zip(components, cols):
            _overlay_series(ax, t_ref, ref.global_pos[:, col], f"ref:p_{c}", linestyle="--", alpha=0.85)

    ax.set_title("Base global position")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position [m]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", ncol=2, fontsize=8)
    fig.tight_layout()

    if show:
        plt.show()
    return fig, ax


def plot_joint_torque_overlay(
    real: RealDataLoader = real_data,
    joint_names=to_plot,
    *,
    show: bool = True,
    t: np.ndarray | None = None,
    title: str | None = None,
):
    """Overlay measured joint torque (real.real_torque) vs commanded FF torque (real.u_ff).

    Args:
        real: RealDataLoader.
        joint_names: iterable of joint names to plot (must be in real.name_to_idx).
        t: optional time array; defaults to real.timestamp.
    """
    if not hasattr(real, "real_torque") or real.real_torque is None:
        raise AttributeError("real has no attribute 'real_torque' (measured torques)")
    if not hasattr(real, "u_ff") or real.u_ff is None:
        raise AttributeError("real has no attribute 'u_ff' (feedforward torque commands)")

    real_torque = np.asarray(real.real_torque)
    u_ff = np.asarray(real.u_ff) * 0.1

    if real_torque.ndim != 2 or u_ff.ndim != 2:
        raise ValueError(f"Expected 2D arrays: real_torque {real_torque.shape}, u_ff {u_ff.shape}")
    if real_torque.shape != u_ff.shape:
        raise ValueError(f"Shape mismatch: real_torque {real_torque.shape} vs u_ff {u_ff.shape}")

    idxs = _get_joint_indices(real, joint_names)

    if t is None:
        t = np.asarray(real.timestamp)
    else:
        t = np.asarray(t)
        if t.shape[0] != real_torque.shape[0]:
            raise ValueError(f"t length ({t.shape[0]}) must match T ({real_torque.shape[0]})")

    n = len(idxs)
    fig, axes = plt.subplots(n, 1, sharex=True, figsize=(10, max(2.5, 2.2 * n)), dpi=120)
    if n == 1:
        axes = [axes]

    for ax, name, i in zip(axes, joint_names, idxs):
        ax.plot(t, real_torque[:, i], label=f"real_torque:{name}", linewidth=1.5)
        ax.plot(t, u_ff[:, i], label=f"u_ff:{name}", linestyle="--", linewidth=1.5, alpha=0.85)
        ax.set_ylabel("tau")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    axes[-1].set_xlabel("time [s]")
    fig.suptitle(title or "Measured torque vs FF torque command", y=0.98)
    fig.tight_layout()

    if show:
        plt.show()
    return fig, axes


if __name__ == "__main__":
    #plot_joint_pos()
    #plot_joint_vel()
    #plot_base_linvel()
    #plot_com_vel_acc_and_root_linvel()
    # plot_ground_reaction_force()
    plot_joint_torque_overlay()
    #plot_base_pos()
    #plot_com_vel_acc_and_root_linvel(components = ("x",))
    # plot_joint_torque_overlay(joint_names=["Left_Ankle_Pitch", "Right_Ankle_Pitch"])