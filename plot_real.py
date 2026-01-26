import numpy as np
from real.load import IsaacDataLoader, RealDataLoader
import matplotlib.pyplot as plt

ref_data = IsaacDataLoader("data/pd/CMU_41_02/tracking_play_data.npz")
real_data = RealDataLoader("data/real_pd/CMU_41_02/booster_obs_log.csv", ref_data)


to_plot = [
    "Left_Ankle_Pitch",
    "Right_Ankle_Pitch",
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
            _overlay_series(ax, t_r, real.dof_targets[:, i], f"real:target:{name}", linestyle=":", alpha=0.9)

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


if __name__ == "__main__":
    plot_joint_pos()
    plot_joint_vel()
    plot_base_linvel()
    plot_base_pos()