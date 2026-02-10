import numpy as np
from real.load import IsaacDataLoader, RealDataLoader
import matplotlib.pyplot as plt

ref_data = IsaacDataLoader("data/ft/HDM_WT/tracking_play_data.npz")
real_data = RealDataLoader("data/real_ft/HDM_WT/booster_obs_log.csv", ref_data)


to_plot = [
    "Left_Ankle_Roll",
    "Right_Ankle_Roll"
]


def _get_joint_indices(data: RealDataLoader, joint_names):
    missing = [n for n in joint_names if n not in data.name_to_idx]
    if missing:
        raise KeyError(f"Unknown joint names: {missing}. Available: {list(data.name_to_idx.keys())}")
    return [data.name_to_idx[n] for n in joint_names]


def _as_time(data: RealDataLoader) -> np.ndarray:
    if not hasattr(data, "timestamp"):
        raise AttributeError("real_data is missing 'timestamp' field")
    t = np.asarray(data.timestamp)
    return t.reshape(-1)


def _ensure_same_length(t: np.ndarray, y: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y)
    n = min(len(t), y.shape[0])
    if n <= 0:
        raise ValueError(f"No samples available for {name}")
    return t[:n], y[:n]


def _plot_multichannel(t: np.ndarray, y: np.ndarray, labels: list[str], title: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, lab in enumerate(labels):
        ax.plot(t, y[:, i], label=lab)
    ax.set_title(title)
    ax.set_xlabel("timestamp (s)")
    ax.set_ylabel(ylabel)
    ax.grid(True)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig, ax


def plot_joint_pos_and_targets(real_data: RealDataLoader, joint_names: list[str]):
    """Separate figure: joint_pos vs dof_targets for selected joints."""
    idxs = _get_joint_indices(real_data, joint_names)
    t = _as_time(real_data)

    t1, q = _ensure_same_length(t, real_data.joint_pos[:, idxs], "joint_pos")
    t2, qdes = _ensure_same_length(t, real_data.dof_targets[:, idxs], "dof_targets")
    n = min(len(t1), len(t2))
    t = t1[:n]
    q = q[:n]
    qdes = qdes[:n]

    fig, ax = plt.subplots(figsize=(12, 5))
    for j, name in enumerate(joint_names):
        ax.plot(t, q[:, j], label=f"{name} pos")
        ax.plot(t, qdes[:, j], linestyle="--", label=f"{name} target")
    ax.set_title("Joint position vs dof_targets")
    ax.set_xlabel("timestamp (s)")
    ax.set_ylabel("rad")
    ax.grid(True)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig, ax


def plot_real_torque(real_data: RealDataLoader, joint_names: list[str] | None = None):
    """Separate figure: real_torque with u_ff overlay. If joint_names is None, plot all DOFs."""
    t = _as_time(real_data)
    tau = np.asarray(real_data.real_torque)
    uff = np.asarray(real_data.u_ff)
    calc_tau = np.asarray(real_data.calc_tau)

    # Align lengths
    t1, tau = _ensure_same_length(t, tau, "real_torque")
    t2, uff = _ensure_same_length(t, uff, "u_ff")
    t3, calc_tau = _ensure_same_length(t, calc_tau, "calc_tau")
    n = min(len(t1), len(t2))
    t = t1[:n]
    tau = tau[:n]
    uff = uff[:n]
    calc_tau = calc_tau[:n]

    if joint_names is None:
        fig, ax = plt.subplots(figsize=(12, 5))
        for i in range(tau.shape[1]):
            ax.plot(t, tau[:, i], label=f"tau[{i}]")
            ax.plot(t, uff[:, i], linestyle="--", label=f"u_ff[{i}]")
            ax.plot(t, calc_tau[:, i], linestyle=":", label=f"calc_tau[{i}]") 
        ax.set_title("Real torque vs u_ff")
        ax.set_xlabel("timestamp (s)")
        ax.set_ylabel("Nm")
        ax.grid(True)
        ax.legend(loc="best", ncol=2)
        fig.tight_layout()
        return fig, ax

    idxs = _get_joint_indices(real_data, joint_names)
    fig, ax = plt.subplots(figsize=(12, 5))
    for j, name in enumerate(joint_names):
        i = idxs[j]
        ax.plot(t, tau[:, i], label=f"{name} tau")
        ax.plot(t, uff[:, i], linestyle="--", label=f"{name} u_ff")
        ax.plot(t, calc_tau[:, i], linestyle=":", label=f"calc_tau[{i}]") 
    ax.set_title("Real torque vs u_ff (selected joints)")
    ax.set_xlabel("timestamp (s)")
    ax.set_ylabel("Nm")
    ax.grid(True)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig, ax


def plot_low_high_freq(real_data: RealDataLoader, joint_names: list[str]):
    """Separate figure: real_data.low_freq and real_data.high_freq.

    Supports:
      - (N, ndof) arrays: plots selected joints
      - (N,) arrays: plots single low/high traces
    """
    if not hasattr(real_data, "low_freq") or not hasattr(real_data, "high_freq"):
        raise AttributeError("real_data must have 'low_freq' and 'high_freq' fields")

    t = _as_time(real_data)
    low = np.asarray(real_data.low_freq)
    high = np.asarray(real_data.high_freq)

    # 1D case: plot as-is
    if low.ndim == 1 or high.ndim == 1:
        if low.ndim != 1 or high.ndim != 1:
            raise ValueError(f"low_freq/high_freq must have matching dims, got {low.shape} and {high.shape}")
        t1, low1 = _ensure_same_length(t, low, "low_freq")
        t2, high1 = _ensure_same_length(t, high, "high_freq")
        n = min(len(t1), len(t2))
        t = t1[:n]
        low1 = low1[:n]
        high1 = high1[:n]

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(t, low1, label="low")
        ax.plot(t, high1, linestyle="--", label="high")
        ax.set_title("Low/High frequency signals")
        ax.set_xlabel("timestamp (s)")
        ax.set_ylabel("(s)")
        ax.grid(True)
        ax.legend(loc="best")
        fig.tight_layout()
        return fig, ax

    ax.set_title("Low/High frequency signals")
    ax.set_xlabel("timestamp (s)")
    ax.set_ylabel("(units)")
    ax.grid(True)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig, ax


def plot_com_accs_xyz(real_data: RealDataLoader):
    """Separate figure: com_accs[:,0:3]."""
    t = _as_time(real_data)
    accs = np.asarray(real_data.com_accs)
    if accs.ndim != 2 or accs.shape[1] < 3:
        raise ValueError(f"com_accs must have at least 3 columns, got shape {accs.shape}")
    t, y = _ensure_same_length(t, accs[:, 0:3], "com_accs")
    labels = ["com_acc_x", "com_acc_y", "com_acc_z"]
    return _plot_multichannel(t, y, labels, "COM acceleration (xyz)", "m/s^2")


def plot_raw_linvel_vs_root_linvel_b(real_data: RealDataLoader):
    """Separate figure: raw_linvel vs root_linvel_b."""
    t = _as_time(real_data)
    raw = np.asarray(real_data.com_desvel)
    base = np.asarray(real_data.root_linvel_b)

    t1, raw = _ensure_same_length(t, raw, "raw_linvel")
    t2, base = _ensure_same_length(t, base, "root_linvel_b")
    n = min(len(t1), len(t2))
    t = t1[:n]
    raw = raw[:n]
    base = base[:n]

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, axis in enumerate(["x", "y", "z"]):
        ax.plot(t, raw[:, i], label=f"raw {axis}")
        #ax.plot(t, base[:, i], linestyle="--", label=f"root_linvel_b {axis}")
    ax.set_title("raw_linvel vs root_linvel_b")
    ax.set_xlabel("timestamp (s)")
    ax.set_ylabel("m/s")
    ax.grid(True)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig, ax


def plot_grav_vec(real_data: RealDataLoader):
    """Separate figure: grav_vec (3D) vs timestamp."""
    if not hasattr(real_data, "grav_vec"):
        raise AttributeError("real_data is missing 'grav_vec' field")

    t = _as_time(real_data)
    g = np.asarray(real_data.grav_vec)
    if g.ndim != 2 or g.shape[1] < 3:
        raise ValueError(f"grav_vec must have at least 3 columns, got shape {g.shape}")

    t, y = _ensure_same_length(t, g[:, 0:3], "grav_vec")
    labels = ["grav_x", "grav_y", "grav_z"]
    return _plot_multichannel(t, y, labels, "Gravity vector (body frame)", "(unit)")


def plot_com_angvel_xyz(real_data: RealDataLoader):
    """Separate figure: com_angvel[:,0:3] vs timestamp."""
    if not hasattr(real_data, "com_angvel"):
        raise AttributeError("real_data is missing 'com_angvel' field")

    t = _as_time(real_data)
    w = np.asarray(real_data.com_angvel)
    if w.ndim != 2 or w.shape[1] < 3:
        raise ValueError(f"com_angvel must have at least 3 columns, got shape {w.shape}")

    t, y = _ensure_same_length(t, w[:, 0:3], "com_angvel")
    labels = ["com_wx", "com_wy", "com_wz"]
    return _plot_multichannel(t, y, labels, "COM angular velocity (xyz)", "rad/s")


def plot_joint_velocities(real_data: RealDataLoader, joint_names: list[str] | None = None):
    """Separate figure: joint_vel vs timestamp.

    If joint_names is None, plots all DOFs.
    """
    t = _as_time(real_data)
    qd = np.asarray(real_data.joint_vel)

    t, qd = _ensure_same_length(t, qd, "joint_vel")

    if joint_names is None:
        labels = [f"qd[{i}]" for i in range(qd.shape[1])]
        return _plot_multichannel(t, qd, labels, "Joint velocities", "rad/s")

    idxs = _get_joint_indices(real_data, joint_names)
    labels = [f"{n} qd" for n in joint_names]
    return _plot_multichannel(t, qd[:, idxs], labels, "Joint velocities (selected joints)", "rad/s")

def plot_joint_velocities_delta(real_data: RealDataLoader, joint_names: list[str] | None = None):
    t = _as_time(real_data)
    qd = np.asarray(real_data.joint_vel)
    q = np.asarray(real_data.joint_pos)
    q_d_hat = (q[1:] - q[:-1]) / np.diff(t)[:, None]


    # Align lengths
    t1, qd = _ensure_same_length(t, qd, "real_torque")
    t2, q_d_hat = _ensure_same_length(t, q_d_hat, "u_ff")
    n = min(len(t1), len(t2))
    t = t1[:n]
    qd = qd[:n]
    q_d_hat = q_d_hat[:n]

    if joint_names is None:
        fig, ax = plt.subplots(figsize=(12, 5))
        for i in range(qd.shape[1]):
            ax.plot(t, qd[:, i], label=f"sensor vel [{i}]")
            ax.plot(t, q_d_hat[:, i], linestyle="--", label=f"diff q[{i}]")
        ax.set_title("Joint vel")
        ax.set_xlabel("timestamp (s)")
        ax.set_ylabel("rad/s")
        ax.grid(True)
        ax.legend(loc="best", ncol=2)
        fig.tight_layout()
        return fig, ax

    idxs = _get_joint_indices(real_data, joint_names)
    fig, ax = plt.subplots(figsize=(12, 5))
    for j, name in enumerate(joint_names):
        i = idxs[j]
        ax.plot(t, qd[:, i], label=f"{name} sensor vel")
        ax.plot(t, q_d_hat[:, i], linestyle="--", label=f"{name} diff q")
    ax.set_title("Joint Velocity Diff")
    ax.set_xlabel("timestamp (s)")
    ax.set_ylabel("rad/s")
    ax.grid(True)
    ax.legend(loc="best")
    fig.tight_layout()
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


def plot_contact_state():
    fig, axes = plt.subplots(1, 1, sharex=True, figsize=(10, max(2.5, 2.2)), dpi=120)
    axes.plot(real_data.timestamp, real_data.contact_state[:, 0], label="Body")
    axes.plot(real_data.timestamp, real_data.contact_state[:, 3], label="LF")
    axes.plot(real_data.timestamp, real_data.contact_state[:, 4], label="RF")
    axes.legend()

# Minimal usage
if __name__ == "__main__":
    plot_joint_pos_and_targets(real_data, to_plot)
    plot_real_torque(real_data, to_plot)
    plot_low_high_freq(real_data, to_plot)
    plot_com_accs_xyz(real_data)
    plot_raw_linvel_vs_root_linvel_b(real_data)
    plot_grav_vec(real_data)
    plot_com_angvel_xyz(real_data)
    plot_joint_velocities_delta(real_data, to_plot)
    plot_ground_reaction_force(real_data)
    plot_contact_state()
    plt.show()
