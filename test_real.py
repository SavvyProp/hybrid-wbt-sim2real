from pin.pin_lcc import PinLCC
import numpy as np
from real.load import IsaacDataLoader, RealDataLoader
import onnxruntime as ort
ref_data = IsaacDataLoader("data/ft/HDM_WT/tracking_play_data.npz")
real_data = RealDataLoader("data/real_ft/HDM_WT/booster_obs_log.csv", ref_data)

lcc = PinLCC(
        urdf_path="models/booster_t1_pgnd/T1_29dof.urdf",
        mesh_dir="models/booster_t1_pgnd/"
        )

joint_pos = real_data.joint_pos
joint_vel = real_data.joint_vel
lin_vel_b = real_data.root_linvel_b
ang_vel_b = real_data.root_angvel_b
grav_vec = real_data.grav_vec
obs = real_data.observation

calc_u_ff = np.zeros((joint_pos.shape[0], 29)) 
true_u_ff = real_data.u_ff

length = joint_pos.shape[0]

session = ort.InferenceSession("data/ft/HDM_WT/policy.onnx")

for c in range(length):
    dummy_time = np.array([[0.0]]).astype(np.float32)
    c_obs = obs[c, :].reshape(1, -1).astype(np.float32)
    initial_out = session.run(None, 
                                       {"obs": c_obs, 
                                        "time_step": dummy_time})
    action = initial_out[0][0, :]
    
    u_ff, pd_tau, act, f, nle = lcc.step(
        lin_vel_b[c, :], ang_vel_b[c, :], grav_vec[c, :],
             joint_pos[c, :], joint_vel[c, :],
             action)
    calc_u_ff[c, :] = u_ff

import matplotlib.pyplot as plt

to_plot = [
    "Left_Ankle_Pitch",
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


def plot_real_torque(real_data: RealDataLoader, joint_names: list[str] | None = None):
    """Separate figure: real_torque with u_ff overlay. If joint_names is None, plot all DOFs."""
    t = _as_time(real_data)
    tau = np.asarray(true_u_ff)
    uff = np.asarray(real_data.u_ff)

    # Align lengths
    t1, tau = _ensure_same_length(t, tau, "real_torque")
    t2, uff = _ensure_same_length(t, uff, "u_ff")
    n = min(len(t1), len(t2))
    t = t1[:n]
    tau = tau[:n]
    uff = uff[:n]

    if joint_names is None:
        fig, ax = plt.subplots(figsize=(12, 5))
        for i in range(tau.shape[1]):
            ax.plot(t, tau[:, i], label=f"tau[{i}]")
            ax.plot(t, uff[:, i], linestyle="--", label=f"u_ff[{i}]")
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
    ax.set_title("Real torque vs u_ff (selected joints)")
    ax.set_xlabel("timestamp (s)")
    ax.set_ylabel("Nm")
    ax.grid(True)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig, ax

plot_real_torque(real_data, to_plot)
plt.show()