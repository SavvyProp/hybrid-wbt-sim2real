import numpy as np
import matplotlib.pyplot as plt


def import_data(model, run):
    data = np.load("data/{}/{}/mj_track.npz".format(model, run))
    body_force = data["body_force"]
    eef_force = data["eef_force"]
    return body_force, eef_force

model = "ft"
run = "CMU_41_02"

body_force, eef_force = import_data(model, run)

left_foot_force = body_force[:, 0, :]
right_foot_force = body_force[:, 1, :]

left_foot_pred_force = eef_force[:, 18:21]
right_foot_pred_force = eef_force[:, 24:27]

# Plot only this index window
start_idx, end_idx = 250, 500
left_foot_force = left_foot_force[start_idx:end_idx]
right_foot_force = right_foot_force[start_idx:end_idx]
left_foot_pred_force = left_foot_pred_force[start_idx:end_idx]
right_foot_pred_force = right_foot_pred_force[start_idx:end_idx]

# Print RMS GRF error over the same window
components = ["Fx", "Fy", "Fz"]

def _print_rms(name: str, true_f: np.ndarray, pred_f: np.ndarray) -> None:
    err = true_f - pred_f  # (N, 3)
    rms_xyz = np.sqrt(np.mean(err ** 2, axis=0))
    rms_mag = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
    for c, v in zip(components, rms_xyz):
        print(f"RMS GRF error [{name}] {c} (N): {float(v):.6f}")
    print(f"RMS GRF error [{name}] |F| (N): {rms_mag:.6f}")

_print_rms("Left", left_foot_force, left_foot_pred_force)
_print_rms("Right", right_foot_force, right_foot_pred_force)

time = np.arange(start_idx, end_idx) * 0.02

components = ["Fx", "Fy", "Fz"]
colors = ["C0", "C1", "C2"]

fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(12, 7), sharex=True)

# Left foot
ax = axes[0]
for i, (cname, col) in enumerate(zip(components, colors)):
    ax.plot(time, left_foot_pred_force[:, i], color=col, linestyle="-", label=f"Pred {cname}")
    ax.plot(time, left_foot_force[:, i], color=col, linestyle=":", label=f"True {cname}")
ax.set_title("Left foot GRF (true vs predicted)")
ax.set_ylabel("Force (N)")
ax.grid(True, alpha=0.3)
ax.legend(ncols=3)

# Right foot
ax = axes[1]
for i, (cname, col) in enumerate(zip(components, colors)):
    ax.plot(time, right_foot_pred_force[:, i], color=col, linestyle="-", label=f"Pred {cname}")
    ax.plot(time, right_foot_force[:, i], color=col, linestyle=":", label=f"True {cname}")
ax.set_title("Right foot GRF (true vs predicted)")
ax.set_ylabel("Force (N)")
ax.set_xlabel("Time (s)")
ax.grid(True, alpha=0.3)
ax.legend(ncols=3)

fig.tight_layout()
plt.show()