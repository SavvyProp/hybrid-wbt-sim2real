import numpy as np
import os
print(os.getcwd())
from models.booster_t1_pgnd.booster_ids import ids as bids

# Add matplotlib only when needed (keeps import lightweight for non-plot uses)
import matplotlib.pyplot as plt

model = "ft"
run = "CMU_41_02"
isaac_data = np.load("data/{}/{}/tracking_play_data.npz".format(model, run))
mj_data = np.load("data/{}/{}/mj_track.npz".format(model, run))

isaac_action = isaac_data["sim_action"]  # Shape: (T, 1, 69)
isaac_action_pos = isaac_action[:, 0, :29]

GAIN_FAC = 0.75
isaac_action_pos = isaac_action_pos[:, bids["isaac_to_mj"]] * bids["action_scale"] / GAIN_FAC
offset = bids["default_joint_pos"][bids["isaac_to_mj"]]
isaac_action_pos = isaac_action_pos + offset[None, :]

mj_action = mj_data["action_pos"]  # Shape: (T, 29)

legs = [
    "Right_Hip_Pitch",
    "Right_Knee_Pitch",
]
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


def plot_overlaid_actions_for_legs(
    mj_action: np.ndarray,
    isaac_action_pos: np.ndarray,
    legs: list[str],
    joint_names: list[str],
    *,
    title: str | None = None,
    t: np.ndarray | None = None,
):
    """Overlay MJ vs Isaac action trajectories for the joints listed in `legs`.

    Expects mj_action and isaac_action_pos shaped (T, 29) with the same joint order
    as `joint_names`.
    """
    if mj_action.ndim != 2 or isaac_action_pos.ndim != 2:
        raise ValueError("mj_action and isaac_action_pos must be 2D arrays shaped (T, J)")
    if mj_action.shape != isaac_action_pos.shape:
        raise ValueError(f"Shape mismatch: mj_action {mj_action.shape} vs isaac_action_pos {isaac_action_pos.shape}")

    T, J = mj_action.shape
    if len(joint_names) != J:
        raise ValueError(f"joint_names length ({len(joint_names)}) must match action dim ({J})")

    if t is None:
        t = np.arange(T)
    else:
        t = np.asarray(t)
        if t.shape[0] != T:
            raise ValueError(f"t length ({t.shape[0]}) must match T ({T})")

    # Resolve joint indices for legs
    leg_indices: list[tuple[str, int]] = []
    for name in legs:
        if name not in joint_names:
            raise KeyError(f"Leg joint '{name}' not found in joint_names")
        leg_indices.append((name, joint_names.index(name)))

    n = len(leg_indices)
    fig, axes = plt.subplots(n, 1, sharex=True, figsize=(12, max(2.5, 2.5 * n)))
    if n == 1:
        axes = [axes]

    for ax, (name, idx) in zip(axes, leg_indices):
        ax.plot(t, mj_action[:, idx], label=f"MJ: {name}", linewidth=1.5)
        ax.plot(t, isaac_action_pos[:, idx], label=f"Isaac: {name}", linewidth=1.5, alpha=0.85)
        ax.set_ylabel("pos")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    axes[-1].set_xlabel("t")
    fig.suptitle(title or "Overlaid actions (MJ vs Isaac)", y=0.98)
    fig.tight_layout()
    return fig, axes


# Plot the requested leg joints when running as a script
if __name__ == "__main__":
    plot_overlaid_actions_for_legs(
        mj_action=mj_action,
        isaac_action_pos=isaac_action_pos,
        legs=legs,
        joint_names=joint_names,
        title=f"{model}/{run}: overlay legs",
    )
    plt.show()

