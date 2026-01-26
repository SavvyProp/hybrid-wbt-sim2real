import numpy as np
import matplotlib.pyplot as plt
from models.booster_t1_pgnd.booster_ids import ids as bids

model = "ft"
run = "CMU_41_02"
isaac_data = np.load("data/{}/{}/ft_test.npz".format(model, run))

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


to_plot = [
    "Left_Hip_Roll",
    "Right_Hip_Roll",
    "Left_Knee_Pitch",
]

true_u_ff = isaac_data["true_u_ff"]  # Shape: (T, nu)
true_joint_torque = isaac_data["true_joint_torque"]  # Shape: (T, nu)
mj_u_ff = isaac_data["u_ff"]  # Shape: (T, nu)
mj_joint_torque = isaac_data["joint_torque"]  # Shape: (T, nu)
nle_torque = isaac_data["nle"]  # Shape: (T, nu)
true_nle = isaac_data["true_nle"]  # Shape: (T, nu)
des_pos = isaac_data["des_pos"]  # Shape: (T, nu)
true_des_pos = isaac_data["true_des_pos"]  # Shape: (T, nu)
joint_pos = isaac_data["joint_pos"]  # Shape: (T, nu)
joint_vel = isaac_data["joint_vel"]  # Shape: (T, nu)
# Plot overlaid torques for selected joints
name_to_idx = {name: i for i, name in enumerate(joint_names)}
missing = [j for j in to_plot if j not in name_to_idx]
if missing:
    raise ValueError(f"Joints in to_plot not found in joint_names: {missing}")

T = true_u_ff.shape[0]
t = np.arange(T)

p_gain = bids["p_gains"]
d_gain = bids["d_gains"]

def plot_torques():
    for joint in to_plot:
        idx = name_to_idx[joint]

        plt.figure(figsize=(10, 4))
        plt.plot(t, true_u_ff[:, idx] - true_nle[:, idx], label="true_u_ff")
        plt.plot(t, true_joint_torque[:, idx], label="true_joint_torque")
        plt.plot(t, mj_u_ff[:, idx] - nle_torque[:, idx], label="mj_u_ff")
        plt.plot(t, mj_joint_torque[:, idx], label="mj_joint_torque")
        plt.plot(t, nle_torque[:, idx], label="nle_torque")
        plt.plot(t, true_nle[:, idx], label="true_nle")

        plt.title(f"Torque overlay: {joint} (idx={idx})")
        plt.xlabel("timestep")
        plt.ylabel("torque")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

    plt.show()

def plot_desired_positions():
    for joint in to_plot:
        idx = name_to_idx[joint]

        plt.figure(figsize=(10, 4))
        plt.plot(t, des_pos[:, idx], label="des_pos")
        plt.plot(t, true_des_pos[:, idx], label="true_des_pos")
        plt.plot(t, joint_pos[:, idx], label="joint_pos")
        #plt.plot(t, -joint_vel[:, idx] * d_gain[idx], label="joint_vel")
        #plt.plot(t, (des_pos[:, idx] - joint_pos[:, idx]) * p_gain[idx], label="des_pos - joint_pos")
        #plt.plot(t, true_joint_torque[:, idx], label="true_joint_torque")

        plt.title(f"Desired Position overlay: {joint} (idx={idx})")
        plt.xlabel("timestep")
        plt.ylabel("position")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

    plt.show()

#plot_desired_positions()
plot_torques()
