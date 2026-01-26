import numpy as np

def import_data(model, run):
    data = np.load("data/{}/{}/mj_track.npz".format(model, run))
    joint_torque = data["joint_torque"]
    joint_ff_torque = data["joint_torque_ff"]
    return joint_torque, joint_ff_torque

isaac_joint_names = ['AAHead_yaw', 
          'Left_Shoulder_Pitch', 
          'Right_Shoulder_Pitch', 
          'Waist', 
          'Head_pitch', 
          'Left_Shoulder_Roll',
          'Right_Shoulder_Roll', 
          'Left_Hip_Pitch', 
          'Right_Hip_Pitch', 
          'Left_Elbow_Pitch', 
          'Right_Elbow_Pitch', 
          'Left_Hip_Roll', 
          'Right_Hip_Roll', 
          'Left_Elbow_Yaw', 
          'Right_Elbow_Yaw', 
          'Left_Hip_Yaw', 
          'Right_Hip_Yaw', 
          'Left_Wrist_Pitch', 'Right_Wrist_Pitch', 
          'Left_Knee_Pitch', 'Right_Knee_Pitch', 
          'Left_Wrist_Yaw', 'Right_Wrist_Yaw', 
          'Left_Ankle_Pitch', 'Right_Ankle_Pitch', 
          'Left_Hand_Roll', 'Right_Hand_Roll', 
          'Left_Ankle_Roll', 'Right_Ankle_Roll']

joint_torque, joint_ff_torque = import_data("ft", "CMU_41_02")

joints = [
    "Right_Hip_Pitch",
    "Left_Knee_Pitch",
    "Right_Knee_Pitch",
    "Left_Elbow_Pitch"
]

dt = 0.02

# Plot only this index window
start_idx, end_idx = 200, 500

# Print RMS torque error over the same window
rms_errors = []
for joint_name in joints:
    idx = isaac_joint_names.index(joint_name)
    err = joint_torque[start_idx:end_idx, idx] - joint_ff_torque[start_idx:end_idx, idx]
    rms = float(np.sqrt(np.mean(err ** 2)))
    rms_errors.append(rms)
    print(f"RMS torque error [{joint_name}] (Nm): {rms:.6f}")

overall_rms = float(np.sqrt(np.mean(np.square(rms_errors))))
print(f"Overall RMS torque error across joints (Nm): {overall_rms:.6f}")

import matplotlib.pyplot as plt

fig, axes = plt.subplots(nrows=len(joints), ncols=1, figsize=(10, 8), sharex=True)
if len(joints) == 1:
    axes = [axes]

for ax, joint_name in zip(axes, joints):
    idx = isaac_joint_names.index(joint_name)
    jt = joint_torque[start_idx:end_idx, idx]
    jt_ff = joint_ff_torque[start_idx:end_idx, idx]

    x_axis = np.arange(start_idx, end_idx) * dt

    ax.plot(x_axis, jt, label="Joint Torque Total")
    ax.plot(x_axis, jt_ff, label="Joint Torque Feedforward")
    ax.set_title(f"Torque vs feedforward torque: {joint_name}")
    ax.set_ylabel("torque (Nm)")
    ax.grid(True, alpha=0.3)
    ax.legend()

axes[-1].set_xlabel("time (s)")
fig.tight_layout()
plt.show()