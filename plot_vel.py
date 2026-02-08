from real.load import RealDataLoader, IsaacDataLoader
import numpy as np
ref_data = IsaacDataLoader("data/ft/CMU_41_02/tracking_play_data.npz")
real_data = RealDataLoader("data/real_ft/CMU_41_02/booster_obs_log.csv", ref_data)


vel_est = np.zeros_like(real_data.root_linvel_b)
filt_vel_est = np.zeros_like(vel_est)
alpha = 0.5
prev_pos = None
prev_ts = 0.0
for c in range(vel_est.shape[0]):
    pos = real_data.global_pos[c, :]
    if prev_pos is None:
        vel_est[c, :] = 0.0
        filt_vel_est[c, :] = 0.0
    elif np.linalg.norm(prev_pos - pos) > 1e-5:
        dt = real_data.timestamp[c] - prev_ts
        vel_est[c, :] = (pos - prev_pos) / dt
        filt_vel_est[c, :] = alpha * vel_est[c, :] + (1 - alpha) * filt_vel_est[c-1, :]
    else:
        vel_est[c, :] = vel_est[c-1, :]
        filt_vel_est[c, :] = filt_vel_est[c-1, :]
    prev_pos = pos
    prev_ts = real_data.timestamp[c]


import matplotlib.pyplot as plt
plt.plot(real_data.timestamp, real_data.root_linvel_b[:, 0], label="measured_linvel_x")
plt.plot(real_data.timestamp, vel_est[:, 0], label="estimated_linvel_x")
plt.plot(real_data.timestamp, filt_vel_est[:, 0], label="filt_estimated_linvel_x")
plt.xlabel("time [s]")
plt.ylabel("linvel_x [m/s]")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()