import models.booster_t1_pgnd.booster_ids as bids

print(bids.ids["default_joint_pos"][bids.ids["isaac_to_mj"]])
print(bids.ids["isaac_to_mj"])
print(bids.ids["mj_to_isaac"])
print(bids.ids["action_scale"])
print(bids.ids["default_joint_pos"])
print(bids.ids["jnt_limits"])
print(bids.ids["p_gains"])
print(bids.ids["d_gains"])
import numpy as np
np.savez("pin/booster_ids.npz", **bids.pids)