import mujoco
import numpy as np
import ctrl.math as cmath



# Observation order:
# 1. command (Cmd joint pos joint vel?) (46) (By default have from session)
# 2. anchor pos b (3)
# 3. anchor ori b (6) (not quat but 2/3 of rot mat)
# 4. base lin vel in base frame (3)
# 5. base ang vel in base frame(3)
# 6. joint pos rel (23)
# 7. joint vel rel (23)
# 8. last action (23)

def get_anchor_params(mj_data, anchor_pos_w, anchor_ori_w):
    
    #base_pos_w = mj_data.qpos[0:3]
    #base_quat_w = mj_data.qpos[3:7]

    base_pos_w = mj_data.xpos[1].copy()   # shape (3,)
    base_quat_w = mj_data.xquat[1].copy() # (w, x, y, z), shape (4,)

    pos, ori = cmath.subtract_frame_transforms(base_pos_w,
                                    base_quat_w,
                                    anchor_pos_w,
                                    anchor_ori_w)
    mat = cmath.quat_to_mat(ori)
    rot_mat = mat[..., :2].reshape(mat.shape[0], -1)
    return pos, rot_mat

def base_linvel(mj_data, vel_adr = None):
    """Return base linear velocity expressed in the base frame.

    Uses MuJoCo's cvel, which stores the 6D spatial velocity (angular, linear)
    of each body in the *world* frame, and rotates the linear velocity of the
    base into the base frame using the current base orientation.
    """

    # Base quaternion in world frame (w, x, y, z)
    #base_quat_w = np.array(mj_data.qpos[3:7])

    # Linear velocity of base in world frame from cvel: [ang(3), lin(3)]
    # Assuming body 0 is the floating base.
    #linvel_w = np.array(mj_data.qvel[0:3])

    # Rotate world-frame velocity into base frame: v_b = R_bw * v_w
    # quat_to_mat returns R_wb (world->body), so transpose gives R_bw.
    #R_wb = cmath.quat_to_mat(base_quat_w[None, :])[0]
    #R_bw = R_wb.T

    #linvel_b = R_bw @ linvel_w
    #return linvel_b
    return mj_data.sensordata[vel_adr : vel_adr + 3]

def base_angvel(mj_data, angvel_adr = None):
    """Return base angular velocity expressed in the base frame.

    Uses MuJoCo's cvel, which stores the 6D spatial velocity (angular, linear)
    of each body in the world frame, and rotates the angular velocity of the
    base into the base frame using the current base orientation.
    """

    # Base quaternion in world frame (w, x, y, z)
    #base_quat_w = np.array(mj_data.qpos[3:7])

    # Angular velocity of base in world frame from cvel: [ang(3), lin(3)]
    #angvel_w = np.array(mj_data.qvel[3:6])

    # Rotate world-frame angular velocity into base frame: w_b = R_bw * w_w
    #R_wb = cmath.quat_to_mat(base_quat_w[None, :])[0]
    #R_bw = R_wb.T

    #angvel_b = R_bw @ angvel_w
    #return angvel_b
    return mj_data.sensordata[angvel_adr : angvel_adr + 3]

def joint_pos_rel(mj_data, ids):
    """Return joint positions relative to default positions."""
    joint_pos = mj_data.qpos[7:][ids["mj_to_isaac"]]
    rel_pos = joint_pos - ids["default_joint_pos"]
    return rel_pos

def joint_vel_rel(mj_data, ids):
    return mj_data.qvel[6:][ids["mj_to_isaac"]]