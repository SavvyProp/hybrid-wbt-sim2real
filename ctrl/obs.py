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
    sensor_vel = mj_data.sensordata[vel_adr : vel_adr + 3]
    q = np.asarray(mj_data.qpos[3:7])              # (w,x,y,z)
    
    R = cmath.quat_to_mat(q[None, :])[0]                # body->world
    v_world = np.asarray(mj_data.qvel[0:3])
    mj_vel = R.T @ v_world
    print("mj_vel:", mj_vel)
    print("sensor_vel:", sensor_vel)
    return mj_vel

def base_angvel(mj_data, angvel_adr = None):
    """Return base angular velocity expressed in the base frame.

    Uses MuJoCo's cvel, which stores the 6D spatial velocity (angular, linear)
    of each body in the world frame, and rotates the angular velocity of the
    base into the base frame using the current base orientation.
    """
    sensor_angvel = mj_data.sensordata[angvel_adr : angvel_adr + 3]
    q = np.asarray(mj_data.qpos[3:7])              # (w,x,y,z)
    
    R = cmath.quat_to_mat(q[None, :])[0]                # body->world
    av_world = np.asarray(mj_data.cvel[1, :3])
    mj_angvel = R.T @ av_world
    return mj_angvel

def joint_pos_rel(mj_data, ids):
    """Return joint positions relative to default positions."""
    joint_pos = mj_data.qpos[7:][ids["mj_to_isaac"]]
    rel_pos = joint_pos - ids["default_joint_pos"]
    return rel_pos

def joint_vel_rel(mj_data, ids):
    return mj_data.qvel[6:][ids["mj_to_isaac"]]