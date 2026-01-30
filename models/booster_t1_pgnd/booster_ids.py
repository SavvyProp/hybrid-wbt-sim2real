import numpy as np
import mujoco
import yaml
import re

model = mujoco.MjModel.from_xml_path("models/booster_t1_pgnd/t1_29.xml")

T1_ACTION_SCALE = {'.*_Hip_Pitch': 0.11398633160414591, 
                   '.*_Hip_Roll': 0.1899772193402432, 
                   '.*_Hip_Yaw': 0.1899772193402432, 
                   '.*_Knee_Pitch': 0.15198177547219455, 
                   'Waist': 0.1899772193402432, 
                   '.*_Ankle_Pitch': 0.30396355094438915, 
                   '.*_Ankle_Roll': 0.1899772193402432, 
                   '.*_Shoulder_Pitch': 0.22797266320829185, 
                   '.*_Shoulder_Roll': 0.22797266320829185, 
                   '.*_Elbow_Pitch': 0.22797266320829185, 
                   '.*_Elbow_Yaw': 0.22797266320829185, 
                   '.*_Wrist_Pitch': 0.22797266320829185, 
                   '.*_Wrist_Yaw': 0.22797266320829185, 
                   '.*_Hand_Roll': 0.22797266320829185, 
                   'AAHead_yaw': 0.12665147956016215, 
                   'Head_pitch': 0.12665147956016215}

T1_LG_ACTION_SCALE = {'.*_Hip_Pitch': 0.15198177547219455, '.*_Hip_Roll': 0.21108579926693688, '.*_Hip_Yaw': 0.21108579926693688, '.*_Knee_Pitch': 0.2026423672962594, 'Waist': 0.25330295912032424, '.*_Ankle_Pitch': 0.4052847345925188, '.*_Ankle_Roll': 0.25330295912032424, '.*_Shoulder_Pitch': 0.3039635509443891, '.*_Shoulder_Roll': 0.3039635509443891, '.*_Elbow_Pitch': 0.3039635509443891, '.*_Elbow_Yaw': 0.3039635509443891, '.*_Wrist_Pitch': 0.3039635509443891, '.*_Wrist_Yaw': 0.3039635509443891, '.*_Hand_Roll': 0.3039635509443891, 'AAHead_yaw': 0.16886863941354952, 'Head_pitch': 0.16886863941354952}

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

# Build per-joint action scale array in the same order as joint_names
action_scale_list = []
lg_action_scale_list = []
for jname in joint_names:
    scale = 1.0
    for pattern, val in T1_ACTION_SCALE.items():
        if re.fullmatch(pattern, jname):
            scale = val
            break
    action_scale_list.append(scale)

for jname in joint_names:
    scale = 1.0
    for pattern, val in T1_LG_ACTION_SCALE.items():
        if re.fullmatch(pattern, jname):
            scale = val
            break
    lg_action_scale_list.append(scale)

action_scale = np.array(action_scale_list, dtype=float)
lg_action_scale = np.array(lg_action_scale_list, dtype=float)
print("Action scale:", action_scale)

isaac_joint_names = ['AAHead_yaw', 'Left_Shoulder_Pitch', 'Right_Shoulder_Pitch', 'Waist', 'Head_pitch', 'Left_Shoulder_Roll', 'Right_Shoulder_Roll', 'Left_Hip_Pitch', 'Right_Hip_Pitch', 'Left_Elbow_Pitch', 'Right_Elbow_Pitch', 'Left_Hip_Roll', 'Right_Hip_Roll', 'Left_Elbow_Yaw', 'Right_Elbow_Yaw', 'Left_Hip_Yaw', 'Right_Hip_Yaw', 'Left_Wrist_Pitch', 'Right_Wrist_Pitch', 'Left_Knee_Pitch', 'Right_Knee_Pitch', 'Left_Wrist_Yaw', 'Right_Wrist_Yaw', 'Left_Ankle_Pitch', 'Right_Ankle_Pitch', 'Left_Hand_Roll', 'Right_Hand_Roll', 'Left_Ankle_Roll', 'Right_Ankle_Roll']


# Build index mappings between MuJoCo joint order and Isaac joint order
name_to_mj_idx = {name: i for i, name in enumerate(joint_names)}
name_to_isaac_idx = {name: i for i, name in enumerate(isaac_joint_names)}

# mj_vec[mj_to_isaac] == isaac_vec
isaac_to_mj = np.array(
    [name_to_isaac_idx[name] for name in joint_names],
    dtype=int,
)

# isaac_vec[isaac_to_mj] == mj_vec
mj_to_isaac = np.array(
    [name_to_mj_idx[name] for name in isaac_joint_names],
    dtype=int,
)

eefnames = [
    "left_hand",
    "right_hand",
    "left_foot",
    "right_foot"
]

def get_eef_ids(model, eef_name):
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, eef_name)
    body_id = model.site_bodyid[site_id]
    return site_id, body_id

eef_dict = {}
for eef_name in eefnames:
    site_id, body_id = get_eef_ids(model, eef_name)
    eef_dict[eef_name] = {
        "site_id": site_id,
        "body_id": body_id
    }

def get_jnt_pos_limits(model, jnt_name):
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
    return model.jnt_range[joint_id, :]


jnt_limits = np.zeros([0, 2])
for jnt_name in joint_names:
    limits = get_jnt_pos_limits(model, jnt_name)
    jnt_limits = np.concatenate([jnt_limits, np.expand_dims(limits, axis=0)], axis=0)

joint_pos_ids = [0, 1, 2, 3, 4, 5, 6]
joint_vel_ids = [0, 1, 2, 3, 4, 5]
for jnt_name in joint_names:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
    qpos_idx = model.jnt_qposadr[joint_id]
    qvel_idx = model.jnt_dofadr[joint_id]
    joint_vel_ids.append(int(qvel_idx))
    joint_pos_ids.append(int(qpos_idx))

joint_pos_ids = np.array(joint_pos_ids)
joint_vel_ids = np.array(joint_vel_ids)

def load_gains():
    """
    Load gains from digit_gains.yaml and return organized gain arrays.
    
    Returns:
        h_gains: List from iik.h_gain
        eef_gains: List concatenating lleg_gain + rleg_gain + larm_gain + rarm_gain  
        pbc_p: List of p gains from pbc ordered by PD_KEYS_TOE_AG
        pbc_d: List of d gains from pbc ordered by PD_KEYS_TOE_AG
    """
    # Get the directory of this file
    #current_dir = os.path.dirname(os.path.abspath(__file__))
    #yaml_path = os.path.join(current_dir, 'config', 'digit_gains.yaml')
    yaml_path = "models/booster_t1_pgnd/armgains.yaml"
    
    with open(yaml_path, 'r') as file:
        config = yaml.safe_load(file)
    
    # Extract h_gains directly from iik
    joint_p = []
    joint_d = []
    joint_torque = []

    for joint_name in joint_names:
        joint_p.append(config[joint_name][0])
        joint_d.append(config[joint_name][1])
        joint_torque.append(config[joint_name][2])

    return joint_p, joint_d, joint_torque

p, d, tau = load_gains()

eef_num = len(eefnames)

max_vel = np.ones([len(joint_names)]) * 10.0

base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'Trunk')

mass = 34.634069
#sphere_rad = 0.30
#sphere_moi = 0.4 * mass * sphere_rad * sphere_rad
#angular_inertia = np.eye(3) * sphere_moi
angular_inertia = np.array(
[[ 2.76900149e+00,  4.50170509e-04,  3.66299529e-02],
 [ 4.50170509e-04,  2.30203655e+00, -4.42839862e-04],
 [ 3.66299529e-02, -4.42839862e-04,  5.62235551e-01]])

default_joint_pos = [ 0.0000,  0.2000,  0.2000,  0.0000,  0.0000, -1.3500,  1.3500, -0.2000,
         -0.2000,  0.0000,  0.0000,  0.0000,  0.0000, -0.5000,  0.5000,  0.0000,
          0.0000,  0.0000,  0.0000,  0.4200,  0.4200,  0.0000,  0.0000, -0.2300,
         -0.2300,  0.0000,  0.0000,  0.0000,  0.0000]

angvel_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "angvel")
linvel_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "linvel")

angvel_adr = model.sensor_adr[angvel_sid]
linvel_adr = model.sensor_adr[linvel_sid]

mj_default_qpos = np.concatenate([
    np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),  # root pos (quat + xyz)
    np.array(default_joint_pos)[isaac_to_mj]
], axis = -1)

ids = {
    "angvel_adr": angvel_adr,
    "linvel_adr": linvel_adr,
    "joint_pos_ids": joint_pos_ids,
    "joint_vel_ids": joint_vel_ids,
    "jnt_limits": jnt_limits,
    "p_gains": np.array(p),
    "d_gains": np.array(d),
    "tau_limits": np.array(tau),
    "eef": eef_dict,
    "eef_num": eef_num,
    "ctrl_num": len(joint_names),
    "max_vel": max_vel,
    "base_id": base_id,
    "imu_id": model.site("imu").id,
    "mass": mass,
    "angular_inertia": angular_inertia,
    "g": 9.81,
    "default_joint_pos": np.array(default_joint_pos),
    "mj_to_isaac": mj_to_isaac,
    "isaac_to_mj": isaac_to_mj,
    "action_scale": action_scale,
    "lg_action_scale": lg_action_scale,
    "mj_default_qpos": mj_default_qpos,
}

pids = {
    "jnt_limits": jnt_limits,
    "p_gains": np.array(p),
    "d_gains": np.array(d),
    "tau_limits": np.array(tau),
    "eef_num": eef_num,
    "ctrl_num": len(joint_names),
    "mass": mass,
    "angular_inertia": angular_inertia,
    "default_joint_pos": np.array(default_joint_pos),
    "mj_to_isaac": mj_to_isaac,
    "isaac_to_mj": isaac_to_mj,
    "lg_action_scale": lg_action_scale,
    "mj_default_qpos": mj_default_qpos,
}