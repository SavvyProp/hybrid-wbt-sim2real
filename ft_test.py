import numpy as np
from ctrl.ft import FTController
from ctrl.pd import PDController
from lowctrl.contact import contact_force_world
from models.booster_t1_pgnd.booster_ids import ids as bids
import mujoco
import mujoco.viewer

mj_model = mujoco.MjModel.from_xml_path('models/booster_t1_pgnd/t1_29.xml')
data = mujoco.MjData(mj_model)
viewer = mujoco.viewer.launch_passive(mj_model, data)

run = "CMU_41_02"
model = "ft"
controller = FTController(mj_model, 
                    policy="data/{}/{}/policy.onnx".format(model, run),
                    duration = 500)

isaac_data = np.load("data/{}/{}/tracking_play_data.npz".format(model, run))

true_u_ff = np.zeros((controller.duration, mj_model.nu))
mj_u_ff = np.zeros((controller.duration, mj_model.nu))
true_torque = np.zeros((controller.duration, mj_model.nu))
mj_torque = np.zeros((controller.duration, mj_model.nu))
nle_torque = np.zeros((controller.duration, mj_model.nu))
true_nle = np.zeros((controller.duration, mj_model.nu))
des_pos = np.zeros((controller.duration, mj_model.nu))
true_des_pos = np.zeros((controller.duration, mj_model.nu))
joint_pos_ = np.zeros((controller.duration, 29))
joint_vel_ = np.zeros((controller.duration, 29))
for c in range(controller.duration):
    # set the data to the values from isaac
    joint_pos = isaac_data["joint_pos"][c, 0, :]
    joint_vel = isaac_data["joint_vel"][c, 0, :]
    base_pos = isaac_data["sim_pos"][c, 0, 0, :]
    base_quat = isaac_data["sim_ori"][c, 0, :]
    base_vel = isaac_data["sim_vel"][c, 0, 0, :]
    base_angvel = isaac_data["sim_angvel"][c, 0, 0, :]
    is_nle = isaac_data["sim_nle_torque"][c, 0, :]
    true_des_pos[c, :] = isaac_data["sim_des_joint_pos"][c, 0, :][bids["isaac_to_mj"]]
    qpos = np.concatenate([base_pos, base_quat, joint_pos[bids["isaac_to_mj"]]], axis = -1)
    
    qvel =  np.concatenate([base_vel, base_angvel, joint_vel[bids["isaac_to_mj"]]], axis = -1)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    mujoco.mj_forward(mj_model, data)
    obs = isaac_data["sim_obs"][c, 0, :]
    is_action = isaac_data["sim_action"][c, 0, :]
    #jointstate = (joint_pos[bids["isaac_to_mj"]], joint_vel[bids["isaac_to_mj"]])
    jointstate = (joint_pos, joint_vel)
    u_ff, pd_tau, action, nle, dp = controller.test_ft(obs, 
                                                       data, 
                                                       action = is_action,)
                                                       #jointstate=jointstate)
    mj_torque[c, :] = pd_tau
    
    mj_u_ff[c, :] = u_ff

    true_torque[c, :] = isaac_data["joint_torque"][c, 0, :][bids["isaac_to_mj"]] - isaac_data["sim_ff_torque"][c, 0, :][bids["isaac_to_mj"]]
    true_u_ff[c, :] = isaac_data["sim_ff_torque"][c, 0, :][bids["isaac_to_mj"]]
    nle_torque[c, :] = nle
    true_nle[c, :] = is_nle[bids["isaac_to_mj"]]
    des_pos[c, :] = dp
    joint_pos_[c, :] = joint_pos[bids["isaac_to_mj"]]
    joint_vel_[c, :] = joint_vel[bids["isaac_to_mj"]]

    viewer.sync()
np.savez("data/{}/{}/ft_test.npz".format(model, run),
         **{
             "u_ff": mj_u_ff,
             "joint_torque": mj_torque,
             "true_u_ff": true_u_ff,
             "true_joint_torque": true_torque,
             "nle": nle_torque,
             "true_nle": true_nle,
             "des_pos": des_pos,
             "true_des_pos": true_des_pos,
             "joint_pos": joint_pos_,
             "joint_vel": joint_vel_
         }
)
viewer.close()