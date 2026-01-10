import numpy as np
from models.booster_t1_pgnd.booster_ids import ids as bids
import onnxruntime as ort
import ctrl.obs as cobs
from lowctrl.ft_ref import step
import jax

class FTController:
    def __init__(self, mj_model, policy = "policy/policy_ft_walk.onnx", ids = bids, duration = 394):
        self.session = ort.InferenceSession(policy)
        self.duration = duration
        self.ids = ids
        self.last_action = np.zeros((57,))
        self.obs_size = 0
        self.mj_model = mj_model
        for inp in self.session.get_inputs():
            if inp.name == "obs":
                self.obs_size = inp.shape[1]
        dummy_obs = np.zeros((1, self.obs_size)).astype(np.float32)
        self.counter = 0
        dummy_time = np.array([[self.counter]]).astype(np.float32)
        initial_out = self.session.run(None, 
                                       {"obs": dummy_obs, 
                                        "time_step": dummy_time})
        # Out index is actions, joint pos, joint vel,
        # body pos w, body quat w, body lin vel w, body ang vel w
        self.prev_joint_pos = initial_out[1]
        self.prev_joint_vel = initial_out[2]
        self.prev_body_pos = initial_out[3]
        self.prev_body_quat = initial_out[4]
        self.prev_body_vel = initial_out[5]
        self.prev_body_angvel = initial_out[6]

        self.action = self.last_action

        self.initial_pos, self.initial_vel = self.get_mj_qpos()
        self.u_ff = jax.numpy.zeros((self.mj_model.nu,))

    def get_mj_qpos(self):
        joint_pos = self.prev_joint_pos[0, :][self.ids["isaac_to_mj"]]
        base_pos = self.prev_body_pos[0, 0, :]
        base_quat = self.prev_body_quat[0, 0, :]
        mj_qpos = np.concatenate([base_pos, base_quat, joint_pos], axis = -1)

        joint_vel = self.prev_joint_vel[0, :][self.ids["isaac_to_mj"]]
        base_vel = self.prev_body_vel[0, 0, :]
        base_angvel = self.prev_body_angvel[0, 0, :]
        mj_qvel =  np.concatenate([base_vel, base_angvel, joint_vel], axis = -1)
        return mj_qpos, mj_qvel

    def eval_action(self, mj_data):

        # Make observation
        cmd = np.concatenate([
            self.prev_joint_pos,
            self.prev_joint_vel
        ], axis = -1).astype(np.float32)

        ref_anchor_pos_w = self.prev_body_pos[:, 0, :]
        ref_anchor_ori_w = self.prev_body_quat[:, 0, :]

        anchor_pos, anchor_rotmat = cobs.get_anchor_params(mj_data, ref_anchor_pos_w,
                               ref_anchor_ori_w)
        
        base_linvel = cobs.base_linvel(mj_data, vel_adr = self.ids["linvel_adr"]).reshape(1, -1)
        base_angvel = cobs.base_angvel(mj_data, angvel_adr = self.ids["angvel_adr"]).reshape(1, -1)
        joint_pos_rel = cobs.joint_pos_rel(mj_data, self.ids).reshape(1, -1)
        joint_vel_rel = cobs.joint_vel_rel(mj_data, self.ids).reshape(1, -1)
        last_action = self.last_action.reshape(1, -1)

        obs = np.concatenate([
            cmd, # 46
            #anchor_pos, # 3
            #anchor_rotmat, # 6
            base_linvel, # 3
            base_angvel, # 3
            joint_pos_rel,
            joint_vel_rel,
            last_action
        ], axis = -1).astype(np.float32)

        time = np.array([[self.counter]]).astype(np.float32)
        time = time.reshape(1, -1)
        
        output = self.session.run(None, 
                                  {"obs": obs, 
                                   "time_step": time})
        self.counter += 1
        self.counter = self.counter % self.duration
        self.prev_joint_pos = output[1]
        self.prev_joint_vel = output[2]
        self.prev_body_pos = output[3]
        self.prev_body_quat = output[4]
        self.prev_body_vel = output[5]
        self.prev_body_angvel = output[6]
        self.action = output[0]
        self.last_action = self.action
        return output[0]
    
    def apply_torque(self, mj_data, update_u_ff = True):
        
        u_ff, pd_tau = step(
            self.mj_model,
            mj_data,
            self.action[0, :],
            self.ids,
            is_mjx = False,
            debug = False
        )
        if update_u_ff:
            self.u_ff = u_ff
        torque = self.u_ff + pd_tau
        
        mj_data.ctrl = torque # * 0.
        return torque
    