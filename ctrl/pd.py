import numpy as np
from models.booster_t1_pgnd.booster_ids import ids as bids
import onnxruntime as ort
import ctrl.obs as cobs
import onnx

class PDController:
    def __init__(self, policy = "policy/policy.onnx", ids = bids):
        self.session = ort.InferenceSession(policy)
        onm = onnx.load(policy)
        self.counter =100
        metadata_dict = {p.key: p.value for p in onm.metadata_props}
        duration = int(metadata_dict["seq_len"]) - 1
        duration = min(duration, 500) - self.counter
        self.duration = duration
        self.ids = ids
        self.last_action = np.zeros((ids["ctrl_num"],))
        self.obs_size = 0
        for inp in self.session.get_inputs():
            if inp.name == "obs":
                self.obs_size = inp.shape[1]
        dummy_obs = np.zeros((1, self.obs_size)).astype(np.float32)
        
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

    def get_mj_qpos(self):
        joint_pos = self.prev_joint_pos[0, :][self.ids["isaac_to_mj"]]
        base_pos = self.prev_body_pos[0, 0, :]
        base_quat = self.prev_body_quat[0, 0, :]

        joint_pos = np.array([
        0.0, 0.0,
        0.2, -1.35, 0.0, -0.5,
        0.0, 0.0, 0.0,
        0.2, 1.35, 0.0, 0.5, 0.0,
        0.0, 0.0, 0.0,
        -0.2, 0.0, 0.0, 0.42, -0.23, 0.0,
        -0.2, 0.0, 0.0, 0.42, -0.23, 0.0,
        ])
        mj_qpos = np.concatenate([base_pos, base_quat, joint_pos], axis = -1)
        joint_vel = self.prev_joint_vel[0, :][self.ids["isaac_to_mj"]]
        base_vel = self.prev_body_vel[0, 0, :]
        base_angvel = self.prev_body_angvel[0, 0, :]
        mj_qvel =  np.concatenate([base_vel, base_angvel, joint_vel], axis = -1)
        mj_qvel = np.zeros_like(mj_qvel)
        return mj_qpos, mj_qvel

    def eval_action(self, mj_data):

        # Make observation
        cmd = np.concatenate([
            self.prev_joint_pos,
            self.prev_joint_vel
        ], axis = -1).astype(np.float32)
        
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
        #self.counter = self.counter % self.duration
        self.prev_joint_pos = output[1]
        self.prev_joint_vel = output[2]
        self.prev_body_pos = output[3]
        self.prev_body_quat = output[4]
        self.prev_body_vel = output[5]
        self.prev_body_angvel = output[6]
        self.action = output[0]
        self.last_action = self.action
        return output[0]
    
    def apply_torque(self, mj_data, update_u_ff = False):
        vels = mj_data.qvel[6:]
        
        d_gains = self.ids["d_gains"]
        pd_targets = self.action[0, self.ids["isaac_to_mj"]] * self.ids["action_scale"]
        gains = self.ids["p_gains"]

        offset = self.ids["default_joint_pos"][self.ids["isaac_to_mj"]]
        pd_targets += offset
        torque = gains * (pd_targets - mj_data.qpos[7:]) + d_gains * (0 - vels)
        torque = np.clip(torque,
                           -self.ids["tau_limits"],
                           self.ids["tau_limits"])
        mj_data.ctrl = torque # * 0.
        return pd_targets