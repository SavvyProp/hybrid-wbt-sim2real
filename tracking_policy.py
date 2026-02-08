import numpy as np
from ctrl.ft import FTController
from ctrl.pd import PDController
from ctrl.lcc import LCCController
from lowctrl.contact import contact_force_world

import mujoco
import mujoco.viewer
import time

mj_model = mujoco.MjModel.from_xml_path('models/booster_t1_pgnd/t1_29.xml')
data = mujoco.MjData(mj_model)
viewer = mujoco.viewer.launch_passive(mj_model, data)

run = "lafan_jumps"
model = "pd"
if model == "ft":
    controller = LCCController(mj_model, 
                            policy="data/{}/{}/policy.onnx".format(model, run),
                            )
else:
    controller = PDController(policy = "data/{}/{}/policy.onnx".format(model, run),
                              )

data.qpos = controller.initial_pos
data.qvel = controller.initial_vel
mujoco.mj_step(mj_model, data)
body_name = "Trunk"
body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
print(f"Body '{body_name}' has id {body_id}")
for j_id in range(mj_model.njnt):
    name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, j_id)
    if name is None:
        name = f"<unnamed_{j_id}>"
    damping = mj_model.dof_damping[mj_model.jnt_dofadr[j_id]]
    print(f"{j_id:2d}: {name:20s}  damping = {damping}")
body_pos = np.zeros((controller.duration, 5, 3))
body_vel = np.zeros((controller.duration, 5, 3))
body_angvel = np.zeros((controller.duration, 5, 3))
joint_pos = np.zeros((controller.duration, 29))
action_pos = np.zeros((controller.duration, 29))
joint_torque = np.zeros((controller.duration, 29))
joint_torque_ff = np.zeros((controller.duration, 29))
eef_force = np.zeros((controller.duration, 6 * 5))
body_force = np.zeros((controller.duration, 2, 3))
body_ori = np.zeros((controller.duration, 4))
body_names = ["Trunk", 
              "left_foot_link", 
              "right_foot_link",
              "left_hand_link", 
              "right_hand_link", 
              ]

def get_body_info(mj_model: mujoco.MjModel, mj_data: mujoco.MjData, body_names):
    """Return world position, linear velocity, and angular velocity for named bodies.

    Args:
        mj_model: MuJoCo model.
        mj_data:  MuJoCo data.
        body_names: Iterable of body names.

    Returns:
        pos:    (B, 3) world positions.
        vel:    (B, 3) world linear velocities.
        angvel: (B, 3) world angular velocities.
    """
    # Ensure kinematics are up-to-date for this data state.
    mujoco.mj_forward(mj_model, mj_data)

    B = len(body_names)
    pos = np.zeros((B, 3), dtype=np.float64)
    vel = np.zeros((B, 3), dtype=np.float64)
    angvel = np.zeros((B, 3), dtype=np.float64)

    for i, name in enumerate(body_names):
        body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise ValueError(f"Body '{name}' not found in model")
        
        # World position of body frame origin.
        pos[i, :] = mj_data.xpos[body_id]

        # World-frame spatial velocity of body frame origin.
        # cvel = [angular(3), linear(3)] in world coordinates.
        angvel[i, :] = mj_data.cvel[body_id, 0:3]
        vel[i, :] = mj_data.cvel[body_id, 3:6]

    return pos, vel, angvel

import time
st = time.time()
for c in range(controller.duration):
    st = time.perf_counter()
    controller.eval_action(data)
    print("Eval time: ", time.perf_counter() - st)
    #print(pd_controller.action)
    print("Time step: ", c)
    for i in range(20):
        update_u_ff = False
        if i % 2 == 0:
            update_u_ff = True
        act = controller.apply_torque(data, update_u_ff = update_u_ff)
        mujoco.mj_step(mj_model, data)
        viewer.sync()
    pos, vel, angvel = get_body_info(mj_model, data, body_names)
    body_pos[c, :, :] = pos
    body_vel[c, :, :] = vel
    body_angvel[c, :, :] = angvel
    joint_pos[c, :] = data.qpos[7:][controller.ids["mj_to_isaac"]]
    action_pos[c, :] = act
    joint_torque[c, :] = data.ctrl[controller.ids["mj_to_isaac"]]
    left_foot_force = contact_force_world(mj_model, data, controller.ids["eef"]["left_foot"]["body_id"])
    right_foot_force = contact_force_world(mj_model, data, controller.ids["eef"]["right_foot"]["body_id"])
    body_force[c, 0, :] = left_foot_force
    body_force[c, 1, :] = right_foot_force
    body_ori[c, :] = data.qpos[3:7]
    if model == "ft":
        joint_torque_ff[c, :] = controller.u_ff[controller.ids["mj_to_isaac"]]
        eef_force[c, :] = controller.f
et = time.time()
speedup = (et - st) / 10.0
print("Speedup over real time: ", speedup)
np.savez("data/{}/{}/mj_track.npz".format(model, run),
         **{
             "body_pos": body_pos,
             "body_vel": body_vel,
             "body_angvel": body_angvel,
             "joint_pos": joint_pos,
             "joint_torque": joint_torque,
             "joint_torque_ff": joint_torque_ff,
             "action_pos": action_pos,
             "body_force": body_force,
             "body_ori": body_ori,
             "eef_force": eef_force
         }
)
viewer.close()