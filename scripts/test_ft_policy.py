import numpy as np
from ctrl.ft import FTController

import mujoco
import mujoco.viewer
import time

mj_model = mujoco.MjModel.from_xml_path('models/booster_t1_pgnd/t1.xml')
data = mujoco.MjData(mj_model)

viewer = mujoco.viewer.launch_passive(mj_model, data)

ft_controller = FTController(mj_model, policy="data/ft/CMU_17_06/policy.onnx")

data.qpos = ft_controller.initial_pos
data.qvel = ft_controller.initial_vel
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

for c in range(ft_controller.duration):
    ft_controller.eval_action(data)
    #print(pd_controller.action)
    print("Time step: ", c)
    for i in range(40):
        ft_controller.apply_torque(data)
        mujoco.mj_step(mj_model, data)
        viewer.sync()
viewer.close()