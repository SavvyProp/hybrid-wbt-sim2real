import mujoco
import mujoco.viewer
from models.booster_t1_pgnd.booster_ids import joint_names

mj_model = mujoco.MjModel.from_xml_path('models/booster_t1_pgnd/t1.xml')

# Print joint names and their qpos/qvel indices in model order
print("Joint order and qpos/qvel indices:")
for j_id in range(mj_model.njnt):
    name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, j_id) or f"<unnamed_{j_id}>"
    qpos_adr = mj_model.jnt_qposadr[j_id]
    dof_adr = mj_model.jnt_dofadr[j_id]
    print(f"{j_id:2d}: {name:20s}  qpos[{qpos_adr}]  qvel[{dof_adr}]")

# Print action index mapping for controller joints
print("\nAction indices per joint (controller order):")
for a_idx, jname in enumerate(joint_names):
    j_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    print(f"action[{a_idx:2d}] -> joint_id {j_id:2d} -> {jname}")

data = mujoco.MjData(mj_model)
#init_qpos = mj_model.keyframe('home').qpos
#data.qpos = init_qpos

viewer = mujoco.viewer.launch_passive(mj_model, data)

while True:
    mujoco.mj_step(mj_model, data)
    viewer.sync()