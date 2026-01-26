import mujoco
import mujoco.viewer
from models.booster_t1_pgnd.booster_ids import joint_names

mj_model = mujoco.MjModel.from_xml_path('models/booster_t1_pgnd/t1_29.xml')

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

# --- Mass and inertia about COM ---
# mj_model.body_mass: mass per body
# mj_model.body_inertia: (Ixx, Iyy, Izz) about each body's COM in the body frame
# mj_model.body_ipos: COM position of each body in its body frame

print("\nBody masses and inertia about body COM (body frame):")
total_mass = float(mj_model.body_mass.sum())
print(f"Total mass (sum of bodies): {total_mass:.6f} kg")

for b_id in range(mj_model.nbody):
    bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, b_id) or f"<unnamed_{b_id}>"
    m = float(mj_model.body_mass[b_id])
    Ixx, Iyy, Izz = (float(x) for x in mj_model.body_inertia[b_id])
    print(f"{b_id:2d}: {bname:25s} m={m:10.6f} kg   I_com=[{Ixx:.6e}, {Iyy:.6e}, {Izz:.6e}] kg*m^2")

# Compute a robot-level COM and inertia about that COM in world frame at the current configuration.
# This uses the parallel axis theorem and rotates each body's diagonal inertia into world.
mujoco.mj_forward(mj_model, data)

masses = mj_model.body_mass  # (nbody,)
com_world = data.xipos       # (nbody, 3) world position of each body's COM
xmat = data.xmat.reshape(mj_model.nbody, 3, 3)  # body rotation matrices in world

M = float(masses.sum())
robot_com = (masses[:, None] * com_world).sum(axis=0) / max(M, 1e-12)

I_robot = 0.0
I_robot_mat = __import__("numpy").zeros((3, 3), dtype=float)
np = __import__("numpy")

for b_id in range(mj_model.nbody):
    m = float(masses[b_id])
    if m == 0.0:
        continue

    # Inertia about body COM in body frame (diagonal in MuJoCo body frame)
    I_body = np.diag(mj_model.body_inertia[b_id].astype(float))

    # Rotate into world frame: R * I * R^T
    R = xmat[b_id]
    I_world = R @ I_body @ R.T

    # Parallel axis to shift from body COM to robot COM
    r = (com_world[b_id] - robot_com).astype(float)
    r2 = float(r @ r)
    I_shift = m * (r2 * np.eye(3) - np.outer(r, r))

    I_robot_mat += I_world + I_shift

print("\nRobot COM and inertia about robot COM (world frame, at current qpos):")
print(f"Robot COM (world): [{robot_com[0]:.6f}, {robot_com[1]:.6f}, {robot_com[2]:.6f}] m")
print("I_robot_com_world (3x3) [kg*m^2]:")
print(I_robot_mat)

from lowctrl.model import robot_mass_and_inertia_about_com
from models.booster_t1_pgnd.booster_ids import ids as bids
mass, I_com = robot_mass_and_inertia_about_com(mj_model, default_qpos = bids["mj_default_qpos"])
print("Mass: ", mass)
print("Inertia about COM:\n", I_com)