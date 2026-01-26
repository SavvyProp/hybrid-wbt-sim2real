import jax.numpy as jnp
import jax
from flax import linen as nn
import mujoco
import numpy as np
from mujoco.mjx._src import support
import lowctrl.jvp as jvp

def get_jac(mj_model, mj_data, site_name, ids, is_mjx = True):
    """
    Gets the jacobian of position and rotation for a site
    """
    site_id = ids["eef"][site_name]["site_id"]
    #body_id = ids["eef"][site_name]["body_id"]
    #point = mj_data.site_xpos[site_id]
    jacp = np.zeros((3, mj_model.nv))
    jacr = np.zeros((3, mj_model.nv))
    mujoco.mj_jacSite(mj_model, mj_data, jacp, jacr, site_id)
    j = jnp.vstack((jacp, jacr))
    return j

def jac_stack(mjx_model, mjx_data, ids, is_mjx = True):
    """
    Stacks the jacobians of all end effectors vertically
    """
    jacs = []
    for eef_name in ids["eef"].keys():
        j = get_jac(mjx_model, mjx_data, eef_name, ids, is_mjx = is_mjx)
        jacs.append(j)
    return jnp.vstack(jacs)


def get_djp_mj(mj_model, mj_data, ids):
    """
    Finite difference estimate of Jdot(q, qdot) * qdot for all end effectors
    """
    eef_num = ids["eef_num"]
    jvp_list = []
    for eef_name in ids["eef"].keys():
        site_id = ids["eef"][eef_name]["site_id"]
        jvp_ = jvp.site_jdot_qdot_fd(mj_model, mj_data, eef_name, scheme="central")
        jvp_list.append(jvp_)
    return jnp.concatenate(jvp_list, axis = 0)

def jac_com(m, d):
    root  = m.body_rootid[1]                 # body 0 = world, 1 = robot base
    point = d.subtree_com[root]              # 3-vector centre of mass of that subtree

    jac_trans, _ = support.jac(m, d, point, root)   # (nv, 3) translational block
    J_com = jac_trans.T 
    return J_com

def com_pos_fn(qpos, mjx_model, mjx_data):
    d = mjx_data.replace(qpos=qpos)
    # Ensure kinematics are updated; if mjx has a pure forward kinematics util, use it.
    d = mjx.step(mjx_model, d)  # with zero ctrl/vel this updates kinematics
    root = mjx_model.body_rootid[1]
    return d.subtree_com[root]

def jac_com_mjx(model, data):
    J = jax.jacrev(lambda q: com_pos_fn(q, model, data))(data.qpos)
    return J

def get_mh(mj_model, mj_data, ids, is_mjx = True):
    """
    Gets the mass matrix and bias force for the 36 digit model
    """
    #m = mjx.full_m(mjx_model, mjx_data)
    if is_mjx:
        m = mjx.full_m(mj_model, mj_data)
    else:
        m = np.zeros((mj_model.nv, mj_model.nv))
        mujoco.mj_fullM(mj_model, m, mj_data.qM)
    vel_ids = ids["joint_vel_ids"]
    m_36 = m[np.ix_(vel_ids, vel_ids)]
    h_36 = mj_data.qfrc_bias[vel_ids]
    return m_36, h_36

def get_eefpos(data, ids):
    poslist = []
    for eef_name in ids["eef"].keys():
        site_id = ids["eef"][eef_name]["site_id"]
        point = data.site_xpos[site_id]
        poslist.append(point[None, :])
    return jnp.concatenate(poslist, axis = 0)

def get_compos(data):
    return data.subtree_com[0]

def get_kin_values(model, data, ids, is_mjx = True):
    j_stack = jac_stack(model, data, ids, is_mjx = is_mjx)
    m, h = get_mh(model, data, ids, is_mjx = is_mjx)
    if is_mjx:
        com_jvp, jvp_ = jvp.get_djp(model, data, ids)
        #jac_com_ = jnp.ones([3, model.nv])
        jac_com_ = jac_com(model, data)
    else:
        jvp_ = get_djp_mj(model, data, ids)
        #com_jvp, jac_com_ = jvp.jdot_q_for_model_com(model, data)
        jac_com_, com_jvp = jvp.model_com2(model, data)
    eef_pos = get_eefpos(data, ids)
    com_pos = get_compos(data)
    return m, h, j_stack, jvp_, jac_com_, com_jvp, eef_pos, com_pos

def robot_mass_and_inertia_about_com(
    mj_model: mujoco.MjModel,
    default_qpos,
    *,
    include_world: bool = False,
    data: mujoco.MjData | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute total mass and inertia about the robot COM at a given pose.

    Args:
        mj_model: MuJoCo model.
        default_qpos: qpos vector to evaluate (length mj_model.nq).
        include_world: if False (default) excludes world body (id=0) from sums.
        data: optionally reuse an existing MjData (will be modified).

    Returns:
        total_mass: float (kg)
        I_com_world: (3,3) inertia matrix about robot COM expressed in world frame (kg*m^2)
        com_world: (3,) robot COM position in world coordinates (m)
    """
    if data is None:
        data = mujoco.MjData(mj_model)

    qpos = np.asarray(default_qpos, dtype=float)
    if qpos.shape[0] != mj_model.nq:
        raise ValueError(f"default_qpos must have length {mj_model.nq}, got {qpos.shape[0]}")

    data.qpos[:] = qpos
    mujoco.mj_forward(mj_model, data)

    start = 0 if include_world else 1
    masses = np.asarray(mj_model.body_mass, dtype=float)
    coms = np.asarray(data.xipos, dtype=float)  # body COM positions in world

    total_mass = float(np.sum(masses[start:]))
    if total_mass <= 0.0:
        return 0.0, np.zeros((3, 3), dtype=float), np.zeros(3, dtype=float)

    com_world = np.sum(masses[start:, None] * coms[start:], axis=0) / total_mass

    xmat = np.asarray(data.xmat, dtype=float).reshape(mj_model.nbody, 3, 3)  # body->world
    body_inertia_diag = np.asarray(mj_model.body_inertia, dtype=float)       # about body COM in body frame

    I_com_world = np.zeros((3, 3), dtype=float)
    I3 = np.eye(3, dtype=float)

    for b in range(start, mj_model.nbody):
        m = float(masses[b])
        if m == 0.0:
            continue

        # Body inertia about its own COM in body frame (diagonal), rotate to world.
        I_body = np.diag(body_inertia_diag[b])
        R = xmat[b]
        I_world = R @ I_body @ R.T

        # Parallel axis shift from body COM to robot COM (both in world).
        r = coms[b] - com_world
        r2 = float(r @ r)
        I_shift = m * (r2 * I3 - np.outer(r, r))

        I_com_world += I_world + I_shift

    return total_mass, I_com_world

def compute_com_vel(mjx_model, mjx_data, method: str = "jac") -> jnp.ndarray:
    """
    Compute world-frame linear center-of-mass velocity in MJX.

    method:
      "jac"  : J_com @ qvel   (fast, differentiable)
      "mass" : mass-weighted sum of individual body COM velocities
      "cvel" : use mjx_data.cvel (per-body spatial COM velocities) + orientation

    Returns: (3,) COM linear velocity in world frame.
    """
    if method == "jac":
        Jc = jac_com(mjx_model, mjx_data)            # (3, nv)
        return Jc @ mjx_data.qvel                    # (3,)

    elif method == "mass":
        # Build per-body COM linear velocity
        # v_com_i = xvelp_i + w_i x (xipos_i - xpos_i)
        xvelp = mjx_data.xvelp        # (nbody,3) linear vel of body frame origin
        xvelr = mjx_data.xvelr        # (nbody,3) angular vel of body
        xipos = mjx_data.xipos        # (nbody,3) body COM pos
        xpos  = mjx_data.xpos         # (nbody,3) body frame origin pos
        v_com = xvelp + jnp.cross(xvelr, (xipos - xpos))
        w_mass = mjx_model.body_mass[:, None]
        total = jnp.sum(w_mass)
        return (jnp.sum(w_mass * v_com, axis=0) / total)

    elif method == "cvel":
        # mjx_data.cvel: (nbody, 6) spatial (angular, linear) COM velocity in body frame
        # Convert linear part to world frame via xmat (R: body->world, so world = R @ body).
        cvel = mjx_data.cvel.reshape(-1, 6)
        lin_body = cvel[:, 3:6]                     # (nbody,3) linear COM vel in body frame
        xmat = mjx_data.xmat.reshape(-1, 3, 3)      # body->world rotation
        # Correct multiplication: world = R @ body (previous code used R^T)
        lin_world = jnp.einsum('bij,bj->bi', xmat, lin_body)
        w_mass = mjx_model.body_mass[:, None]
        total = jnp.sum(w_mass)
        return (jnp.sum(w_mass * lin_world, axis=0) / total)

    else:
        raise ValueError(f"Unknown method '{method}' (choose 'jac', 'mass', or 'cvel').")

def jac_only_kin_values(model, data, ids, is_mjx = True):
    j_stack = jac_stack(model, data, ids, is_mjx = is_mjx)
    eef_pos = get_eefpos(data, ids)
    com_pos = get_compos(data)
    #com_pos = data.qpos[0:3]
    vel_ids = ids["joint_vel_ids"]
    # qfrc bias to grav only

    qvel_2 = data.qvel.copy()
    qacc_2 = data.qacc.copy()

    data.qvel = jnp.zeros_like(data.qvel)
    data.qacc = jnp.zeros_like(data.qacc)

    grv = np.zeros(model.nv)
    mujoco.mj_rne(model, data, 1, grv)
    h = grv[vel_ids]
    
    data.qvel = qvel_2
    data.qacc = qacc_2
    
    #com_vel = compute_com_vel(model, data, method = "jac")
    #com_vel = data.cvel[0, 3:6]
    com_vel = data.qvel[0:3]
    return j_stack, eef_pos, com_pos, com_vel, h

