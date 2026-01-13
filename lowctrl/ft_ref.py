import jax.numpy as jnp
import jax
import jax.scipy as jsp
from lowctrl import math as lmath
from lowctrl import model as lmodel
from lowctrl.qp_solve import schur_solve
from lowctrl import qp_solve
from flax import linen as nn

GAIN_FAC = 0.5

def make_centroidal_a(eefpos, com_pos, ids):
    m_ang = ids["angular_inertia"]
    anginv = jnp.linalg.inv(m_ang)
    mass = ids["mass"]
    r = eefpos - com_pos[None, :]
    f_blocks = []
    for i in range(ids["eef_num"] + 1):
        r_skew = lmath.skew(r[i, :])
        f_block = jnp.block([
            [jnp.eye(3) / mass, jnp.zeros([3, 3])],
            [anginv @ r_skew, anginv]
        ])
        f_blocks.append(f_block)
    a = jnp.concatenate(f_blocks, axis = 1)
    g = jnp.array([0, 0, -9.81, 0, 0, 0])
    return a, g

# Costs

def f_mag_q(w, ids):
    """Build diagonal Q for force magnitudes from flat w (E,) in JAX.

    Matches the provided PyTorch behavior:
      - logits = -clip(w, -6, 6)
      - linear scale = exp(logits)
      - angular scale = linear scale * 60.0
      - per-effector 6-tuple = [lin, lin, lin, ang, ang, ang]
      - flattened into a diagonal matrix.
    """
    # w is (E,) where E = ids["eef_num"] + 1
    # Clip and exponentiate
    logits = -jnp.clip(w, -10.0, 10.0)          # (E,)
    scale_lin = jnp.exp(logits)               # (E,)
    scale_ang = scale_lin * 10.0              # (E,)

    # Build per-effector 6-tuple: [lin, lin, lin, ang, ang, ang]
    lin3 = jnp.repeat(scale_lin[:, None], 3, axis=1)  # (E,3)
    ang3 = jnp.repeat(scale_ang[:, None], 3, axis=1)  # (E,3)
    per_eff = jnp.concatenate([lin3, ang3], axis=1)   # (E,6)

    # Flatten effector+axis to (E*6,) and build diagonal matrix
    diag_vec = per_eff.reshape(-1)                    # (E*6,)
    big_qp = jnp.diag(diag_vec)                       # (E*6, E*6)
    return big_qp, jnp.zeros(6 * (ids["eef_num"] + 1))

def joint_torque_q(jacs, tau_ref, w_diag):
    """Build QP cost terms from joint-space Jacobian and reference torques.

    Args:
        jacs:    (6*EEF_NUM, 6+CTRL_NUM) Jacobian, including 6 base dofs.
        tau_ref: (CTRL_NUM,) reference joint torques.

    Returns:
        big_q:   (6*EEF_NUM, 6*EEF_NUM) = J_j @ J_j^T
        small_q: (6*EEF_NUM,)          = J_j @ tau_ref
        where J_j = -jacs[:, 6:]  (exclude the 6 base dofs).
    """
    # Basic rank checks
    if jacs.ndim != 2:
        raise ValueError(f"jacs must be 2D (F, 6+CTRL), got shape {jacs.shape}")
    if tau_ref.ndim != 1:
        raise ValueError(f"tau_ref must be 1D (CTRL,), got shape {tau_ref.shape}")

    F, cols = jacs.shape
    if cols < 7:
        raise ValueError(f"jacs last dim must be at least 7 (6 base + >=1 ctrl), got {cols}")

    # Extract joint part J_j = -jacs[:, 6:]


    
    J_j = -jacs[:, 6:]
    ctrl_dim = J_j.shape[1]

    if tau_ref.shape[0] != ctrl_dim:
        raise ValueError(
            f"CTRL dim mismatch: J_j has {ctrl_dim} but tau_ref has {tau_ref.shape[0]}"
        )

    # big_q: (F, F) = J_j @ J_j^T
    big_q = (J_j * w_diag[None, :]) @ J_j.T

    # small_q: (F,) = J_j @ tau_ref
    small_q = J_j @ (tau_ref * w_diag)

    return big_q, small_q

# Constraints

def centroidal_qacc_cons(big_a, g, com_ref):
    # big_a @ F + g = com_ref
    lhs = big_a
    rhs = com_ref - g
    return lhs, rhs
# QP Solver


def ft_ref(eefpos, com_pos, 
         jacs, tau_ref, com_ref, w, ids):
    weights = jnp.array([1e-3, 1e1])
    # Should be 1e0, 1e0

    unaccounted_jacs = jnp.zeros([6, ids["ctrl_num"] + 6])
    unaccounted_jacs = unaccounted_jacs.at[:6, :6].set(jnp.eye(6))
    jacs = jnp.concatenate([unaccounted_jacs, jacs], axis = 0)
    eefpos = jnp.concatenate([com_pos[None, :], eefpos], axis = 0)

    
    a, g = make_centroidal_a(
                          eefpos,
                          com_pos,
                          ids
                          )
    
    # Make Costs

    w_diag = jnp.square(1.0 / ids["tau_limits"])

    big_q_mag, small_c_mag = f_mag_q(w, ids)
    big_q_mag *= weights[0]
    small_c_mag *= weights[0]
    qp_q = big_q_mag
    qp_c = small_c_mag

    big_q_tau, small_c_tau = joint_torque_q(jacs, tau_ref, w_diag)
    big_q_tau *= weights[1]
    small_c_tau *= weights[1]

    qp_q += big_q_tau
    qp_c += small_c_tau

    centroid_lhs, centroid_rhs = centroidal_qacc_cons(a, g, com_ref)

    sol = schur_solve(qp_q, qp_c, centroid_lhs, centroid_rhs)

    f = sol
    tau = -jacs[:, 6:].T @ f
    debug_dict = {}

    # Test the final qp weights

    f_mag_q_weight = f.T @ (big_q_mag @ f) * weights[0]
    jtq_vec = tau - tau_ref
    jt_mag = jnp.sum(jtq_vec * jtq_vec * w_diag) * weights[1]
    
    return tau, f, debug_dict

def make_filt_state(ids):
    state = {
        "prev_u": jnp.zeros([ids["ctrl_num"]]),
    }
    return state

def ctrl2logits(act, ids):
    c_ = ids["ctrl_num"]
    e_ = ids["eef_num"]
    des_pos = act[0:c_]
    des_com_vel = act[c_:c_ + 3]
    w = act[c_ + 3: c_ + 4 + e_]
    torque = act[c_ + e_ + 4: c_ * 2 + e_ + 4]
    des_com_angvel = act[c_ * 2 + e_ + 4: c_ * 2 + e_ + 7]
    logits = {
        "des_pos": des_pos,
        "des_com_vel": des_com_vel,
        "des_com_angvel": des_com_angvel,
        "w": w,
        "torque": torque,
    }
    return logits

def ctrl2components(data, act, ids):
    # des_pos, des_com_pos, w
    logits = ctrl2logits(act, ids)
    # Make des_pos operations
    des_pos = logits["des_pos"][ids["isaac_to_mj"]] * ids["action_scale"] / GAIN_FAC
    offset = ids["default_joint_pos"][ids["isaac_to_mj"]]
    des_pos = des_pos + offset
    #des_angvel = jnp.tanh(logits["des_com_angvel"]) * 1.0
    des_angvel = logits["des_com_angvel"] * 0.20
    #des_com_vel = jnp.tanh(logits["des_com_vel"]) * 0.7
    des_com_vel = logits["des_com_vel"] * 0.25
    
    w = logits["w"]

    torque_logit = jnp.tanh(logits["torque"][ids["isaac_to_mj"]] * 0.5)
    tau_limits = ids["tau_limits"]
    #vel_limit = jnp.ones_like(tau_limits) * 10.0
    #qvel = data.qvel[ids["joint_vel_ids"]][6:]
    tau_naive = tau_limits * torque_logit
    #spd_fac = jnp.clip(jnp.abs(qvel), 0.0, vel_limit) / vel_limit
    #sign = jnp.where(qvel * torque_logit >= 0, 1.0, 0.0)
    #tau = tau_naive * (1.0 - spd_fac * sign)
    tau = tau_naive

    d_gain_lin = 8.0 #2.0
    #d_gain_lin = jnp.tanh(logits["d_gain"][0]) * 6.0 + 7.0
    d_gain_angvel = 1.5 #0.10 #0.025

    outputs = {
        "des_pos": des_pos,
        "des_com_vel": des_com_vel,
        "des_com_angvel": des_angvel,
        "w": w,
        "torque": tau,
        "d_gain_lin": d_gain_lin,
        "d_gain_angvel": d_gain_angvel,
    }
    return outputs

def highlvlPD(data, com_vel, des_com_vel, des_angvel, lin_gain, ang_gain, ids):
    qvel = data.qvel[ids["joint_vel_ids"]]
    #com_vel = qvel[0:3]

    world_com_vel = lmath.rotate_des_com_vel(des_com_vel, data)
    world_angvel = lmath.rotate_des_com_vel(des_angvel, data)
    
    c_lin_p_gain = lin_gain
    com_acc = c_lin_p_gain * (world_com_vel - com_vel)

    print("World COM Vel: ", world_com_vel)
    print("Real COM Vel: ", com_vel)
    
    c_ang_p_gain = ang_gain
    com_angacc = c_ang_p_gain * (world_angvel - data.qvel[3:6])

    print("Com acc: ", com_acc)
    print("Com ang acc: ", com_angacc)

    com_accs = jnp.concatenate([com_acc, com_angacc], axis = 0)


    return com_accs, world_com_vel

def step(model, data, act, ids, is_mjx = False, 
         debug = False):
    output = ctrl2components(data, act, ids)
    des_pos = output["des_pos"]
    des_com_vel = output["des_com_vel"]
    des_angvel = output["des_com_angvel"]
    w = output["w"]
    tau = output["torque"]
    d_lin_gain = output["d_gain_lin"]
    d_ang_gain = output["d_gain_angvel"]


    p_weight = ids["p_gains"]
    d_weight = ids["d_gains"]

    qpos = data.qpos[ids["joint_pos_ids"]][7:]
    qvel = data.qvel[ids["joint_vel_ids"]][6:]

    jacs, eefpos, com_pos, com_vel, h = lmodel.jac_only_kin_values(model, data, ids, is_mjx = is_mjx)
    #com_vel = data.qvel[ids["joint_vel_ids"]][0:3]
    
    com_accs, world_com_vel = highlvlPD(data, com_vel, des_com_vel, des_angvel,
                                        d_lin_gain, d_ang_gain, ids)
    
    
    #s = jnp.where(nn.sigmoid(w) > 0.5, 1.0, 0.0)
    u_ff, f, norm_dict = ft_ref(
        eefpos, com_pos, jacs, tau, com_accs, w, ids
    )

    #nle_ff = h[6:]
    #u_ff = u_ff # + nle_ff
    u_ff = jnp.clip(u_ff, -ids["tau_limits"] * 1.0, ids["tau_limits"] * 1.0)
    #u_ff = u_ff + nle_ff

    #p_weight = p_weight * (1.0 - torque_fac * 0.5)

    pd_tau = p_weight * (des_pos - qpos) + d_weight * (0 - qvel)
    pd_tau = pd_tau * GAIN_FAC

    #u_final = u * (pd_weight) + pd_tau * (1.0 - pd_weight)
    #u = jnp.clip(u, -ids["tau_limits"], ids["tau_limits"])

    if debug:
        debug_info = {
            "pd_tau": pd_tau,
            "u": u_ff,
            "f": f,
            "com_ref": com_accs,
            "des_com_vel": world_com_vel,
            "des_angvel": des_angvel,
            "real_com_vel": com_vel,
            "real_angvel": data.qvel[3:6],
            "qp_errors": norm_dict["errors"],
            "des_pos": des_pos,
            "tau": tau,
        }
        return debug_info
    else:
        return u_ff, pd_tau