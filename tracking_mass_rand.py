import numpy as np
from ctrl.ft import FTController
from ctrl.pd import PDController
from lowctrl.contact import contact_force_world
from lowctrl.model import robot_mass_and_inertia_about_com

import mujoco
import mujoco.viewer
import time

mj_model = mujoco.MjModel.from_xml_path('models/booster_t1_pgnd/t1_29.xml')
data = mujoco.MjData(mj_model)
viewer = mujoco.viewer.launch_passive(mj_model, data)

run = "HDM_R"
model = "ft"

# Cache controller so we don't recreate it per factor.
_controller_cache: dict[tuple[str, str, int], object] = {}


def get_body_info(mj_model: mujoco.MjModel, mj_data: mujoco.MjData, body_names):
    """Return world position, linear velocity, and angular velocity for named bodies."""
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

        pos[i, :] = mj_data.xpos[body_id]
        angvel[i, :] = mj_data.cvel[body_id, 0:3]
        vel[i, :] = mj_data.cvel[body_id, 3:6]

    return pos, vel, angvel


def _get_controller(*, model: str, run: str, duration: int):
    key = (model, run, duration)
    ctrl = _controller_cache.get(key)
    if ctrl is not None:
        return ctrl

    if model == "ft":
        ctrl = FTController(
            mj_model,
            policy="data/{}/{}/policy.onnx".format(model, run),
            duration=duration,
        )
    else:
        ctrl = PDController(
            policy="data/{}/{}/policy.onnx".format(model, run),
            duration=duration,
        )

    _controller_cache[key] = ctrl
    return ctrl


def run_tracking_with_mass_factor(
    fac: float,
    *,
    run: str = run,
    model: str = model,
    duration: int = 500,
    inner_steps: int = 20,
    save_dir: str | None = None,
):
    """Run the tracking rollout with a uniform mass/inertia scaling factor.

    Uses global variables: mj_model, data, viewer.
    """
    global mj_model, data, viewer

    # Snapshot original model params so we can restore between runs.
    orig_body_mass = mj_model.body_mass.copy()
    orig_body_inertia = mj_model.body_inertia.copy()

    try:
        # Reuse controller across runs/factors.
        controller = _get_controller(model=model, run=run, duration=duration)

        # Apply mass randomization (and keep inertias consistent).
        mj_model.body_mass[:] = orig_body_mass * fac
        mj_model.body_inertia[:] = orig_body_inertia * fac
        mujoco.mj_setConst(mj_model, data)

        # Reset data state for a clean rollout.
        mujoco.mj_resetData(mj_model, data)
        mass, iner = robot_mass_and_inertia_about_com(mj_model, controller.ids["mj_default_qpos"])
        data.qpos = controller.initial_pos
        data.qvel = controller.initial_vel
        mujoco.mj_step(mj_model, data)

        controller.ids["mass"] = mass
        controller.ids["angular_inertia"] = iner
        print("Total mass after randomization: ", mass)
        print("Inertia about COM after randomization:\n", iner)

        body_names = [
            "Trunk",
            "left_foot_link",
            "right_foot_link",
            "left_hand_link",
            "right_hand_link",
        ]

        body_pos = np.zeros((controller.duration, 5, 3))
        body_vel = np.zeros((controller.duration, 5, 3))
        body_angvel = np.zeros((controller.duration, 5, 3))
        joint_pos = np.zeros((controller.duration, 29))
        action_pos = np.zeros((controller.duration, 29))
        joint_torque = np.zeros((controller.duration, 29))
        joint_torque_ff = np.zeros((controller.duration, 29))
        eef_force = np.zeros((controller.duration, 6 * 5))
        body_force = np.zeros((controller.duration, 2, 3))

        st = time.time()
        for c in range(controller.duration):
            controller.eval_action(data)
            print("Time step: ", c)
            for i in range(inner_steps):
                update_u_ff = (i % 1 == 0)
                act = controller.apply_torque(data, update_u_ff=update_u_ff)
                mujoco.mj_step(mj_model, data)
                viewer.sync()

            pos, vel, angvel = get_body_info(mj_model, data, body_names)
            body_pos[c, :, :] = pos
            body_vel[c, :, :] = vel
            body_angvel[c, :, :] = angvel
            joint_pos[c, :] = data.qpos[7:][controller.ids["mj_to_isaac"]]
            action_pos[c, :] = act
            joint_torque[c, :] = data.ctrl[controller.ids["mj_to_isaac"]]

            left_foot_force = contact_force_world(
                mj_model, data, controller.ids["eef"]["left_foot"]["body_id"]
            )
            right_foot_force = contact_force_world(
                mj_model, data, controller.ids["eef"]["right_foot"]["body_id"]
            )
            body_force[c, 0, :] = left_foot_force
            body_force[c, 1, :] = right_foot_force

            if model == "ft":
                joint_torque_ff[c, :] = controller.u_ff[controller.ids["mj_to_isaac"]]
                eef_force[c, :] = controller.f

        et = time.time()
        speedup = (et - st) / 10.0
        print("Speedup over real time: ", speedup)

        fac_str = f"{fac}".replace(".", "_")
        prefix = save_dir if save_dir is not None else "data/{}/{}".format(model, run)
        out_path = "{}/mj_track_mass{}.npz".format(prefix, fac_str)
        np.savez(
            out_path,
            **{
                "body_pos": body_pos,
                "body_vel": body_vel,
                "body_angvel": body_angvel,
                "joint_pos": joint_pos,
                "joint_torque": joint_torque,
                "joint_torque_ff": joint_torque_ff,
                "action_pos": action_pos,
                "body_force": body_force,
                "eef_force": eef_force,
            },
        )
        return out_path
    finally:
        # Restore original model parameters so multiple runs don't compound scaling.
        mj_model.body_mass[:] = orig_body_mass
        mj_model.body_inertia[:] = orig_body_inertia
        mujoco.mj_setConst(mj_model, data)


if __name__ == "__main__":
    facs = [0.9, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]

    # Warm up controller once.
    _get_controller(model=model, run=run, duration=500)

    for fac in facs:
        out = run_tracking_with_mass_factor(fac)
        print("Saved:", out)

    viewer.close()