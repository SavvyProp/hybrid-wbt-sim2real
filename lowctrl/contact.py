import mujoco
import numpy as np


def contact_force_world(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> np.ndarray:
    """Return the net contact force acting on `body_id` in the world frame.

    This sums forces over all active contacts involving any geom belonging to the
    specified body. Returned force is a 3D vector in world coordinates (Newtons).

    Notes:
      - Uses `mj_contactForce`, which returns force/torque in the contact frame.
      - Only the force component is returned (torque is ignored).
      - Requires `model` to map geoms -> body.
    """
    if body_id < 0 or body_id >= model.nbody:
        raise ValueError(f"body_id out of range: {body_id}")

    f_world = np.zeros(3, dtype=float)

    # Iterate active contacts.
    for i in range(data.ncon):
        con = data.contact[i]

        b1 = int(model.geom_bodyid[con.geom1])
        b2 = int(model.geom_bodyid[con.geom2])
        if b1 != body_id and b2 != body_id:
            continue

        # 6D wrench in contact frame: [fx, fy, fz, tx, ty, tz]
        wrench_c = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(model, data, i, wrench_c)
        f_c = wrench_c[:3]

        # Contact frame axes in world coordinates.
        # con.frame is 9 numbers: 3x3 rotation matrix with axes as columns.
        R_wc = np.array(con.frame, dtype=float).reshape(3, 3)
        f_w = R_wc @ f_c

        # mj_contactForce gives the force acting on geom1 *from* geom2.
        # Therefore it acts on body of geom1; the opposite acts on geom2.
        if b1 == body_id:
            f_world += f_w
        else:
            f_world -= f_w

    return f_world