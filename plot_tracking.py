import numpy as np
import matplotlib.pyplot as plt

run = "CMU_17_06"

def load_data(model, run):
    isaac_data = np.load("data/{}/{}/tracking_play_data.npz".format(model, run))
    mj_data = np.load("data/{}/{}/mj_track.npz".format(model, run))

    print(isaac_data)
    print(mj_data)

    ref_pos = isaac_data["ref_pos"][:, 0, :, :]
    ref_vel = isaac_data["ref_vel"][:, 0, :, :]
    ref_angvel = isaac_data["ref_angvel"][:, 0, :, :]

    is_pos = isaac_data["sim_pos"][:, 0, :, :]
    is_vel = np.mean(isaac_data["sim_vel"], axis = 1)
    is_angvel = np.mean(isaac_data["sim_angvel"], axis = 1)

    is_joint_pos = np.mean(isaac_data["joint_pos"], axis = 1)
    is_joint_torque = np.mean(isaac_data["joint_torque"], axis = 1)

    mj_pos = mj_data["body_pos"] - mj_data["body_pos"][0:1, :, :] + is_pos[0:1, :, :]
    mj_vel = mj_data["body_vel"]
    mj_angvel = mj_data["body_angvel"]

    mj_joint_pos = mj_data["joint_pos"]
    mj_joint_torque = mj_data["joint_torque"]

    output_dict = {
        "ref_pos": ref_pos,
        "ref_vel": ref_vel,
        "ref_angvel": ref_angvel,
        "is_pos": is_pos,
        "is_vel": is_vel,
        "is_angvel": is_angvel,
        "mj_pos": mj_pos,
        "mj_vel": mj_vel,
        "mj_angvel": mj_angvel,
        "is_joint_pos": is_joint_pos,
        "is_joint_torque": is_joint_torque,
        "mj_joint_pos": mj_joint_pos,
        "mj_joint_torque": mj_joint_torque,
    }
    return output_dict

pd_data = load_data("pd", "CMU_17_06")
ft_data = load_data("ft", "CMU_17_06")

pd_mse = np.mean(np.square(np.linalg.norm(pd_data["mj_vel"][:, 0, :] - pd_data["is_vel"][:, 0, :], axis = -1)))
ft_mse = np.mean(np.square(np.linalg.norm(ft_data["mj_vel"][:, 0, :] - ft_data["is_vel"][:, 0, :], axis = -1)))

def eef_feature_error(key, eef_num):
    pd_error = np.linalg.norm(pd_data["mj_{}".format(key)][:, eef_num, :]
                           - pd_data["is_{}".format(key)][:, eef_num, :], axis = -1)
    ft_error = np.linalg.norm(ft_data["mj_{}".format(key)][:, eef_num, :]
                           - ft_data["is_{}".format(key)][:, eef_num, :], axis = -1)
    rms_pd = np.sqrt((np.mean(np.square(pd_error[0:450])) / 3))
    rms_ft = np.sqrt((np.mean(np.square(ft_error[0:450])) / 3))
    print("PD Error: ", rms_pd)
    print("FT Error: ", rms_ft)

def eef_ref_err(key, eef_num):
    pd_error = np.linalg.norm(pd_data["mj_{}".format(key)][:, eef_num, :]
                           - pd_data["ref_{}".format(key)][:, eef_num, :], axis = -1)
    ft_error = np.linalg.norm(ft_data["mj_{}".format(key)][:, eef_num, :]
                           - ft_data["ref_{}".format(key)][:, eef_num, :], axis = -1)
    rms_pd = np.sqrt((np.mean(np.square(pd_error[0:450])) / 3))
    rms_ft = np.sqrt((np.mean(np.square(ft_error[0:450])) / 3))
    print("PD Error: ", rms_pd)
    print("FT Error: ", rms_ft)

def eef_is_ref_err(key, eef_num):
    pd_error = np.linalg.norm(pd_data["is_{}".format(key)][:, eef_num, :]
                           - pd_data["ref_{}".format(key)][:, eef_num, :], axis = -1)
    ft_error = np.linalg.norm(ft_data["is_{}".format(key)][:, eef_num, :]
                           - ft_data["ref_{}".format(key)][:, eef_num, :], axis = -1)
    rms_pd = np.sqrt((np.mean(np.square(pd_error[0:450])) / 3))
    rms_ft = np.sqrt((np.mean(np.square(ft_error[0:450])) / 3))
    print("PD Error: ", rms_pd)
    print("FT Error: ", rms_ft)

def plot_eef_feature(key, eef_num, axis):
    plt.plot(pd_data["ref_{}".format(key)][:, eef_num, axis], label = "pd_ref")
    plt.plot(pd_data["is_{}".format(key)][:, eef_num, axis], label = "pd_is")
    plt.plot(pd_data["mj_{}".format(key)][:, eef_num, axis], label = "pd_mj")
    plt.plot(ft_data["is_{}".format(key)][:, eef_num, axis], label = "ft_is")
    plt.plot(ft_data["mj_{}".format(key)][:, eef_num, axis], label = "ft_mj")
    plt.plot()
    plt.legend()
    plt.show()

def plot_joint_pos(joint_index):
    plt.plot(pd_data["is_joint_pos"][:, joint_index], label = "pd_is")
    plt.plot(pd_data["mj_joint_pos"][:, joint_index], label = "pd_mj")
    plt.plot(ft_data["is_joint_pos"][:, joint_index], label = "ft_is")
    plt.plot(ft_data["mj_joint_pos"][:, joint_index], label = "ft_mj")
    plt.plot()
    plt.legend()
    plt.show()

eef_feature_error("vel", 0)
eef_ref_err("vel", 0)
eef_is_ref_err("vel", 0)
plot_eef_feature("vel", 0, 0)
plot_joint_pos(17)