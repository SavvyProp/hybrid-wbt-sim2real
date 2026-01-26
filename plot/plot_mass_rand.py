import numpy as np
import matplotlib.pyplot as plt

class mass_rand_series:
    def __init__(self, model, run, facs_list):
        base_mj_data = np.load("data/{}/{}/mj_track.npz".format(model, run))
        self.is_data = np.load("data/{}/{}/tracking_play_data.npz".format(model, run))
        data_list = [base_mj_data]
        self.facs_list = facs_list
        for fac in facs_list:
            fac_str = f"{fac}".replace(".", "_")
            mj_data = np.load("data/{}/{}/mj_track_mass{}.npz".format(model, run, fac_str))
            data_list.append(mj_data)
        self.data_list = data_list

        # Align time dimension (dim 0) between Mujoco recordings and Isaac Sim recordings.
        # Some runs may have different lengths; clip everything to the shortest.
        mj_T = min(int(d["body_pos"].shape[0]) for d in self.data_list)
        is_T = int(self.is_data["sim_vel"].shape[0]) if "sim_vel" in self.is_data.files else mj_T
        self.T = int(min(mj_T, is_T))

        # calculate special values (pos err over time), (vel err over time)

        self.pos_err = self.pos_err_over_time() # (K by T by 5)
        self.vel_err = self.vel_err_over_time() # (K by T by 5)
        self.base_pos_err = self.pos_err[:, :, 0]
        self.base_vel_err = self.vel_err[:, :, 0]
        self.is_rms_err = self.vel_rms_err() # (K numbers)
        
    def pos_err_over_time(self):
        base_data = self.data_list[0]
        base_pos = base_data["body_pos"][: self.T]
        pos_errs = np.zeros((len(self.data_list), base_pos.shape[0], base_pos.shape[1]))
        for k, data in enumerate(self.data_list):
            mj_pos = data["body_pos"][: self.T]
            pos_errs[k] = np.linalg.norm(mj_pos - base_pos, axis=-1)
        return pos_errs
    
    def vel_err_over_time(self):
        base_data = self.data_list[0]
        base_vel = base_data["body_vel"][: self.T]
        vel_errs = np.zeros((len(self.data_list), base_vel.shape[0], base_vel.shape[1]))
        for k, data in enumerate(self.data_list):
            mj_vel = data["body_vel"][: self.T]
            vel_errs[k] = np.linalg.norm(mj_vel - base_vel, axis=-1)
        return vel_errs
    
    def vel_rms_err(self):
        # Clip Isaac Sim data to match MJ length.
        is_vel_full = np.mean(self.is_data["sim_vel"], axis = 1)[:, 0, :]
        is_vel = is_vel_full[: self.T]

        rms_vel_errs = []
        for data in self.data_list:
            mj_vel = data["body_vel"][: self.T, 0, :]
            err = np.linalg.norm(mj_vel - is_vel, axis = -1)
            # preserve original behavior: compute over first 450 samples when available
            N = min(450, err.shape[0])
            rms_vel_err = np.sqrt((np.mean(np.square(err[:N])) / 3))
            rms_vel_errs.append(rms_vel_err)
        return np.array(rms_vel_errs)

run = "HDM_R"
ft_facs_list = [0.9, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]
pd_facs_list = [0.9, 1.1, 1.2, 1.3, 1.4, 1.5]
#ft = mass_rand_series("ft", run, facs_list=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
#pd = mass_rand_series("pd", run, facs_list=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.3, 1.4])
ft = mass_rand_series("ft", run, facs_list=ft_facs_list)
pd = mass_rand_series("pd", run, facs_list=pd_facs_list)
plot_dict = {
    "lcc": ft,
    "pd": pd,
}


def plot_base_pos_err_mass_sweep(plot_dict, *, which="pos", t=None, ax=None, title=None, alpha=0.9, lw=2.0):
    """Plot base_pos_err or base_vel_err over time for each mass factor, grouped by key in plot_dict.

    Each entry in plot_dict should be a mass_rand_series. All factors for a given key
    share the same color; different factors are distinguished by line style.

    Args:
        plot_dict: dict[str, mass_rand_series]
        which: "pos" to plot base_pos_err, "vel" to plot base_vel_err
        t: Optional 1D array of time values; defaults to range(T)
        ax: Optional matplotlib Axes
        title: Optional plot title
        alpha: Line transparency
        lw: Line width

    Returns:
        (fig, ax)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    else:
        fig = ax.figure

    # deterministic order + stable colors
    keys = list(plot_dict.keys())
    colors = {
        "ft": "tab:blue",
        "pd": "tab:orange",
    }
    fallback = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2", "C3"])

    # line styles reused across different numbers of factors
    linestyles = ["-", "--", ":", "-."]

    which = str(which).lower()
    if which not in {"pos", "vel"}:
        raise ValueError(f"which must be one of {{'pos','vel'}}, got {which!r}")

    for i, key in enumerate(keys):
        series = plot_dict[key]
        y = series.base_pos_err if which == "pos" else series.base_vel_err  # shape (K, T)

        if y.ndim != 2:
            raise ValueError(f"Expected selected series to have shape (K, T); got {y.shape} for '{key}'")

        K, T = y.shape
        tt = np.arange(T) if t is None else np.asarray(t)
        if tt.shape[0] != T:
            raise ValueError(f"t must have length {T}, got {tt.shape[0]} for '{key}'")

        color = colors.get(key, fallback[i % len(fallback)])

        # k=0 is the base track (0 error); still plotted for completeness
        labels = ["base"] + [f"x{fac:g}" for fac in getattr(series, "facs_list", [])]
        if len(labels) != K:
            labels = [f"k={k}" for k in range(K)]

        for k in range(K):
            ls = linestyles[k % len(linestyles)]
            # slightly vary alpha for readability when many lines overlap
            a = alpha if k == 0 else max(0.25, alpha - 0.10 * min(k, 4))
            ax.plot(tt, y[k], color=color, linestyle=ls, linewidth=lw, alpha=a,
                    label=f"{key}:{labels[k]}")

    ax.set_xlabel("t")
    ax.set_ylabel("base pos err" if which == "pos" else "base vel err")
    ax.grid(True, alpha=0.3)
    if title is None:
        title = "Base position error vs time (mass sweep)" if which == "pos" else "Base velocity error vs time (mass sweep)"
    ax.set_title(title)
    ax.legend(ncols=2, fontsize=9, frameon=False)
    fig.tight_layout()
    return fig, ax


def plot_is_rms_err_bar(plot_dict, *, ax=None, title=None, bar_width=0.35, alpha=0.9):
    """Plot is_rms_err as grouped bars for each entry in plot_dict.

    Each series contributes K bars (base + each fac). Bars are grouped by factor.

    Note:
        Factors are aligned by value across all series so the "base" (factor=1.0)
        appears in the correct location rather than always being the first bar.

    Args:
        plot_dict: dict[str, mass_rand_series]
        ax: Optional matplotlib Axes
        title: Optional chart title
        bar_width: Width of each bar within a group
        alpha: Bar transparency

    Returns:
        (fig, ax)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure

    keys = list(plot_dict.keys())

    # stable colors
    colors = {
        "ft": "tab:blue",
        "pd": "tab:orange",
    }
    fallback = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2", "C3"])

    # Collect union of factor values across all series.
    # Convention: index 0 in is_rms_err corresponds to base (factor=1.0).
    def _factor_values_for(series):
        facs = [1.0] + [float(f) for f in getattr(series, "facs_list", [])]
        return facs

    all_factors = set()
    for key in keys:
        all_factors.update(_factor_values_for(plot_dict[key]))

    # Prefer displaying base at factor=1.0, sorted numerically.
    factor_values = sorted(all_factors)

    def _label_for_factor(f):
        if np.isclose(f, 1.0):
            return "base"
        return f"x{f:g}"

    xticklabels = [_label_for_factor(f) for f in factor_values]

    # x positions for factor groups
    x = np.arange(len(factor_values))

    # center bars around group positions
    n = len(keys)
    offsets = (np.arange(n) - (n - 1) / 2.0) * bar_width

    # Plot each controller's bars aligned by factor value.
    for i, key in enumerate(keys):
        series = plot_dict[key]
        series_factors = _factor_values_for(series)
        series_y = np.asarray(series.is_rms_err).reshape(-1)

        # Map factor -> rms value (pad with NaN if lengths mismatch)
        factor_to_y = {}
        for j, f in enumerate(series_factors):
            factor_to_y[f] = float(series_y[j]) if j < series_y.size else np.nan

        y_aligned = np.array([factor_to_y.get(f, np.nan) for f in factor_values], dtype=float)

        color = colors.get(key, fallback[i % len(fallback)])
        ax.bar(x + offsets[i], y_aligned, width=bar_width, color=color, alpha=alpha, label=key)

    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels)
    ax.set_ylabel("Base RMS vel err (m/s)")
    ax.grid(True, axis="y", alpha=0.3)
    if title is None:
        title = "Base RMS velocity error (mass sweep)"
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig, ax


# Example usage when running this file directly in an interactive session:
fig, ax = plot_base_pos_err_mass_sweep(plot_dict, which = "pos")
plt.show()

fig, ax = plot_is_rms_err_bar(plot_dict)
plt.show()