import numpy as np
import matplotlib.pyplot as plt

def import_data(model, run):
    data = np.load("data/{}/{}/mj_track.npz".format(model, run))
    action_pos = data["action_pos"]
    joint_pos = data["joint_pos"]
    return joint_pos, action_pos

def plot_series(
    series,
    *,
    title: str | None = None,
    xlabel: str = "timestep",
    ylabel: str = "value",
    figsize=(10, 4),
    grid_alpha: float = 0.3,
):
    """Plot multiple 1D vectors on the same line chart.

    Args:
        series: dict[str, array_like] or list[tuple[str, array_like]]
            Each vector will be flattened and truncated to the shortest length.
        title: Optional plot title.
    """

    def _base_label(name: str) -> str:
        # Expected labels like: "pos (NLE)", "action (NLE)" -> base "NLE"
        if "(" in name and ")" in name:
            return name.split("(", 1)[1].rsplit(")", 1)[0].strip()
        return name

    if isinstance(series, dict):
        items = list(series.items())
    else:
        items = list(series)

    items = [(str(name), np.asarray(v).reshape(-1)) for name, v in items]
    if not items:
        raise ValueError("No series provided")

    n = min(v.shape[0] for _, v in items)
    t = np.arange(n)

    # Deterministic color assignment per base label
    base_labels_in_order: list[str] = []
    for name, _ in items:
        b = _base_label(name)
        if b not in base_labels_in_order:
            base_labels_in_order.append(b)

    prop_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not prop_cycle:
        prop_cycle = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]

    color_for_base = {
        b: prop_cycle[i % len(prop_cycle)] for i, b in enumerate(base_labels_in_order)
    }

    plt.figure(figsize=figsize)
    for name, v in items:
        lower = name.lower()
        is_action = "action" in lower
        base = _base_label(name)
        plt.plot(
            t,
            v[:n],
            label=name,
            linestyle=":" if is_action else "-",
            color=color_for_base.get(base),
        )

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if title:
        plt.title(title)
    plt.grid(True, alpha=grid_alpha)
    plt.legend()
    plt.tight_layout()

def rms_error(pos: np.ndarray, action: np.ndarray) -> float:
    """Compute RMS error between pos and action vectors, aligning to shortest length."""
    pos = np.asarray(pos).reshape(-1)
    action = np.asarray(action).reshape(-1)
    n = min(pos.shape[0], action.shape[0])
    if n == 0:
        return float("nan")
    diff = pos[:n] - action[:n]
    return float(np.sqrt(np.mean(diff * diff)))

no_nle_pos, no_nle_action = import_data("ft", "CMU_41_02_NO_NLE")
nle_pos, nle_action = import_data("ft", "CMU_41_02_NLE")

# Optional PD run(s): only plot if the file exists
pd_pos = pd_action = None
try:
    pd_pos, pd_action = import_data("pd", "CMU_41_02")
except FileNotFoundError:
    pass

index = 17  # Right Knee Joint

# Print RMS errors for each available pair at this joint index (timesteps 0:300)
sl = slice(0, 300)
print(
    f"RMS(pos-action) joint {index} (no NLE) [0:300]: "
    f"{rms_error(no_nle_pos[sl, index], no_nle_action[sl, index]):.6f}"
)
print(
    f"RMS(pos-action) joint {index} (NLE) [0:300]: "
    f"{rms_error(nle_pos[sl, index], nle_action[sl, index]):.6f}"
)
if pd_pos is not None and pd_action is not None:
    print(
        f"RMS(pos-action) joint {index} (PD) [0:300]: "
        f"{rms_error(pd_pos[sl, index], pd_action[sl, index]):.6f}"
    )

series_to_plot = {
    "pos (no NLE)": no_nle_pos[:300, index],
    "action (no NLE)": no_nle_action[:300, index],
    "pos (NLE)": nle_pos[:300, index],
    "action (NLE)": nle_action[:300, index],
}

if pd_pos is not None and pd_action is not None:
    series_to_plot.update({
        "pos (PD)": pd_pos[:300, index],
        "action (PD)": pd_action[:300, index],
    })

plot_series(
    series_to_plot,
    title=f"Joint index {index}",
    ylabel="rad",
)


plt.show()