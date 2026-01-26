import matplotlib.pyplot as plt
import numpy as np

lcc_ctrl_time = 0.008791044739458206
phys_step_time = 0.027295002569492983

ratio = lcc_ctrl_time / phys_step_time
print(ratio)
# Variance/uncertainty (seconds). Set these to your measured values.
pd_var = np.sqrt(2.891555650172006e-06)
lcc_var = np.sqrt(1.0982071255258301e-05)

# Convert seconds -> milliseconds
lcc_ctrl_ms = lcc_ctrl_time * 1e3
phys_step_ms = phys_step_time * 1e3
pd_var_ms = pd_var * 1e3
lcc_var_ms = lcc_var * 1e3

labels = ["PD step time", "LCC step time"]
x = np.arange(len(labels))
width = 0.6

fig, ax = plt.subplots(figsize=(6, 4))

# PD: physics only
pd_phys = ax.bar(
    x[0],
    phys_step_ms,
    width,
    yerr=pd_var_ms,
    capsize=6,
    label="phys_step_time",
    color="#4C78A8",
)

# FT: stacked physics + LCC
ft_phys = ax.bar(
    x[1],
    phys_step_ms,
    width,
    capsize=6,
    label="phys_step_time",
    color="#4C78A8",
)
ft_lcc = ax.bar(
    x[1],
    lcc_ctrl_ms,
    width,
    bottom=phys_step_ms,
    yerr=lcc_var_ms,
    capsize=6,
    label="lcc_ctrl_time",
    color="#F58518",
)

ax.set_ylabel("Time (ms)")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_title("Graph Comparing Simulation Step Time of PD vs LCC Controllers for 8192 Envs")
ax.grid(axis="y", linestyle=":", alpha=0.5)

# Label the segments
ax.bar_label(pd_phys, labels=[f"{phys_step_ms:.2f} ms"], padding=3)
ax.bar_label(ft_phys, labels=[f"{phys_step_ms:.2f} ms"], padding=3)
ax.bar_label(ft_lcc, labels=[f"{lcc_ctrl_ms:.2f} ms"], padding=3)

# De-duplicate legend entries while keeping order
handles, leg_labels = ax.get_legend_handles_labels()
seen = set()
uniq_handles, uniq_labels = [], []
for h, l in zip(handles, leg_labels):
    if l in seen:
        continue
    seen.add(l)
    uniq_handles.append(h)
    uniq_labels.append(l)
ax.legend(uniq_handles, uniq_labels, loc="upper left")

fig.tight_layout()
plt.show()