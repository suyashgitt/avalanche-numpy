"""Optional chart generation. Matplotlib stays outside the training path."""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": "#102d49",
        "axes.labelcolor": "#102d49",
        "font.size": 11,
    }
)
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained")
for row, (name, title) in enumerate(
    [("mnist", "MNIST   /   MLP"), ("fashion", "Fashion-MNIST   /   CNN")]
):
    ep, loss, tr, val, *_ = np.loadtxt(
        folder / (name + ".csv"), skiprows=1, delimiter=","
    ).T
    a, b = axes[row]
    a.set_title(title, loc="left", weight="bold", pad=12)
    a.plot(ep, loss, color="#6551bc", lw=2.5, marker=".")
    a.set_ylabel("Training cross-entropy")
    b.plot(ep, tr * 100, color="#dc6934", label="Train", lw=2)
    b.plot(ep, val * 100, color="#007b77", label="Validation", lw=2.5)
    j = val.argmax()
    b.scatter(ep[j], 100 * val[j], s=70, color="#007b77")
    b.annotate(
        f"{val[j]:.2%} at epoch {int(ep[j])}",
        (ep[j], 100 * val[j]),
        xytext=(-120, -35),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->"),
    )
    b.set_ylabel("Accuracy (%)")
    b.legend(loc="lower right", frameon=False)
    for ax in (a, b):
        ax.grid(axis="y", alpha=0.22)
        ax.set_xticks([1, 3, 5, 7, 9, 11, 14])
        ax.set_xlabel("Epoch")
fig.savefig(folder / "curves.png", dpi=155)
