"""Part B training curves (per-epoch loss and mIoU) for the 2/5/10 cm runs.

  python plot_b_training.py   # -> results/figures/b_training_curves.png
"""
import json
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(f"{DATA_ROOT}/results")
RUNS = [("all_geo_2cm", "2 cm", "#257de0"), ("all_geo_5cm", "5 cm", "#f47230"),
        ("all_geo_10cm", "10 cm", "#00b894")]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
for run, label, c in RUNS:
    L = json.loads((RES / "b" / run / "log.json").read_text())
    ep = [e["epoch"] for e in L["epochs"]]
    a1.plot(ep, [e["loss"] for e in L["epochs"]], color=c, lw=2, label=label)
    a2.plot(ep, [e["val_miou"] for e in L["epochs"]], color=c, lw=2, label=f"{label} val")
    a2.plot(ep, [e["train_miou"] for e in L["epochs"]], color=c, lw=1.5, ls="--", label=f"{label} train")
    a2.plot(L["best_epoch"], L["best_val_miou"], "o", ms=8, color=c, mec="white", mew=2)
    a2.annotate(f"{L['best_val_miou']:.3f}", (ep[-1], L["epochs"][-1]["val_miou"]),
                xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    if run == "all_geo_2cm":
        a3.plot(ep, [e["lr"] for e in L["epochs"]], color=INK2, lw=2)
a1.set(title="Training loss (mean per epoch)", xlabel="epoch", ylabel="cross-entropy")
a2.set(title="mIoU, top-100 classes (solid val, dashed train)", xlabel="epoch", ylabel="mIoU")
a3.set(title="Learning rate (poly decay, same for all runs)", xlabel="epoch", ylabel="lr")
a1.legend(frameon=False)
a2.set_xlim(right=33)
for a in (a1, a2, a3):
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
fig.suptitle("Part B MinkUNet34C, from scratch, height feature, 855 train / 50 val scenes, seed 0",
             color=INK, fontsize=10.5)
out = RES / "figures" / "b_training_curves.png"
fig.savefig(out, dpi=160)
print(out)
