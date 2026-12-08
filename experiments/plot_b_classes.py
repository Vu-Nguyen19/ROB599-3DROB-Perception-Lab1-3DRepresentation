"""Part B report figures: per-class IoU of the 2 cm model (B1) and mIoU / latency against
voxel size (B2).

  python plot_b_classes.py   # -> results/figures/b_per_class.png, b2_voxel.png
"""
import json
import math
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(f"{DATA_ROOT}/results")
OUT = RES / "figures"
BLUE, INK, INK2, GRID = "#257de0", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6})


def metrics(run):
    return json.loads((RES / "b" / run / "metrics.json").read_text())


# B1: every class's IoU, sorted (classes absent from the validation set are dropped, not zeroed)
m = metrics("all_geo_2cm")
iou = {k: v for k, v in m["per_class_iou"].items() if v is not None and not math.isnan(v)}
names = sorted(iou, key=iou.get, reverse=True)
fig, ax = plt.subplots(figsize=(7.0, 1.9), constrained_layout=True)
ax.bar(range(len(names)), [iou[n] for n in names], width=0.75, color=BLUE)
ax.axhline(m["miou"], color=INK, lw=0.8, ls="--")
ax.text(len(names) - 1, m["miou"] + 0.02, f"mIoU {m['miou']:.3f}", ha="right", va="bottom", color=INK)
ax.set_xticks(range(len(names)))
ax.set_xticklabels([n.replace("_", " ") for n in names], rotation=90, fontsize=4.6)
ax.set_xlim(-0.8, len(names) - 0.2)
ax.set_ylim(0, 1); ax.set_ylabel("IoU")
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.tick_params(axis="x", length=0, pad=1)
fig.savefig(OUT / "b_per_class.png", dpi=300)
print(OUT / "b_per_class.png", f"{len(names)} classes, {sum(v == 0 for v in iou.values())} at zero")

# B2: mIoU and latency against voxel size, one panel each (different units, no shared axis)
runs = [(2, "all_geo_2cm"), (5, "all_geo_5cm"), (10, "all_geo_10cm")]
vox = [v for v, _ in runs]
ms = [metrics(r) for _, r in runs]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.4, 1.45), constrained_layout=True)
for a, ys, lab, fmt in [(a1, [x["miou"] for x in ms], "val mIoU", "{:.3f}"),
                        (a2, [x["latency_ms_mean"] for x in ms], "latency (ms / scene)", "{:.0f}")]:
    a.plot(vox, ys, "-o", color=BLUE, lw=1.4, ms=4)
    for x, y in zip(vox, ys):
        a.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, 5), ha="center", color=INK)
    a.set_xlim(0.3, 11.2); a.set_xticks(vox); a.set_xlabel("voxel size (cm)"); a.set_ylabel(lab)
    a.set_ylim(0, max(ys) * 1.3)
    a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
fig.savefig(OUT / "b2_voxel.png", dpi=300)
print(OUT / "b2_voxel.png")
