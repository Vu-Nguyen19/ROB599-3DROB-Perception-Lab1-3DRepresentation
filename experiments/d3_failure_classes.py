"""D3 failure characterisation: which GT surfaces the worst VGGT points lie on.

Each VGGT point (229 views, Sim(3)-aligned, confidence-filtered as in D3) takes the
ScanNet++ top-100 class of its nearest GT mesh vertex. The worst decile (largest
distance to the GT) is compared with all points, per class. Also reports how many
training cameras see each point (frustum test, no occlusion) as a view-coverage proxy.

  python d3_failure_classes.py   # -> results/d/d3_failure_classes.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lab1")]
DATA = Path(os.environ.get("ROB498_DATA", ROOT / "data" / "lab1"))
RES = DATA / "results"

import segmentation as S                                       # noqa: E402
from dataset import load_eval_scene, load_seg_scene            # noqa: E402

scene = load_eval_scene(str(DATA))
sid = json.loads((scene.root / "cameras.json").read_text())["source"]["scene"]
V, F = scene.gt_mesh()
raw = load_seg_scene(DATA / "segmentation/train" / f"{sid}.npz")
assert len(raw.segment) == len(V) and np.allclose(raw.coord, V, atol=1e-4)
bench = DATA / "scannet_plus_plus/metadata/semantic_benchmark"
classes = [l.strip() for l in (DATA / "segmentation/classes.txt").read_text().splitlines() if l.strip()]
lut, names = S.benchmark_label_map(classes, bench / "map_benchmark.csv", bench / "top100.txt")
vlab = S.remap_top_classes(raw.segment, label_map=lut)

z = np.load(RES / "d" / "vggt_229views.npz")
P, d = z["points_world"].astype(np.float64), z["dist_pred_to_gt"]
_, nn = cKDTree(V).query(P, workers=-1)
lab = vlab[nn]
thr = float(np.quantile(d, 0.9))
worst = d >= thr


def share(mask):
    out = {}
    for c in np.unique(lab[mask]):
        out["unlabelled" if c < 0 else names[c]] = float((lab[mask] == c).mean())
    return out


all_s, worst_s = share(np.ones(len(P), bool)), share(worst)
rows = sorted(worst_s, key=worst_s.get, reverse=True)

# view coverage: number of training cameras whose frustum contains the point (depth 0.1-8 m)
T = scene.poses(scene.train)                          # camera-to-world, OpenCV axes
K, W, H = scene.K, scene.width, scene.height
sub = np.random.default_rng(0).choice(len(P), size=min(300_000, len(P)), replace=False)
Ps, ws = P[sub], worst[sub]
count = np.zeros(len(Ps), np.int32)
for Twc in T:
    Tcw = np.linalg.inv(Twc)
    pc = Ps @ Tcw[:3, :3].T + Tcw[:3, 3]
    zc = pc[:, 2]
    u = K[0, 0] * pc[:, 0] / zc + K[0, 2]; v = K[1, 1] * pc[:, 1] / zc + K[1, 2]
    count += (zc > 0.1) & (zc < 8) & (u >= 0) & (u < W) & (v >= 0) & (v < H)

res = dict(threshold_m=thr, n_points=int(len(P)),
           worst_decile_share={k: worst_s[k] for k in rows},
           all_points_share={k: all_s.get(k, 0.0) for k in rows},
           views_seeing_point_median=dict(all=float(np.median(count)), worst=float(np.median(count[ws])),
                                          rest=float(np.median(count[~ws]))),
           frac_seen_by_lt10_views=dict(worst=float((count[ws] < 10).mean()), rest=float((count[~ws] < 10).mean())))
out = RES / "d" / "d3_failure_classes.json"
out.write_text(json.dumps(res, indent=1))
print(f"worst decile > {thr * 100:.1f} cm")
for k in rows[:12]:
    print(f"  {k:20s} worst {worst_s[k]:.3f}  all {all_s.get(k, 0):.3f}  ratio {worst_s[k] / max(all_s.get(k, 1e-9), 1e-9):.2f}")
print("views seeing point (median):", res["views_seeing_point_median"])
print("seen by <10 views:", res["frac_seen_by_lt10_views"])
print(out)
