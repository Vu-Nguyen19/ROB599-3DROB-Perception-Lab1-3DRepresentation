"""B3: which classes actually decide the Part E ground-robot collisions, and their IoU.

For every colliding ground-robot configuration (results/e/pred_ground_robot.npz), the
class of the nearest non-floor GT surface point decides the collision. Reports each
class's share and the 2 cm model's val IoU, plus subset mIoUs.

  python b3_task_classes.py   # -> results/b/b3_task_classes.json
"""
import json, sys
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]; LAB = ROOT
DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)
sys.path[:0] = [str(LAB), str(LAB / "lab1")]
import segmentation as S
from dataset import load_eval_scene, load_seg_scene
DATA = DATA_ROOT; FLOOR = 2; r = 0.15
scene = load_eval_scene(str(LAB / "data/lab1")); V, F = scene.gt_mesh()
sid = json.loads((scene.root / "cameras.json").read_text())["source"]["scene"]
raw = load_seg_scene(DATA / "segmentation/train" / f"{sid}.npz")
bench = DATA / "scannet_plus_plus/metadata/semantic_benchmark"
classes = [l.strip() for l in (DATA / "segmentation/classes.txt").read_text().splitlines() if l.strip()]
lut, names = S.benchmark_label_map(classes, bench / "map_benchmark.csv", bench / "top100.txt")
vlab = S.remap_top_classes(raw.segment, label_map=lut)
P = np.load(DATA / "results/e/pred_ground_robot.npz"); X, gt = P["X"], P["gt"].astype(bool)
# densify mesh: sample points on non-floor faces with a label
import open3d as o3d
keep = ~((vlab[F] == FLOOR).all(1))
Fk = F[keep]
m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(Fk))
o3d.utility.random.seed(0)
pc = m.sample_points_uniformly(4_000_000); Q = np.asarray(pc.points)
_, nv = cKDTree(V).query(Q, workers=-1); ql = vlab[nv]
d, i = cKDTree(Q).query(X[gt], workers=-1)
dec = ql[i]   # class of the nearest non-floor surface for each colliding configuration
cnt = {}
for c in dec: cnt[int(c)] = cnt.get(int(c), 0) + 1
n = gt.sum()
print(f"{n} colliding ground-robot configurations; median nearest-surface dist {np.median(d)*100:.1f} cm")
z = np.load(DATA / "results/b/all_geo_2cm/val_predictions.npz")
from rob498.metrics import confusion_matrix, iou_from_confusion
cm = confusion_matrix(z["pred"], z["gt"], 100); iou = iou_from_confusion(cm)["per_class_iou"]
rows = sorted(cnt.items(), key=lambda x: -x[1])
print(f"{'class':22s} {'share':>6s} {'val IoU':>8s}")
for c, k in rows:
    nm = names[c] if c >= 0 else "(unlabelled)"
    print(f"{nm:22s} {k/n:6.1%} {iou[c] if c>=0 else float('nan'):8.3f}")
lab = [c for c, k in rows if c >= 0]
w = np.array([cnt[c] for c in lab], float); ious = iou[lab]
ok = ~np.isnan(ious)
print("full mIoU", np.nanmean(iou))
print("subset mIoU (classes that decide >=1 collision):", len(lab), np.nanmean(ious))
big = [c for c in lab if cnt[c] / n >= 0.01]
print("subset mIoU (>=1% of collisions):", len(big), np.nanmean(iou[big]), [names[c] for c in big])
print("collision-weighted IoU:", float((w[ok] * ious[ok]).sum() / w[ok].sum()))
print("floor IoU", iou[FLOOR])
json.dump(dict(n_colliding=int(n), rows=[dict(cls=(names[c] if c >= 0 else "(unlabelled)"), share=k / n,
                                              val_iou=(float(iou[c]) if c >= 0 else None)) for c, k in rows],
               full_miou=float(np.nanmean(iou)), subset_all_deciding=float(np.nanmean(ious)), n_all=len(lab),
               subset_ge1pct=float(np.nanmean(iou[big])), n_ge1pct=len(big),
               collision_weighted_iou=float((w[ok] * ious[ok]).sum() / w[ok].sum()), floor_iou=float(iou[FLOOR])),
          open(DATA / "results/b/b3_task_classes.json", "w"), indent=1)
