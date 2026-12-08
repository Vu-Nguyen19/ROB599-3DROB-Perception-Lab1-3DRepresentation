"""New report figures: B qualitative segmentation, E occupancy slices (incl. 3DGS -> occupancy).

  python make_report_figures.py [--only seg|occ]
    -> results/figures/b_seg_qual.jpg, results/figures/e_occupancy_slice.png
       results/b/seg_qual_scenes.json (per-val-scene mIoU used to pick the examples)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)
LAB = ROOT
sys.path[:0] = [str(LAB), str(LAB / "lab1"), str(ROOT / "experiments")]
import downstream as E  # noqa: E402
import segmentation as S  # noqa: E402
import splatting as C  # noqa: E402
from dataset import load_eval_scene, load_seg_scene  # noqa: E402
from make_cd_figures import render_points  # noqa: E402
from run_part_e import segment_cloud  # noqa: E402
from rob498.metrics import confusion_matrix, iou_from_confusion  # noqa: E402

DATA = DATA_ROOT
RES = DATA / "results"
FIG = RES / "figures"
FLOOR, R_ROBOT = 2, 0.15
B_RUN = RES / "b" / "all_geo_2cm"


def label_tools():
    bench = DATA / "scannet_plus_plus/metadata/semantic_benchmark"
    classes = [l.strip() for l in (DATA / "segmentation/classes.txt").read_text().splitlines() if l.strip()]
    lut, names = S.benchmark_label_map(classes, bench / "map_benchmark.csv", bench / "top100.txt")
    return lut, names


def palette(lut, n_scenes=60):
    """Class colours = the ScanNet++ label colormap that the course files store in `color`."""
    pal = np.full((S.NUM_TOP_CLASSES, 3), -1, int)
    for p in sorted((DATA / "segmentation/train").glob("*.npz"))[:n_scenes]:
        z = np.load(p)
        lab = S.remap_top_classes(z["segment"], label_map=lut)
        for c in np.unique(lab[lab >= 0]):
            if pal[c, 0] < 0:
                pal[c] = z["color"][np.flatnonzero(lab == c)[0]]
        if (pal[:, 0] >= 0).all():
            break
    rng = np.random.default_rng(0)
    miss = pal[:, 0] < 0
    pal[miss] = rng.integers(40, 220, (miss.sum(), 3))
    return pal.astype(np.uint8)


def topdown(pts, cols, size=520):
    keep = pts[:, 2] < np.quantile(pts[:, 2], 0.98) - 0.35          # cut the ceiling
    p, c = pts[keep], cols[keep]
    lo, hi = p.min(0), p.max(0)
    mpp = max((hi[0] - lo[0]), (hi[1] - lo[1])) / size
    w, h = int((hi[0] - lo[0]) / mpp) + 1, int((hi[1] - lo[1]) / mpp) + 1
    return render_points(p, c, None, None, w, h, 1, ortho=(lo[0], lo[1], mpp))


def fig_segmentation():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lut, names = label_tools()
    pal = palette(lut)
    grey = np.array([170, 170, 170], np.uint8)

    def colour(lab):
        out = np.tile(grey, (len(lab), 1))
        ok = lab >= 0
        out[ok] = pal[lab[ok]]
        return out

    # per-val-scene mIoU -> pick a good and a median scene
    rows = []
    for p in sorted((DATA / "segmentation/val").glob("*.npz")):
        sc = load_seg_scene(p)
        gt = S.remap_top_classes(sc.segment, label_map=lut)
        pred, _ = segment_cloud(sc.coord, B_RUN)
        r = iou_from_confusion(confusion_matrix(pred, gt, S.NUM_TOP_CLASSES))
        acc = float((pred[gt >= 0] == gt[gt >= 0]).mean())
        rows.append(dict(scene=p.stem, miou=float(r["miou"]), acc=acc, n=int(len(gt))))
        print(f"  {p.stem}: mIoU {r['miou']:.3f} acc {acc:.3f}", flush=True)
    (RES / "b/seg_qual_scenes.json").write_text(json.dumps(rows, indent=1))
    by = sorted(rows, key=lambda r: r["miou"])
    picks = [by[-1], by[len(by) // 2]]

    panels = []
    for r in picks:
        sc = load_seg_scene(DATA / "segmentation/val" / f"{r['scene']}.npz")
        gt = S.remap_top_classes(sc.segment, label_map=lut)
        pred, _ = segment_cloud(sc.coord, B_RUN)
        panels.append((f"val {r['scene']} (mIoU {r['miou']:.2f}, acc {r['acc']:.2f})", sc.coord, gt, pred))
    # eval scene: the sensor cloud Part E uses, GT from the nearest mesh vertex
    scene = load_eval_scene(str(LAB / "data/lab1"))
    V, _ = scene.gt_mesh()
    sid = json.loads((scene.root / "cameras.json").read_text())["source"]["scene"]
    vlab = S.remap_top_classes(load_seg_scene(DATA / "segmentation/train" / f"{sid}.npz").segment, label_map=lut)
    pts, _ = scene.fused_points(scene.train, stride=2, voxel=0.01)
    pred, _ = segment_cloud(pts, B_RUN)
    from scipy.spatial import cKDTree
    gt = vlab[cKDTree(V).query(pts, workers=-1)[1]]
    acc = float((pred[gt >= 0] == gt[gt >= 0]).mean())
    panels.append((f"Part E scene {sid}, depth-fused cloud (acc {acc:.2f})", pts, gt, pred))

    cols = ["ground truth", "prediction (2 cm model)", "correct (green) / wrong (red)", "floor (tan) / obstacle (blue)"]
    fig, ax = plt.subplots(len(panels), 4, figsize=(14, 3.3 * len(panels)), constrained_layout=True)
    for i, (title, P, g, pr) in enumerate(panels):
        ok = g >= 0
        cw = np.tile(grey, (len(g), 1)); cw[ok & (pr == g)] = (40, 170, 60); cw[ok & (pr != g)] = (220, 40, 40)
        fo = np.where((pr == FLOOR)[:, None], [[205, 170, 110]], [[60, 100, 200]]).astype(np.uint8)
        for j, im in enumerate([topdown(P, colour(g)), topdown(P, colour(pr)), topdown(P, cw), topdown(P, fo)]):
            ax[i, j].imshow(im); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            for s in ax[i, j].spines.values():
                s.set_visible(False)
            if i == 0:
                ax[i, j].set_title(cols[j], fontsize=11)
        ax[i, 0].set_ylabel(title, fontsize=9)
    fig.savefig(FIG / "b_seg_qual.jpg", dpi=130, pil_kwargs=dict(quality=90))
    print("wrote", FIG / "b_seg_qual.jpg", "picks", [p["scene"] for p in picks])


def splat_response(q, x):
    """max_i alpha_i exp(-1/2 d^T (Sigma_i + r^2 I)^-1 d) using a SplatOccupancy's arrays."""
    best = np.zeros(len(x), np.float32)
    for tree, ids, rad in q.bins:
        cand = tree.query_ball_point(x, rad, workers=-1)
        lens = np.fromiter((len(c) for c in cand), dtype=np.int64, count=len(cand))
        if not lens.sum():
            continue
        qi = np.repeat(np.arange(len(x)), lens)
        gi = ids[np.concatenate([np.asarray(c, dtype=np.int64) for c in cand if len(c)])]
        for s in range(0, len(qi), 5_000_000):
            a, b = qi[s:s + 5_000_000], gi[s:s + 5_000_000]
            d = (x[a] - q.mu[b]).astype(np.float32)
            dl = np.einsum("mji,mj->mi", q.R[b], d)
            m = np.einsum("mi,mi->m", dl * dl, q.inv_var[b])
            resp = np.exp(q.log_a_over_tau[b] - 0.5 * m) * q.tau           # alpha exp(-m/2)
            np.maximum.at(best, a, resp)
    return best


def fig_occupancy(heights=(0.35, 2.4), cell=0.02):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    scene = load_eval_scene(str(LAB / "data/lab1"))
    V, F = scene.gt_mesh()
    r = R_ROBOT
    tsdf = E.TSDFOccupancy(scene.depths(scene.train), scene.poses(scene.train), scene.depth_intrinsics(),
                           voxel_size_m=0.04, robot_radius_m=r, distance="esdf")
    z = np.load(RES / "c/splats.npz")
    model = C.SplatModel(means=z["means"], scales=z["scales"], rotations=z["rotations"],
                         opacities=z["opacities"], sh_coeffs=z["sh_coeffs"])
    keep = C._anisotropy_masks(model, 0.5, 10.0, 0.02, None)["keep"]
    splat = E.SplatOccupancy(model, r, keep=keep)
    splat_field = E.SplatOccupancy(model, r, tau=0.05, keep=keep)       # wider support, same Gaussians
    d = np.load(RES / "d/vggt_229views.npz")
    vggt = E.FeedForwardOccupancy(SimpleNamespace(points=d["points_model"]), d["sim3"], r)
    pts, _ = scene.fused_points(scene.train, stride=2, voxel=0.01)
    labels, _ = segment_cloud(pts, B_RUN)
    seg = E.SegmentationOccupancy(pts, labels, list(range(S.NUM_TOP_CLASSES)), r)

    P = np.load(RES / "e/pred_any_surface.npz"); X = P["X"]
    lo, hi = X.min(0)[:2] - 0.1, X.max(0)[:2] + 0.1
    xs = np.arange(lo[0], hi[0], cell); ys = np.arange(lo[1], hi[1], cell)
    gx, gy = np.meshgrid(xs, ys)
    names = ["TSDF (ESDF)", "3DGS (C2 keep, $o_r\\geq0.5$)", "VGGT (229 views)", "segmentation (2 cm)"]
    fig, ax = plt.subplots(len(heights), 6, figsize=(17, 3.2 * len(heights)), constrained_layout=True)
    stats = {}
    for i, hz in enumerate(heights):
        Q = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, hz)], 1)
        g = E.label_ground_truth_occupancy(Q, V, F, r).reshape(gx.shape)
        inside = E.observed_mask(Q, scene.poses(scene.names), scene.K, scene.width, scene.height, V, F,
                                 r).reshape(gx.shape)                    # the sampler's own test region
        sec = np.abs(V[:, 2] - hz) < 0.01                                          # mesh cross-section
        im = np.ones(gx.shape + (3,)); im[g] = 0.55; im[~inside] = 0.93
        ax[i, 0].imshow(im, origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]))
        ax[i, 0].plot(V[sec, 0], V[sec, 1], ",", color="k")
        ax[i, 0].set_title(f"GT, z = {hz} m (grey: within r of mesh)" if i == 0 else f"GT, z = {hz} m", fontsize=9)
        for j, (nm, q) in enumerate(zip(names, [tsdf, splat, vggt, seg])):
            p = q.is_occupied(Q).reshape(gx.shape)
            im = np.ones(gx.shape + (3,))
            im[p & g] = 0.55
            im[p & ~g] = (0.85, 0.15, 0.15)
            im[~p & g] = (0.2, 0.45, 0.9)
            im[~inside] = 0.93                                             # not in the test region
            ax[i, j + 1].imshow(im, origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]))
            fa = float((p & ~g & inside).sum() / max((~g & inside).sum(), 1))
            mi = float((~p & g & inside).sum() / max((g & inside).sum(), 1))
            stats[f"{nm}@{hz}"] = dict(false_alarm_area=fa, missed_area=mi)
            ax[i, j + 1].set_title(f"{nm}\nfalse-alarm area {fa:.0%}, missed {mi:.0%}", fontsize=9)
        f = splat_response(splat_field, Q.astype(np.float64)).reshape(gx.shape)
        hm = ax[i, 5].imshow(f, origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]), cmap="magma_r", vmin=0, vmax=1)
        ax[i, 5].contour(gx, gy, f, levels=[0.5], colors="c", linewidths=0.8)
        ax[i, 5].contour(gx, gy, g.astype(float), levels=[0.5], colors="k", linewidths=0.6)
        ax[i, 5].set_title("3DGS field $o_r(x)$; cyan: 0.5 level set,\nblack: GT boundary", fontsize=9)
        if i == len(heights) - 1:
            fig.colorbar(hm, ax=ax[:, 5], shrink=0.6, label="$o_r$")
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
    fig.legend(handles=[Patch(color="0.55", label="occupied, correct"), Patch(color=(0.85, 0.15, 0.15), label="false alarm"),
                        Patch(color=(0.2, 0.45, 0.9), label="missed"),
                        Patch(color="0.93", label="unobserved (not tested)")], loc="lower center", ncol=4,
               bbox_to_anchor=(0.42, -0.04), frameon=False)
    fig.savefig(FIG / "e_occupancy_slice.png", dpi=140, bbox_inches="tight")
    (RES / "e/occupancy_slice_stats.json").write_text(json.dumps(stats, indent=1))
    print("wrote", FIG / "e_occupancy_slice.png", json.dumps(stats, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["seg", "occ"], default=None)
    a = ap.parse_args()
    if a.only in (None, "seg"):
        fig_segmentation()
    if a.only in (None, "occ"):
        fig_occupancy()
