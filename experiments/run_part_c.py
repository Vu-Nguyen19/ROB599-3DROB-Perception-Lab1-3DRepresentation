"""Lab 1 Part C driver: fit 3DGS on the eval scene's TRAINING views, evaluate held-out
views (C1), extract surfaces (C2), score geometry at the lab threshold (C3).

  conda activate rob498-me
  CUDA_VISIBLE_DEVICES=1 python run_part_c.py --out $ROB498_DATA/results/c
  python run_part_c.py --iters 2000 --out /tmp/c_smoke        # quick check

Initialisation: COLMAP SfM points of the ScanNet++ DSLR reconstruction, keeping
only points triangulated from >= 2 TRAINING views (so held-out views contribute
nothing to the fit, not even through the SfM init).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)
LAB = ROOT
sys.path[:0] = [str(LAB), str(LAB / "lab1")]
import splatting as C  # noqa: E402
from dataset import load_eval_scene  # noqa: E402
from rob498.config import RunManifest  # noqa: E402
from rob498.io3d import write_ply_points  # noqa: E402

SPP = Path(f"{DATA_ROOT}/scannet_plus_plus/data")


def colmap_points_train_only(scene_id: str, train_names: set[str], min_views: int = 2):
    d = SPP / scene_id / "dslr/colmap"
    id2name = {}
    lines = [l for l in (d / "images.txt").read_text().splitlines() if l and not l.startswith("#")]
    for l in lines[::2]:
        p = l.split()
        id2name[int(p[0])] = Path(p[9]).stem
    pts, cols, n_all = [], [], 0
    for l in (d / "points3D.txt").read_text().splitlines():
        if not l or l.startswith("#"):
            continue
        p = l.split(); n_all += 1
        track = [int(i) for i in p[8::2]]
        if sum(id2name.get(i) in train_names for i in set(track)) >= min_views:
            pts.append([float(v) for v in p[1:4]]); cols.append([int(v) for v in p[4:7]])
    return np.asarray(pts), np.asarray(cols) / 255.0, n_all


def image_metrics(model, scene, names, lp, prefix, out_dir=None, save_n=0):
    from skimage.metrics import structural_similarity
    import torch
    rows = []
    poses = scene.poses(names)
    for i, n in enumerate(names):
        r = C.render_splats(model, poses[i:i + 1], scene.K, scene.width, scene.height)[0]
        gt = scene.image(n)
        with torch.no_grad():
            t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float().cuda() * 2 - 1
            lpv = float(lp(t(r), t(gt)).item())
        rows.append(dict(frame=n, psnr=C.psnr(r, gt),
                         ssim=float(structural_similarity(r, gt, channel_axis=2, data_range=1.0)),
                         lpips=lpv))
        if out_dir is not None and i < save_n:
            from PIL import Image
            Image.fromarray((np.concatenate([gt, r], 1) * 255).astype(np.uint8)).save(
                out_dir / f"{prefix}_{n}_gt_vs_render.jpg", quality=90)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in ("psnr", "ssim", "lpips")}
    return agg, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(LAB / "data/lab1"))
    ap.add_argument("--out", default=f"{DATA_ROOT}/results/c")
    ap.add_argument("--iters", type=int, default=30_000)
    ap.add_argument("--recon-threshold", type=float, default=0.05)
    ap.add_argument("--gt-points", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import lpips
    import torch

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "renders").mkdir(exist_ok=True)
    scene = load_eval_scene(args.data)
    meta = json.loads((scene.root / "cameras.json").read_text())
    sid = meta["source"]["scene"]
    print(f"eval scene {sid}: {len(scene.train)} train / {len(scene.test)} held-out views, "
          f"{scene.width}x{scene.height}", flush=True)

    init_pts, init_cols, n_sfm = colmap_points_train_only(sid, set(scene.train))
    print(f"init: {len(init_pts)} of {n_sfm} COLMAP points (>=2 training views)", flush=True)
    t = time.time()
    imgs = scene.images(scene.train)
    print(f"loaded {len(imgs)} training images in {time.time()-t:.0f}s", flush=True)

    lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
    test_curve = []

    def cb(step, snap):
        if step in (7000, args.iters) or step % 10_000 == 0:
            agg, _ = image_metrics(snap(), scene, scene.test, lp, "x")
            test_curve.append(dict(step=step, **agg))
            print(f"   held-out @ {step}: PSNR {agg['psnr']:.2f} SSIM {agg['ssim']:.3f} LPIPS {agg['lpips']:.3f}",
                  flush=True)
            (out / "test_curve.json").write_text(json.dumps(test_curve, indent=1))

    model = C.fit_splats(imgs, scene.poses(scene.train), scene.K, n_iterations=args.iters,
                         init_points=init_pts, init_colors=init_cols, seed=args.seed,
                         callback=cb, log_every=1000)
    del imgs
    np.savez_compressed(out / "splats.npz", means=model.means, scales=model.scales,
                        rotations=model.rotations, opacities=model.opacities,
                        sh_coeffs=model.sh_coeffs, fit_time_s=model.fit_time_s,
                        peak_gpu_mb=model.peak_gpu_mb)
    (out / "train_log.json").write_text(json.dumps(model.train_log, indent=1))

    # C1: held-out (and, for context, a sample of training) views
    test_agg, test_rows = image_metrics(model, scene, scene.test, lp, "test", out / "renders", save_n=6)
    tr_sample = scene.train[:: max(1, len(scene.train) // 24)]
    train_agg, _ = image_metrics(model, scene, tr_sample, lp, "train")
    print(f"C1 held-out: PSNR {test_agg['psnr']:.2f}  SSIM {test_agg['ssim']:.3f}  LPIPS {test_agg['lpips']:.3f} "
          f"| train-view PSNR {train_agg['psnr']:.2f} | N {model.n_gaussians:,} "
          f"| fit {model.fit_time_s/60:.1f} min | peak {model.peak_gpu_mb:.0f} MB", flush=True)

    # C2 + C3
    gt = scene.gt_points(n=args.gt_points, seed=0)
    surfaces = {}
    surfaces["opacity_threshold"] = C.extract_surface(model, "opacity_threshold", return_info=True)
    surfaces["all_means_unfiltered"] = (model.means.astype(np.float64),
                                        {"method": "every Gaussian mean, no filtering (C2 baseline)"})
    surfaces["rendered_depth"] = C.extract_surface(
        model, "rendered_depth", poses=scene.poses(scene.train), intrinsics=scene.K,
        width=scene.width, height=scene.height, stride=8, voxel_m=0.005, return_info=True)
    c3 = {}
    for name, (pts, info) in surfaces.items():
        rr = C.evaluate_geometry(pts, gt, threshold=args.recon_threshold)
        c3[name] = dict(info=info, n_points=int(len(pts)), **rr.summary())
        err = np.clip(rr.dist_pred_to_gt / (2 * args.recon_threshold), 0, 1)
        col = (np.stack([err, 1 - err, np.zeros_like(err)], 1) * 255).astype(np.uint8)
        write_ply_points(out / f"surface_{name}_err.ply", pts, col)          # green ok -> red bad
        print(f"C3 {name:22s}: {len(pts):>9,} pts  acc {rr.accuracy_mean*100:.1f}/{rr.accuracy_median*100:.1f} cm "
              f"comp {rr.completeness_mean*100:.1f}/{rr.completeness_median*100:.1f} cm  "
              f"P {rr.precision:.3f} R {rr.recall:.3f} F {rr.f_score:.3f}", flush=True)

    summary = dict(
        eval_scene=sid, n_train_views=len(scene.train), n_test_views=len(scene.test),
        resolution=[scene.width, scene.height], iterations=args.iters, seed=args.seed,
        init=dict(source="COLMAP points3D (ScanNet++ DSLR), >=2 training-view observations",
                  n_points=int(len(init_pts)), n_colmap_total=n_sfm),
        C1=dict(heldout=test_agg, heldout_per_view=test_rows, train_view_sample=train_agg,
                n_gaussians=model.n_gaussians, memory_mb=model.memory_mb(),
                fit_time_s=model.fit_time_s, peak_gpu_mb=model.peak_gpu_mb,
                heldout_curve=test_curve, lpips_net="vgg"),
        C3=dict(threshold_m=args.recon_threshold, gt_points=args.gt_points, surfaces=c3),
        software=dict(gsplat=__import__("gsplat").__version__, torch=torch.__version__,
                      gpu=torch.cuda.get_device_name()),
    )
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    man = RunManifest(run_name="part_c_3dgs", seed=args.seed)
    man.add_param("iterations", args.iters); man.add_param("recon_threshold_m", args.recon_threshold)
    man.add_param("eval_scene", sid)
    man.add_result("heldout_psnr", test_agg["psnr"]); man.add_result("n_gaussians", model.n_gaussians)
    man.add_result("f_score_opacity_threshold", c3["opacity_threshold"]["f_score"])
    man.save(out)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
