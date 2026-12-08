"""Lab 1 Part D driver: VGGT on the eval scene's TRAINING images (no poses, no
intrinsics), at several view counts (D1 scaling), Sim(3)-aligned to GT poses (D2),
geometry scored at the lab threshold (D3).

  conda activate rob498-me
  CUDA_VISIBLE_DEVICES=0 python run_part_d.py --out $ROB498_DATA/results/d
"""
from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)
LAB = ROOT
sys.path[:0] = [str(LAB), str(LAB / "lab1")]
import feedforward as D  # noqa: E402
from dataset import load_eval_scene  # noqa: E402
from rob498.config import RunManifest  # noqa: E402
from rob498.io3d import write_ply_points  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(LAB / "data/lab1"))
    ap.add_argument("--out", default=f"{DATA_ROOT}/results/d")
    ap.add_argument("--views", default="4,8,16,32,64,128,229")
    ap.add_argument("--recon-threshold", type=float, default=0.05)
    ap.add_argument("--gt-points", type=int, default=500_000)
    ap.add_argument("--conf-percentile", type=float, default=50)
    args = ap.parse_args()
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    scene = load_eval_scene(args.data)
    sid = json.loads((scene.root / "cameras.json").read_text())["source"]["scene"]
    names = scene.train                                    # held-out views stay held out
    paths = scene.image_paths(names)
    gt = scene.gt_points(n=args.gt_points, seed=0)
    print(f"eval scene {sid}: {len(names)} training images", flush=True)

    D._load_vggt(torch.device("cuda"))                     # load once, outside the timings
    warm = D.run_vggt(paths, 4)                            # CUDA warm-up, not recorded
    del warm

    rows, best = [], None
    for n in [int(v) for v in args.views.split(",")]:
        n = min(n, len(names))
        try:
            res = D.run_vggt(paths, n, conf_percentile=args.conf_percentile)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append(dict(n_views=n, oom=True)); print(f"{n} views: OOM", flush=True)
            continue
        gt_poses = scene.poses([names[i] for i in res.view_ids])
        al = D.align_to_ground_truth(res.poses, gt_poses)
        rr = D.evaluate_geometry(res, gt, threshold=args.recon_threshold, sim3=al["sim3"])
        row = dict(n_views=res.n_views, wall_clock_s=res.wall_clock_s, peak_gpu_mb=res.peak_gpu_mb,
                   n_points=int(len(rr.points_world)), image_size=list(res.image_size),
                   conf_threshold=res.conf_threshold, memory_mb=res.memory_mb(),
                   **{k: v for k, v in al.items() if k not in ("sim3", "n_views")}, **rr.summary())
        rows.append(row)
        print(f"{res.n_views:4d} views: {res.wall_clock_s:6.2f} s  {res.peak_gpu_mb/1024:5.1f} GB | "
              f"ATE {al['ate_rmse_m']*100:.1f} cm  rot {al['mean_rotation_error_deg']:.2f} deg  "
              f"scale {al['scale_factor']:.3f} | acc {rr.accuracy_mean*100:.1f} cm comp "
              f"{rr.completeness_mean*100:.1f} cm F {rr.f_score:.3f}", flush=True)
        np.savez_compressed(out / f"vggt_{res.n_views:03d}views.npz", points_model=res.points,
                            confidence=res.confidence, poses_model=res.poses,
                            intrinsics=res.intrinsics, view_ids=np.asarray(res.view_ids),
                            sim3=al["sim3"], points_world=rr.points_world.astype(np.float32),
                            dist_pred_to_gt=rr.dist_pred_to_gt.astype(np.float32))
        best = (res, al, rr)                               # largest view count that fit
        (out / "scaling.json").write_text(json.dumps(rows, indent=2, default=float))
        torch.cuda.empty_cache()

    ok = [r for r in rows if not r.get("oom")]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    v = [r["n_views"] for r in ok]
    ax[0].plot(v, [r["wall_clock_s"] for r in ok], "o-"); ax[0].set_ylabel("wall-clock (s)")
    ax[1].plot(v, [r["peak_gpu_mb"] / 1024 for r in ok], "o-"); ax[1].set_ylabel("peak GPU memory (GB)")
    for a in ax:
        a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlabel("input views")
        a.grid(alpha=.3)
    fig.suptitle(f"VGGT-1B scaling ({torch.cuda.get_device_name()})"); fig.tight_layout()
    fig.savefig(out / "d1_scaling.png", dpi=150)

    res, al, rr = best
    err = np.clip(rr.dist_pred_to_gt / (2 * args.recon_threshold), 0, 1)
    col = (np.stack([err, 1 - err, np.zeros_like(err)], 1) * 255).astype(np.uint8)
    write_ply_points(out / f"vggt_{res.n_views:03d}views_err.ply", rr.points_world, col)
    worst = rr.dist_pred_to_gt >= np.quantile(rr.dist_pred_to_gt, 0.9)
    write_ply_points(out / f"vggt_{res.n_views:03d}views_worst_decile.ply", rr.points_world[worst])
    summary = dict(eval_scene=sid, threshold_m=args.recon_threshold, gt_points=args.gt_points,
                   conf_percentile=args.conf_percentile, main_n_views=res.n_views,
                   main=[r for r in ok if r["n_views"] == res.n_views][0], scaling=rows,
                   software=dict(vggt_commit="a288dd0f14786c93483e45524328726ab7b1b4ce",
                                 torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                                 precision="bf16 autocast"))
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    man = RunManifest(run_name="part_d_vggt", seed=0)
    man.add_param("views", args.views); man.add_param("recon_threshold_m", args.recon_threshold)
    man.add_param("eval_scene", sid)
    for k in ("ate_rmse_m", "scale_factor", "f_score", "wall_clock_s", "peak_gpu_mb"):
        man.add_result(k, summary["main"][k])
    man.save(out)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
