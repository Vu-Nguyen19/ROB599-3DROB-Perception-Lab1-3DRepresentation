"""Lab 1 Part E driver: occupancy queries on every representation, evaluated by the
PROVIDED harness on the PROVIDED task configurations.

  conda activate rob498-me
  python run_part_e.py --b-run all_geo_2cm --out $ROB498_DATA/results/e

Two task definitions (E1), both labelled by label_ground_truth_occupancy with the
SAME robot radius:
  any_surface   a spherical robot (free-flying / arm end-effector) of radius r is in
                collision if it touches ANY scanned surface.
  ground_robot  a robot that rolls on the floor: the floor is traversable, so GT is
                distance to the mesh with its floor faces removed, and the segmented
                cloud drops points predicted as floor. TSDF / 3DGS / VGGT have no
                semantics, so they cannot drop the floor -- that is part of the finding.
Inputs: B = segmentation model run on the eval scene's sensor cloud (training-view
depth); C = results/c/splats.npz with the C2 keep rule; D = results/d/vggt_229views.npz
with its Sim(3); TSDF = training-view depth.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)
LAB = ROOT
sys.path[:0] = [str(LAB), str(LAB / "lab1")]
import downstream as E  # noqa: E402
import segmentation as S  # noqa: E402
import splatting as C  # noqa: E402
from dataset import load_eval_scene, load_seg_scene  # noqa: E402
from rob498.config import RunManifest  # noqa: E402
from rob498.metrics import accuracy_completeness  # noqa: E402

DATA = DATA_ROOT
RES = DATA / "results"
FLOOR = 2                                   # index of "floor" in top100.txt


def segment_cloud(points, run_dir: Path):
    """Run a Part B checkpoint on an arbitrary point cloud -> per-point class."""
    import torch
    m = json.loads((run_dir / "metrics.json").read_text()) if (run_dir / "metrics.json").exists() else {}
    manifest = json.loads((run_dir / "manifest.json").read_text()) if (run_dir / "manifest.json").exists() else {}
    voxel = m.get("voxel_size_m") or manifest.get("params", {}).get("voxel")
    feats_mode = m.get("features") or manifest.get("params", {}).get("features", "height")
    if voxel is None:                                      # run still training: read log.json
        voxel = json.loads((run_dir / "log.json").read_text())["voxel_size_m"]
    model = S.build_model("minkowski", S.NUM_TOP_CLASSES, in_channels=S.FEATURE_CHANNELS[feats_mode])
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    model = model.cuda().eval()
    coords, inverse = S.voxelize(points.astype(np.float32), voxel)
    feats = S._features(feats_mode, coords, None, voxel)
    if feats is None:
        raise ValueError("an RGB model needs colours; use a geometry-only run here")
    ME = S._me()
    with torch.no_grad():
        x = S._sparse_input(ME.utils.batched_coordinates([torch.from_numpy(coords.astype(np.int32))]),
                            torch.from_numpy(feats), torch.device("cuda"))
        pred = model(x).F.argmax(1).cpu().numpy()
    return pred[inverse], dict(voxel_m=voxel, features=feats_mode, run=run_dir.name)



def vggt_f_score(npz_name):
    """D3 F-score of the VGGT run Part E actually uses (matched by view count)."""
    import re
    n = int(re.search(r"(\d+)views", npz_name).group(1))
    rows = [r for r in json.loads((RES / "d/scaling.json").read_text()) if r["n_views"] == n]
    assert len(rows) == 1, f"no unique D scaling row for {n} views"
    return rows[0]["f_score"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(LAB / "data/lab1"))
    ap.add_argument("--out", default=str(RES / "e"))
    ap.add_argument("--robot-radius", type=float, default=0.15)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--b-run", default="all_geo_2cm")
    ap.add_argument("--vggt", default="vggt_229views.npz")
    ap.add_argument("--tsdf-voxel", type=float, default=0.04)
    ap.add_argument("--recon-threshold", type=float, default=0.05)
    args = ap.parse_args()
    r = args.robot_radius
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    scene = load_eval_scene(args.data)
    sid = json.loads((scene.root / "cameras.json").read_text())["source"]["scene"]
    V, F = scene.gt_mesh()

    # ---- E1: configurations + GT for both task definitions
    t = time.time()
    X = E.sample_task_configurations(scene, n=args.n, seed=args.seed, robot_radius_m=r)
    print(f"{len(X)} task configurations (seed {args.seed}, r {r} m) in {time.time()-t:.0f}s", flush=True)
    raw = load_seg_scene(DATA / "segmentation/train" / f"{sid}.npz")      # same vertices as mesh.ply
    assert len(raw.segment) == len(V) and np.allclose(raw.coord, V, atol=1e-4)
    bench = DATA / "scannet_plus_plus/metadata/semantic_benchmark"
    classes = [l.strip() for l in (DATA / "segmentation/classes.txt").read_text().splitlines() if l.strip()]
    lut, names = S.benchmark_label_map(classes, bench / "map_benchmark.csv", bench / "top100.txt")
    assert names[FLOOR] == "floor"
    vlab = S.remap_top_classes(raw.segment, label_map=lut)
    floor_face = (vlab[F] == FLOOR).all(1)
    gt = {"any_surface": E.label_ground_truth_occupancy(X, V, F, r),
          "ground_robot": E.label_ground_truth_occupancy(X, V, F[~floor_face], r)}
    for k, g in gt.items():
        print(f"GT {k}: {g.mean()*100:.1f}% of configurations in collision", flush=True)

    # ---- representations
    reps, build = {}, {}
    t = time.time()
    tsdf = E.TSDFOccupancy(scene.depths(scene.train), scene.poses(scene.train),
                           scene.depth_intrinsics(), voxel_size_m=args.tsdf_voxel,
                           robot_radius_m=r, keep_surface=True)
    build["tsdf"] = time.time() - t
    reps["tsdf"] = tsdf
    t = time.time()
    q = E.TSDFOccupancy(scene.depths(scene.train), scene.poses(scene.train), scene.depth_intrinsics(),
                        voxel_size_m=args.tsdf_voxel, robot_radius_m=r, distance="esdf")
    q.name = "tsdf_esdf"; build[q.name] = time.time() - t; reps[q.name] = q

    z = np.load(RES / "c/splats.npz")
    model = C.SplatModel(means=z["means"], scales=z["scales"], rotations=z["rotations"],
                         opacities=z["opacities"], sh_coeffs=z["sh_coeffs"])
    keep = C._anisotropy_masks(model, 0.5, 10.0, 0.02, None)["keep"]
    t = time.time(); reps["3dgs"] = E.SplatOccupancy(model, r, keep=keep); build["3dgs"] = time.time() - t
    t = time.time(); q = E.SplatOccupancy(model, r); q.name = "3dgs_unfiltered"; build[q.name] = time.time() - t
    reps[q.name] = q
    splat_mem_params = model.memory_mb()
    del model, z

    d = np.load(RES / "d" / args.vggt)
    t = time.time()
    reps["vggt"] = E.FeedForwardOccupancy(SimpleNamespace(points=d["points_model"]), d["sim3"], r)
    build["vggt"] = time.time() - t

    sensor_pts, _ = scene.fused_points(scene.train, stride=2, voxel=0.01)
    labels, seg_info = segment_cloud(sensor_pts, RES / "b" / args.b_run)
    # GT label of each sensor point (nearest mesh vertex) for a B3-style check on this scene
    from scipy.spatial import cKDTree
    _, nn = cKDTree(V).query(sensor_pts, workers=-1)
    gt_lab = vlab[nn]
    ok = gt_lab >= 0
    seg_info.update(scene_point_acc=float((labels[ok] == gt_lab[ok]).mean()),
                    floor_iou=float(((labels == FLOOR) & (gt_lab == FLOOR)).sum()
                                    / max(((labels == FLOOR) | (gt_lab == FLOOR))[ok].sum(), 1)),
                    n_sensor_points=int(len(sensor_pts)))
    print(f"segmented {len(sensor_pts):,} sensor points with {seg_info['run']}: point acc "
          f"{seg_info['scene_point_acc']:.3f}, floor IoU {seg_info['floor_iou']:.3f}", flush=True)
    all_cls = list(range(S.NUM_TOP_CLASSES))
    t = time.time()
    seg_any = E.SegmentationOccupancy(sensor_pts, labels, all_cls, r)
    build["segmentation"] = time.time() - t
    seg_nofloor = E.SegmentationOccupancy(sensor_pts, labels, [c for c in all_cls if c != FLOOR], r)
    seg_oracle = E.SegmentationOccupancy(sensor_pts, gt_lab, [c for c in all_cls if c != FLOOR], r)
    seg_oracle.name = "segmentation_gt_labels"

    # ---- E2: the provided harness, unchanged, per task
    results = {}
    for task, g in gt.items():
        qs = [reps["tsdf"], reps["tsdf_esdf"], reps["3dgs"], reps["3dgs_unfiltered"], reps["vggt"],
              seg_any if task == "any_surface" else seg_nofloor]
        if task == "ground_robot":
            qs.append(seg_oracle)
        results[task] = E.evaluate_representations(qs, X, g)
        print(f"\n== {task}  (r = {r} m, {g.sum()} of {len(g)} in collision)")
        print(f"{'rep':24s} {'FNR':>6s} {'FPR':>6s} {'prec':>6s} {'recall':>6s} {'ms/q':>8s} {'MB':>8s}")
        for k, v in results[task].items():
            print(f"{k:24s} {v['false_negative_rate']:6.3f} {v['false_positive_rate']:6.3f} "
                  f"{v['precision']:6.3f} {v['recall']:6.3f} {v['query_latency_ms']:8.4f} {v['memory_mb']:8.1f}")
        np.savez_compressed(out / f"pred_{task}.npz", X=X, gt=g,
                            **{k: q.is_occupied(X) for k, q in zip(results[task], qs)})

    # ---- E3: fidelity (geometry F-score at the shared threshold) vs task
    gt_pts = scene.gt_points(n=500_000, seed=0)
    c3 = json.loads((RES / "c/metrics.json").read_text())["C3"]["surfaces"]
    f_tsdf = accuracy_completeness(tsdf.surface_points, gt_pts, args.recon_threshold).f_score
    fid = {"tsdf": f_tsdf, "tsdf_esdf": f_tsdf,
           "3dgs": c3["opacity_threshold"]["f_score"],
           "3dgs_unfiltered": c3["all_means_unfiltered"]["f_score"],
           "vggt": vggt_f_score(args.vggt),
           "segmentation": accuracy_completeness(sensor_pts, gt_pts, args.recon_threshold).f_score}
    psnr = {"3dgs": json.loads((RES / "c/metrics.json").read_text())["C1"]["heldout"]["psnr"]}
    flips = {}
    for task, rs in results.items():
        recall = {k.replace("_gt_labels", ""): v["recall"] for k, v in rs.items() if k != "segmentation_gt_labels"}
        flips[task] = E.find_ranking_flip(fid, recall)
        print(f"{task}: fidelity-vs-recall flips (a beats b on F-score, loses on 1-FNR): {flips[task]}")

    summary = dict(eval_scene=sid, robot_radius_m=r, n=len(X), seed=args.seed,
                   timing_repeats=3, query_threads=1,
                   gt_collision_frac={k: float(g.mean()) for k, g in gt.items()},
                   tasks=results, fidelity_f_score=fid, fidelity_psnr=psnr, flips=flips,
                   build_s=build, segmentation=seg_info, splat_param_mb=splat_mem_params,
                   tsdf=dict(voxel_m=args.tsdf_voxel, trunc_m=tsdf.trunc,
                             unobserved_occupied=tsdf.unobserved_occupied),
                   depth_note="eval-scene depth is RENDERED from the GT mesh (DSLR has no depth "
                              "sensor), so TSDF and the segmentation cloud see near-GT geometry")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    man = RunManifest(run_name="part_e_occupancy", seed=args.seed)
    for k in ("robot_radius", "n", "b_run", "vggt", "tsdf_voxel", "recon_threshold"):
        man.add_param(k, getattr(args, k))
    for k, v in results["any_surface"].items():
        man.add_result(f"fnr_any_{k}", v["false_negative_rate"])
    man.save(out)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
