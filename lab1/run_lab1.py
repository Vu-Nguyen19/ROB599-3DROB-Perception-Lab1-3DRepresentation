#!/usr/bin/env python3
"""Lab 1 driver.

    python lab1/run_lab1.py --data data/lab1 --out results/ --part all

`--data` is the directory fetch_data.py unpacked; lab1/dataset.py documents its
layout and loads it.

Produces results/tables.md containing the representation-comparison table that
the handout calls "the centre of the report", plus manifest.json.

Part E needs B, C, and D to have run -- it compares them. Run the earlier parts
first and cache their outputs to --out.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rob498 import report                          # noqa: E402
from rob498.config import RunManifest              # noqa: E402

PARTS = ["b", "c", "d", "e"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--part", choices=[*PARTS, "all"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recon-threshold", type=float, default=0.05,
                    help="One threshold for C3 and D3, so the splat and "
                         "feed-forward numbers are comparable.")
    ap.add_argument("--robot-radius", type=float, default=0.15,
                    help="Part E: radius (m) of the spherical "
                         "robot, the same for every representation and the GT.")
    args = ap.parse_args()

    if not args.data.exists():
        print(f"error: {args.data} does not exist. Run fetch_data.py. Note the "
              f"ScanNet++ subset needs you to have accepted the dataset terms, "
              f"which takes time to approve.", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = RunManifest(run_name="lab1", seed=args.seed)
    manifest.add_param("recon_threshold_m", args.recon_threshold)
    manifest.add_param("robot_radius_m", args.robot_radius)

    table = report.lab1_summary_table()
    parts = PARTS if args.part == "all" else [args.part]
    completed, failed = [], []

    for part in parts:
        print(f"\n=== Part {part.upper()} " + "=" * 50)
        try:
            _run_part(part, args, manifest, table)
            completed.append(part)
        except NotImplementedError as e:
            print(f"  not implemented: {e}")
            failed.append(part)
        except Exception:
            print("  FAILED with an exception:")
            traceback.print_exc()
            failed.append(part)

    manifest.save(args.out)
    table.conditions = manifest.conditions_line()
    report.write_report_bundle(args.out, [table])
    print("\n" + "=" * 62)
    print(f"completed: {completed or 'none'}   outstanding: {failed or 'none'}")
    print("\nReminder: three pipelines and a PSNR table is the failure mode this "
          "lab is built around. Part E is 40 points and it asks a different "
          "question than Parts B-D do.")
    return 0


def _run_part(part, args, manifest, table) -> None:
    """Fill one part's row(s) of the summary table from that part's CACHED outputs.

    The heavy runs (training, splat fitting, VGGT, the Part E harness) are done by
    the per-part drivers in ../experiments/ (run_part_b.py, run_part_c.py,
    run_part_d.py, run_part_e.py), which call this package's implementations and
    write their outputs under <cache>/{b,c,d,e}/. This function only reads them, so
    the table can be rebuilt in seconds. <cache> is `--out` if it holds the part's
    folder, else `--data`/results (our data directory keeps them there).

    Table rows, in lab1_summary_table() order: segmentation (B), 3DGS (C), VGGT (D),
    TSDF baseline (E2). Columns: fidelity (named in the cell, since the metrics differ),
    occupancy-query memory (MB, measured), build time (s), query latency (ms, provided
    harness), task metric = ground-robot false-positive rate, task FN rate =
    ground-robot false-negative rate. B/C/D rows get their fidelity and build time
    from their part; Part E fills memory, latency and the task columns of every row.
    """
    import json

    def cache(p):
        for root in (args.out, args.data / "results"):
            if (root / p).exists():
                return root / p
        raise FileNotFoundError(f"no cached Part {p.upper()} outputs in {args.out} or "
                                f"{args.data / 'results'}; run experiments/run_part_{p}.py first")

    def load(p, name):
        return json.loads((cache(p) / name).read_text())

    rows = {k: i for i, k in enumerate(["b", "c", "d", "tsdf"])}
    col = {c: i for i, c in enumerate(table.columns)}

    def put(key, column, value):
        table.rows[rows[key]][col[column]] = value

    if part == "b":
        import segmentation  # noqa: F401  (implementation used by run_part_b.py)
        b_run = "all_geo_2cm"
        m = load("b", f"{b_run}/metrics.json")
        put("b", "fidelity", f"val mIoU {m['miou']:.3f} (top-100, {m['n_val_scenes']} scenes, "
                             f"{m['voxel_size_m'] * 100:.0f} cm)")
        put("b", "build time (s)", round(m["latency_ms_mean"] / 1000, 3))   # inference per scene
        manifest.add_param("b_run", b_run)
        manifest.add_result("b_miou", m["miou"])
        manifest.add_result("b_from_pretrained", m["from_pretrained"])
        manifest.add_result("b_train_epochs", m["epochs_run"])
        print(f"  B: {b_run}, mIoU {m['miou']:.3f}, acc {m['pixel_acc']:.3f}, "
              f"{m['latency_ms_mean']:.0f} ms/scene, peak {m['peak_memory_mb']:.0f} MB")
        return
    if part == "c":
        import splatting  # noqa: F401
        m = load("c", "metrics.json")
        thr = m["C3"]["threshold_m"]
        if abs(thr - args.recon_threshold) > 1e-9:
            raise ValueError(f"cached C3 used threshold {thr}, not --recon-threshold {args.recon_threshold}")
        s = m["C3"]["surfaces"]["opacity_threshold"]
        put("c", "fidelity", f"F {s['f_score']:.3f} @ {thr * 100:.0f} cm; held-out PSNR "
                             f"{m['C1']['heldout']['psnr']:.2f} dB")
        put("c", "build time (s)", round(m["C1"]["fit_time_s"], 1))
        manifest.add_result("c_f_score", s["f_score"])
        manifest.add_result("c_heldout_psnr", m["C1"]["heldout"]["psnr"])
        print(f"  C: PSNR {m['C1']['heldout']['psnr']:.2f} dB, F {s['f_score']:.3f}, "
              f"{m['C1']['n_gaussians']:,} Gaussians, fit {m['C1']['fit_time_s'] / 60:.1f} min")
        return
    if part == "d":
        import feedforward  # noqa: F401
        m = load("d", "metrics.json")
        if abs(m["threshold_m"] - args.recon_threshold) > 1e-9:
            raise ValueError(f"cached D3 used threshold {m['threshold_m']}, not {args.recon_threshold}")
        r = m["main"]
        put("d", "fidelity", f"F {r['f_score']:.3f} @ {m['threshold_m'] * 100:.0f} cm "
                             f"({r['n_views']} views; ATE {r['ate_rmse_m'] * 100:.1f} cm, scale {r['scale_factor']:.2f})")
        put("d", "build time (s)", round(r["wall_clock_s"], 1))
        manifest.add_result("d_f_score", r["f_score"])
        manifest.add_result("d_n_views", r["n_views"])
        print(f"  D: {r['n_views']} views, F {r['f_score']:.3f}, ATE {r['ate_rmse_m'] * 100:.1f} cm, "
              f"scale {r['scale_factor']:.2f}, {r['wall_clock_s']:.1f} s")
        return
    if part == "e":
        import downstream  # noqa: F401
        m = load("e", "metrics.json")
        if abs(m["robot_radius_m"] - args.robot_radius) > 1e-9:
            raise ValueError(f"cached Part E used r={m['robot_radius_m']}, not --robot-radius {args.robot_radius}")
        task = m["tasks"]["ground_robot"]
        for key, rep in [("b", "segmentation"), ("c", "3dgs"), ("d", "vggt"), ("tsdf", "tsdf_esdf")]:
            q = task[rep]
            put(key, "memory (MB)", round(q["memory_mb"], 1))
            put(key, "query latency (ms)", q["query_latency_ms"])
            put(key, "task metric", round(q["false_positive_rate"], 4))
            put(key, "task FN rate", round(q["false_negative_rate"], 4))
        put("tsdf", "fidelity", f"F {m['fidelity_f_score']['tsdf_esdf']:.3f} @ {args.recon_threshold * 100:.0f} cm")
        put("tsdf", "build time (s)", round(m["build_s"]["tsdf_esdf"], 1))
        manifest.add_param("e_task", "ground_robot")
        manifest.add_param("e_configurations", m["n"])
        manifest.add_result("e_flips_ground_robot", m["flips"]["ground_robot"])
        table.notes = (
            "Fidelity metric per row: B val mIoU; C/D/TSDF geometric F-score at the shared "
            "reconstruction threshold (C also held-out PSNR). Task: ground robot (floor traversable), "
            f"sphere r = {m['robot_radius_m']} m, {m['n']} configurations from sample_task_configurations "
            f"(seed {m['seed']}) on eval scene {m['eval_scene']}. Task metric = false-positive rate; "
            "memory = the occupancy query's measured size; query latency from the provided time_queries. "
            "Build time: B inference per scene (training 2.0 h offline), C splat fit, D VGGT inference, "
            "TSDF fusion. TSDF row uses the ESDF distance (projective-distance FNR "
            f"{m['tasks']['ground_robot']['tsdf']['false_negative_rate']:.3f}). Depth is rendered from the GT mesh.")
        print(f"  E: ground robot, flips {m['flips']['ground_robot']}")
        return


if __name__ == "__main__":
    raise SystemExit(main())
