# Run records

The exact configuration, seed and outputs of every run reported in `report/main.pdf`,
copied from `$ROB498_DATA/results/`. Large outputs (checkpoints, splats, point clouds,
VGGT predictions) are not included. Every run used seed 0.

Each run folder has:
- `manifest.json`: the full set of parameters, seed, software versions and GPU;
- `metrics.json`: the numbers the report's tables are generated from;
- `log.json` / `run.log` / `*.log`: per-epoch or per-step logs.

| Run | Command (see the top-level README) | Key config | Report |
|---|---|---|---|
| `b/all_geo_2cm` | `run_part_b.py --voxel 0.02 --features height --epochs 30` | MinkUNet34C from scratch, batch 4, 855 train / 50 val scenes | B1, B3, E (segmentation map) |
| `b/all_geo_5cm`, `b/all_geo_10cm` | same with `--voxel 0.05` / `0.10` | as above | B2 |
| `b/rgb190_rgb_2cm`, `b/rgb190_geo_2cm` | `run_part_b.py --seg-dir segmentation_rgb --features rgb\|height --epochs 100` | 159 / 30 scenes with real RGB | B1 (RGB vs. height) |
| `b/b3_task_classes.json` | `b3_task_classes.py` | Open3D seed 0 | B3 |
| `b/seg_qual_scenes.json` | `make_report_figures.py` | scenes used in Figure (segmentation) | B |
| `c/` | `run_part_c.py` | 30k iterations, threshold 0.05 m | C1–C3 |
| `c/anisotropy_diag.json` | `c2_anisotropy_diag.py` | | C2, E3 |
| `d/` | `run_part_d.py` | 4, 8, 16, 32, 64, 128, 229 views, threshold 0.05 m | D1–D3 |
| `d/d3_failure_classes.json` | `d3_failure_classes.py` | worst 10% of VGGT-229 points by GT class | D3 |
| `e/` | `run_part_e.py --b-run all_geo_2cm --vggt vggt_229views.npz` | r = 0.15 m, 2000 configs (seed 0), TSDF voxel 0.04 m | E1–E4, summary table |
| `e_vggt128/` | same with `--vggt vggt_128views.npz` | as above | E3 (128-view check) |

`python lab1/run_lab1.py --data runs --out runs` rebuilds the summary table
(`runs/tables.md`) from these files alone, without the dataset.
