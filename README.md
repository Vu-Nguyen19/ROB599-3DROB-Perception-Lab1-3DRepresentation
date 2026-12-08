# ROB 498/599 Lab 1: Reconstruction Fidelity vs. Collision Checking

Code for the Lab 1 report (`report/main.pdf`): semantic segmentation (Part B), 3D
Gaussian Splatting (Part C), feed-forward reconstruction with VGGT (Part D), and a
collision-checking comparison of all of them against a TSDF baseline (Part E).
The course's original starter README is in [`docs/COURSE_README.md`](docs/COURSE_README.md).

Every number in the report was produced by the commands below; the exact config,
seed and metrics of each run are recorded in [`runs/`](runs/). They were run with
seed 0 on one NVIDIA RTX PRO 6000 Blackwell (96 GB), with the environment in
[`env/`](env/).

## Layout

| Path | What it is |
|---|---|
| `lab1/segmentation.py`, `splatting.py`, `feedforward.py`, `downstream.py` | my implementations of the graded stubs (B1–E3) |
| `lab1/run_lab1.py` | course driver; `_run_part` fills the summary table from cached results |
| `rob498/` | course-provided shared package (unchanged) |
| `experiments/` | the scripts that ran every experiment, figure and table (below) |
| `third_party/minkunet_me05.py` | MinkUNet34C for MinkowskiEngine 0.5 (from NVIDIA's examples, MIT) |
| `env/` | conda environment, MinkowskiEngine build script and source patch |
| `runs/` | exact config (`manifest.json`), seed, metrics and logs of every reported run ([`runs/README.md`](runs/README.md)) |
| `report/` | LaTeX source of the report (AAAI-27 template), its figures and generated tables |

## 1. Environment

The course pins torch 2.5.1, which does not run on Blackwell (sm_120) GPUs. I use
torch 2.7.1 + CUDA 12.8 and a patched MinkowskiEngine:

```bash
conda env create -f env/rob498-me.yml
conda activate rob498-me
pip install -e .

# MinkowskiEngine 0.5.4 (commit 02fc608) + my sm_120 / CUDA 12.8 patch
git clone https://github.com/NVIDIA/MinkowskiEngine.git third_party/MinkowskiEngine
git -C third_party/MinkowskiEngine checkout 02fc608
git -C third_party/MinkowskiEngine apply ../../env/minkowski_engine_sm120.patch
bash env/build_me.sh                      # ARCH="8.0;8.6" bash env/build_me.sh for A100/A40

# VGGT at the course-pinned commit (its requirements pin an older torch, hence --no-deps)
git clone https://github.com/facebookresearch/vggt.git third_party/vggt
git -C third_party/vggt checkout a288dd0
pip install --no-deps -e third_party/vggt

python scripts/check_env.py --gpu
make test                                 # 53 tests
```

VGGT-1B weights download from Hugging Face (`facebook/VGGT-1B`) on first use, or set
`VGGT_WEIGHTS=/path/to/model.pt`. gsplat compiles its CUDA kernels on first use.

## 2. Data

All scripts read data from `$ROB498_DATA`, which defaults to `data/lab1/` (a symlink
to a data disk works). ScanNet++ cannot be redistributed: accept its terms at
<https://kaldir.vc.in.tum.de/scannetpp/> and download it yourself. Expected layout:

```
$ROB498_DATA/
  segmentation/{train,val}/*.npz, classes.txt   # course segmentation split (856 / 50 scenes)
  scannet_plus_plus/
    metadata/semantic_benchmark/{map_benchmark.csv, top100.txt}
    data/<scene>/scans/mesh_aligned_0.05.ply    # for the RGB experiment (190 scenes) and the eval scene
    data/39f36da05b/dslr/...                    # resized_undistorted_images/masks, nerfstudio/, colmap/
  weights/minkowski/csc_scannet_semseg_scene100_Res16UNet34C.pth   # optional, zero-shot only
  eval_scene/                                   # built in step 3
  segmentation_rgb/                             # built in step 3
  results/{b,c,d,e}/                            # written by the experiments
```

The CSC checkpoint is from the
[ContrastiveSceneContexts](https://github.com/facebookresearch/ContrastiveSceneContexts)
model zoo. It is loaded with `torch.load(..., weights_only=True)`.

## 3. Data preparation

Two problems with the course data had to be worked around. Both are described in the report.

```bash
# The evaluation-scene archive for Parts C–E was not released: build it from ScanNet++
# 39f36da05b (DSLR images and poses through dataset.cameras_from_nerfstudio, depth
# rendered from the GT mesh because the DSLR has no depth sensor).
python experiments/build_eval_scene.py --scene 39f36da05b
python scripts/check_data.py                       # should report the data as OK

# The course split's `color` field is the semantic label colour map (a label leak).
# Real RGB exists for 190 training scenes; build a 159/30 split of them.
python experiments/build_seg_rgb.py
```

## 4. Experiments (report sections in brackets)

```bash
# Part B: MinkUNet34C from scratch, height feature, 30 epochs (B1, B2) ~2.0 / 0.8 / 0.6 h
python experiments/run_part_b.py --voxel 0.02 --features height --epochs 30 --out $ROB498_DATA/results/b/all_geo_2cm
python experiments/run_part_b.py --voxel 0.05 --features height --epochs 30 --out $ROB498_DATA/results/b/all_geo_5cm
python experiments/run_part_b.py --voxel 0.10 --features height --epochs 30 --out $ROB498_DATA/results/b/all_geo_10cm
# RGB vs. height on the 190 scenes with real colour (B1), 100 epochs each, ~1.6 h
python experiments/run_part_b.py --seg-dir segmentation_rgb --features rgb    --epochs 100 --out $ROB498_DATA/results/b/rgb190_rgb_2cm
python experiments/run_part_b.py --seg-dir segmentation_rgb --features height --epochs 100 --out $ROB498_DATA/results/b/rgb190_geo_2cm
# Zero-shot released CSC weights (B1)
python experiments/b1_zeroshot_minkunet.py

# Part C: 3DGS, 30k iterations, held-out metrics, surface extraction, geometry (C1–C3) ~12 min
python experiments/run_part_c.py

# Part D: VGGT at 4–229 views, Sim(3) alignment, geometry (D1–D3) a few minutes
python experiments/run_part_d.py

# Part E: occupancy for every representation, both tasks, ranking flips (E1–E3) ~5 min
python experiments/run_part_e.py --b-run all_geo_2cm --vggt vggt_229views.npz
python experiments/run_part_e.py --b-run all_geo_2cm --vggt vggt_128views.npz --out $ROB498_DATA/results/e_vggt128

# Analyses used in the report (run after Part E)
python experiments/b3_task_classes.py      # B3: classes that decide the collisions
python experiments/c2_anisotropy_diag.py   # C2/E3: where Gaussians sit, occupancy variants
python experiments/d3_failure_classes.py   # D3: GT classes and view coverage of the worst VGGT points
```

Fixed settings shared across methods, as the lab requires:
- reconstruction threshold 0.05 m (C3 and D3);
- robot radius 0.15 m (all Part E maps and the ground truth);
- 2000 test configurations from `downstream.sample_task_configurations` with seed 0.

## 5. Summary table, figures, report

```bash
python lab1/run_lab1.py --data data/lab1 --out results/   # results/tables.md + CSV + manifest.json
make check-submission

python experiments/plot_b_training.py      # B1 training curves
python experiments/plot_b_classes.py       # B1 per-class IoU, B2 mIoU/latency vs. voxel size
python experiments/make_cd_figures.py      # C/D qualitative figures
python experiments/make_report_figures.py  # B segmentation and E occupancy-slice figures
python experiments/make_report_tables.py   # every LaTeX table and number macro in report/tables/
# copy the figures from $ROB498_DATA/results/figures/ (and results/d/d1_scaling.png) into report/figures/
cd report && latexmk -pdf main.tex
```

`make_report_tables.py` writes every number that appears in the report's tables
straight from the result JSON files. The exceptions are the zero-shot CSC numbers,
whose JSON was not kept; they are copied from the run log and marked in the script.

## Deviations from the course setup (also stated in the report)

- **Software:** torch 2.7.1 / CUDA 12.8 and MinkowskiEngine 0.5.4 patched for sm_120, instead of the pinned torch 2.5.1.
- **Eval scene:** built by me. Its depth is rendered from the GT mesh, which flatters the TSDF and segmentation maps in Part E.
- **Segmentation colour:** the main Part B models use height only, because of the label-colour leak.
- **Released weights:** the CSC weights give near-constant output under MinkowskiEngine 0.5.4, so no fine-tuned-from-weights model is reported.
- **Training length:** the Part B models were trained for a fixed 30 epochs and had not converged.
