"""Lab 1 Part B driver: train/fine-tune MinkUNet34C at one voxel size, evaluate, save.

  conda activate rob498-me
  CUDA_VISIBLE_DEVICES=1 python run_part_b.py --voxel 0.02 --init csc --epochs 30 \
      --out $ROB498_DATA/results/b/v2cm_csc

  # quick smoke test
  python run_part_b.py --voxel 0.05 --init scratch --epochs 2 --limit-train 8 --limit-val 4 --out /tmp/smoke

  # evaluate only (from a saved checkpoint)
  python run_part_b.py --voxel 0.02 --eval-only --ckpt .../best.pt --out ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import os

import numpy as np

# less fragmentation in the caching allocator (MinkowskiEngine also allocates outside it)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)
LAB = ROOT
sys.path[:0] = [str(LAB), str(LAB / "lab1")]
import segmentation as S  # noqa: E402
from dataset import load_seg_scene  # noqa: E402
from rob498.config import RunManifest  # noqa: E402

CSC = f"{DATA_ROOT}/weights/minkowski/csc_scannet_semseg_scene100_Res16UNet34C.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=f"{DATA_ROOT}")
    ap.add_argument("--seg-dir", default="segmentation",
                    help="under --data: 'segmentation' (course split, 856/50, colour = label "
                         "colormap) or 'segmentation_rgb' (190 scenes with real RGB, 159/30)")
    ap.add_argument("--exclude", default="39f36da05b",
                    help="scenes never trained on (the Lab 1 eval scene used by Parts C-E)")
    ap.add_argument("--allow-label-colour", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--init", choices=["csc", "scratch"], default="scratch")
    ap.add_argument("--variant", default="MinkUNet34C")
    ap.add_argument("--features", choices=["ones", "height", "rgb"], default="height",
                    help="input features; 'rgb' reads the data's colour field, which in the "
                         "course split is the semantic label colormap (label leak)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--batch-voxel-budget", type=int, default=2_400_000,
                    help="crop a training batch to at most this many voxels (0 = off)")
    ap.add_argument("--lr", type=float, default=None, help="default 0.1 scratch / 0.02 csc")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    nc = S.NUM_TOP_CLASSES
    data = Path(args.data)
    seg_root = data / args.seg_dir
    raw_names = [l.strip() for l in (seg_root / "classes.txt").read_text().splitlines() if l.strip()]
    bench = data / "scannet_plus_plus/metadata/semantic_benchmark"
    lut, names = S.benchmark_label_map(raw_names, bench / "map_benchmark.csv", bench / "top100.txt")
    if args.features == "rgb" and args.seg_dir == "segmentation" and not args.allow_label_colour:
        sys.exit("the course split's colour field is the label colormap; use --seg-dir segmentation_rgb")
    excl = set(args.exclude.split(",")) if args.exclude else set()

    def load_split(split):
        files = sorted((seg_root / split).glob("*.npz"))
        return [load_seg_scene(f) for f in files if f.stem not in excl]

    t = time.time()
    val = load_split("val")
    if args.limit_val:
        val = val[: args.limit_val]
    val_loader = S.make_loader(val, args.voxel, train=False, num_workers=args.workers,
                               seed=args.seed, features=args.features, label_map=lut)
    in_ch = S.FEATURE_CHANNELS[args.features]
    if args.init == "csc" and in_ch != 3:
        sys.exit("--init csc needs 3 input channels (its first conv is RGB); use --features rgb or --init scratch")
    model = S.build_model("minkowski", nc, variant=args.variant, in_channels=in_ch,
                          pretrained=CSC if args.init == "csc" else None)
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    model = model.cuda()

    log = None
    if not args.eval_only:
        tr = load_split("train")
        if args.limit_train:
            tr = tr[: args.limit_train]
        print(f"loaded {len(tr)} train / {len(val)} val scenes in {time.time()-t:.0f}s", flush=True)
        train_loader = S.make_loader(tr, args.voxel, train=True, batch_size=args.batch,
                                     batch_voxel_budget=args.batch_voxel_budget or None,
                                     num_workers=args.workers, seed=args.seed,
                                     features=args.features, label_map=lut)
        lr = args.lr if args.lr is not None else (0.02 if args.init == "csc" else 0.1)
        t_train = time.time()
        model, log = S.train(model, train_loader, val_loader, epochs=args.epochs, lr=lr,
                             num_classes=nc, ckpt_dir=out, max_hours=args.max_hours,
                             patience=args.patience)
        log["train_wall_s"] = time.time() - t_train

    res = S.evaluate(model, val_loader, args.voxel)
    m = res.metrics(nc)
    iou = m["per_class_iou"]
    np.savez_compressed(out / "val_predictions.npz", pred=res.pred_labels.astype(np.int16),
                        gt=res.gt_labels.astype(np.int16))
    summary = dict(
        voxel_size_m=args.voxel, seg_dir=args.seg_dir, n_train_scenes=(len(tr) if not args.eval_only else None),
        label_space="ScanNet++ semantic benchmark top-100 (map_benchmark.csv)", init=args.init, variant=args.variant, features=args.features,
        from_pretrained=res.from_pretrained, n_val_scenes=len(val), n_val_points=int(len(res.gt_labels)),
        miou=m["miou"], pixel_acc=m["pixel_acc"],
        latency_ms_mean=res.inference_latency_ms,
        latency_ms_median=float(np.median(res.per_scene_latency_ms)),
        peak_memory_mb=res.peak_memory_mb,
        params_m=sum(p.numel() for p in model.parameters()) / 1e6,
        per_class_iou={names[c]: (None if np.isnan(iou[c]) else float(iou[c])) for c in range(nc)},
        best_epoch=(log or {}).get("best_epoch"), epochs_run=(log or {}).get("epochs_run"),
        gpu=torch.cuda.get_device_name(), torch=torch.__version__,
    )
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    man = RunManifest(run_name=out.name, seed=args.seed)
    for k in ("voxel", "seg_dir", "exclude", "init", "variant", "features", "epochs", "batch", "batch_voxel_budget", "lr", "limit_train", "limit_val"):
        man.add_param(k, getattr(args, k))
    for k in ("miou", "pixel_acc", "latency_ms_mean", "peak_memory_mb", "best_epoch"):
        man.add_result(k, summary[k])
    man.save(out)

    print(f"\n{out.name}: val mIoU {m['miou']:.4f}  acc {m['pixel_acc']:.4f}  "
          f"latency {res.inference_latency_ms:.1f} ms/scene  peak {res.peak_memory_mb:.0f} MB")
    top = sorted(((names[c], iou[c]) for c in range(nc) if not np.isnan(iou[c])), key=lambda r: -r[1])
    print("best:", ", ".join(f"{n} {v:.2f}" for n, v in top[:8]))
    print("worst:", ", ".join(f"{n} {v:.2f}" for n, v in top[-8:]))


if __name__ == "__main__":
    main()
