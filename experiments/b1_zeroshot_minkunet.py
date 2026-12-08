"""B1 zero-shot: pretrained MinkUNet34C (ScanNet-20, CSC weights) on the ScanNet++ val split.

Scored with the lab's own SegmentationResult.metrics / subset_miou (rob498.metrics).

The checkpoint predicts 20 ScanNet classes; the lab's labels are ScanNet++ classes
(classes.txt, 2878 names, frequency-ordered). Two views are reported:

  A. ScanNet++ top-100 space (ScanNet++ benchmark convention: GT ids >= 100 -> ignore).
     Each ScanNet-20 prediction maps to ONE ScanNet++ id by name. "otherfurniture" has
     no counterpart -> dummy class 100 (always wrong, never scored as a class).
     Reported: mIoU over all top-100 classes, and over the 19 classes the model can name.
  B. ScanNet-20 space: GT ScanNet++ classes merged to ScanNet-20 by a short synonym list
     (unlisted -> ignore). The fairest zero-shot number, but on a relabelled GT.

Usage (rob498-me env):
  CUDA_VISIBLE_DEVICES=1 python b1_zeroshot_minkunet.py --data $ROB498_DATA \
      --out results_b1_zeroshot.json [--voxel 0.02] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)
sys.path[:0] = [str(ROOT / "third_party"), str(ROOT),
                str(ROOT / "lab1")]
import MinkowskiEngine as ME  # noqa: E402
from minkunet_me05 import MinkUNet34C  # noqa: E402
from dataset import load_class_names, load_seg_scene  # noqa: E402
from segmentation import SegmentationResult, voxelize  # noqa: E402

CKPT = f"{DATA_ROOT}/weights/minkowski/csc_scannet_semseg_scene100_Res16UNet34C.pth"
SCANNET20 = ["wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window",
             "bookshelf", "picture", "counter", "desk", "curtain", "refrigerator",
             "shower curtain", "toilet", "sink", "bathtub", "otherfurniture"]
# B: ScanNet++ names merged into each ScanNet-20 class (GT side only).
SYNONYMS = {
    "wall": ["wall"], "floor": ["floor"],
    "cabinet": ["cabinet", "storage cabinet", "kitchen cabinet", "cupboard"],
    "bed": ["bed"], "chair": ["chair", "office chair"], "sofa": ["sofa", "couch"],
    "table": ["table", "office table", "joined tables"], "door": ["door"], "window": ["window"],
    "bookshelf": ["bookshelf"], "picture": ["picture"], "counter": ["counter", "kitchen counter"],
    "desk": ["desk"], "curtain": ["curtain"], "refrigerator": ["refrigerator", "fridge"],
    "shower curtain": ["shower curtain"], "toilet": ["toilet"], "sink": ["sink"],
    "bathtub": ["bathtub"], "otherfurniture": [],
}
TOP = 100


def load_model(device):
    m = MinkUNet34C(3, 20, D=3, conv0_kernel_size=3)
    allow = [np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(allow):
        ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    m.load_state_dict(ck["state_dict"], strict=True)
    return m.to(device).eval()


@torch.no_grad()
def predict(model, scene, voxel, device):
    """Per-point ScanNet-20 labels, plus latency (ms) and peak GPU memory (MB)."""
    coords, inverse = voxelize(scene.coord, voxel)
    feats = np.zeros((len(coords), 3))
    np.add.at(feats, inverse, scene.color / 255.0 - 0.5)
    feats /= np.bincount(inverse, minlength=len(coords))[:, None]     # mean colour per voxel
    bc = ME.utils.batched_coordinates([torch.from_numpy(coords)])
    f = torch.from_numpy(feats).float()

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    x = ME.SparseTensor(f.to(device), bc.to(device))
    vox_pred = model(x).F.argmax(1)
    pred = vox_pred[torch.from_numpy(inverse).to(device)]          # voxel -> point
    torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1e3
    peak = torch.cuda.max_memory_allocated(device) / 2**20
    return pred.cpu().numpy(), ms, peak, len(coords)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=f"{DATA_ROOT}")
    ap.add_argument("--out", default="results_b1_zeroshot.json")
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda")

    names = load_class_names(args.data)
    idx = {n: i for i, n in enumerate(names)}
    s20_to_spp = np.array([idx.get(n, TOP) if idx.get(n, TOP) < TOP else TOP for n in SCANNET20])
    s20_to_spp[SCANNET20.index("otherfurniture")] = TOP
    spp_to_s20 = np.full(len(names), -1, dtype=np.int64)
    for k, c in enumerate(SCANNET20):
        for n in SYNONYMS[c]:
            spp_to_s20[idx[n]] = k

    model = load_model(device)
    files = sorted((Path(args.data) / "segmentation" / "val").glob("*.npz"))
    if args.limit:
        files = files[: args.limit]

    # warm-up (cuDNN/ME kernel selection) so scene 1 latency isn't inflated
    predict(model, load_seg_scene(files[0]), args.voxel, device)

    preds, gts, lat, mem, per_scene = [], [], [], [], []
    for i, f in enumerate(files):
        sc = load_seg_scene(f)
        p, ms, peak, nvox = predict(model, sc, args.voxel, device)
        preds.append(p); gts.append(sc.segment); lat.append(ms); mem.append(peak)
        per_scene.append(dict(scene=sc.name, points=len(sc.coord), voxels=nvox, ms=ms, peak_mb=peak))
        print(f"[{i+1}/{len(files)}] {sc.name}: {len(sc.coord):>9} pts {nvox:>8} vox "
              f"{ms:7.1f} ms {peak:7.0f} MB", flush=True)
    p20 = np.concatenate(preds); gt = np.concatenate(gts)

    # A: ScanNet++ top-100 space
    gt_a = np.where((gt >= 0) & (gt < TOP), gt, -1)
    res_a = SegmentationResult(s20_to_spp[p20], gt_a, float(np.mean(lat)), float(np.max(mem)),
                               args.voxel, from_pretrained=True)
    m_a = res_a.metrics(TOP + 1)
    mapped = sorted(set(s20_to_spp.tolist()) - {TOP})
    miou_top100 = res_a.subset_miou(list(range(TOP)), TOP + 1)
    miou_mapped = res_a.subset_miou(mapped, TOP + 1)

    # B: ScanNet-20 space (GT merged by synonyms)
    gt_b = np.where(gt >= 0, spp_to_s20[np.clip(gt, 0, None)], -1)
    res_b = SegmentationResult(p20, gt_b, res_a.inference_latency_ms, res_a.peak_memory_mb,
                               args.voxel, from_pretrained=True)
    m_b = res_b.metrics(20)
    miou_b19 = res_b.subset_miou(list(range(19)), 20)   # otherfurniture has no GT

    iou_a = m_a["per_class_iou"]; iou_b = m_b["per_class_iou"]
    out = dict(
        model="MinkUNet34C (Res16UNet34C), CSC ScanNet-20 weights, zero-shot",
        voxel_size_m=args.voxel, n_scenes=len(files), n_points=int(len(gt)),
        latency_ms_mean=float(np.mean(lat)), latency_ms_median=float(np.median(lat)),
        peak_memory_mb_max=float(np.max(mem)), gpu=torch.cuda.get_device_name(device),
        torch=torch.__version__, minkowskiengine=ME.__version__,
        A_top100=dict(miou_all_top100=miou_top100, miou_19_mappable=miou_mapped,
                      pixel_acc=m_a["pixel_acc"],
                      per_class_iou={names[c]: float(iou_a[c]) for c in mapped}),
        B_scannet20=dict(miou_19=miou_b19, pixel_acc=m_b["pixel_acc"],
                         per_class_iou={SCANNET20[c]: float(iou_b[c]) for c in range(19)}),
        per_scene=per_scene,
    )
    Path(args.out).write_text(json.dumps(out, indent=2))

    print(f"\nlatency mean {out['latency_ms_mean']:.1f} ms/scene, peak {out['peak_memory_mb_max']:.0f} MB")
    print(f"A  ScanNet++ top-100: mIoU(all 100) {miou_top100:.3f}  mIoU(19 mappable) {miou_mapped:.3f}"
          f"  acc {m_a['pixel_acc']:.3f}")
    print(f"B  ScanNet-20 (merged GT): mIoU(19) {miou_b19:.3f}  acc {m_b['pixel_acc']:.3f}")
    print("\nper-class IoU   A(top100)   B(merged)")
    for k, c in enumerate(SCANNET20[:19]):
        print(f"  {c:16s} {iou_a[s20_to_spp[k]]:8.3f}   {iou_b[k]:8.3f}")


if __name__ == "__main__":
    main()
