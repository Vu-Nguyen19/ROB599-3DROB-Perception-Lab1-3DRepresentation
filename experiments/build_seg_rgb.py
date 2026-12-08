"""Build segmentation_rgb/: the course segmentation scenes with REAL vertex colour.

The course split's `color` field is the ScanNet++ semantic label colormap (a label
leak). Real RGB is in scans/mesh_aligned_0.05.ply, which has the same vertices in
the same order (checked per scene: identical coordinates). It exists for 190 scenes,
all in the course TRAIN split, so we make our own split of them.

  python build_seg_rgb.py      # -> $ROB498_DATA/segmentation_rgb/{train,val}
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=f"{DATA_ROOT}")
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--exclude", default="39f36da05b", help="Lab 1 eval scene (Parts C-E)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import open3d as o3d

    root = Path(args.root)
    seg, spp = root / "segmentation", root / "scannet_plus_plus/data"
    out = root / "segmentation_rgb"
    have = sorted(p.parent.parent.name for p in spp.glob("*/scans/mesh_aligned_0.05.ply"))
    course = {p.stem: p for s in ("train", "val") for p in (seg / s).glob("*.npz")}
    ids = [s for s in have if s in course and s not in args.exclude.split(",")]
    rng = np.random.default_rng(args.seed)
    val = set(rng.choice(ids, args.n_val, replace=False).tolist())
    for d in ("train", "val"):
        (out / d).mkdir(parents=True, exist_ok=True)
    if not (out / "classes.txt").exists():
        os.symlink(seg / "classes.txt", out / "classes.txt")

    bad = []
    for i, s in enumerate(ids):
        z = np.load(course[s])
        P = o3d.io.read_point_cloud(str(spp / s / "scans/mesh_aligned_0.05.ply"))
        V, Cc = np.asarray(P.points), np.asarray(P.colors)
        if V.shape != z["coord"].shape or np.abs(V - z["coord"]).max() > 1e-4:
            bad.append(s); continue
        np.savez(out / ("val" if s in val else "train") / f"{s}.npz", coord=z["coord"],
                 color=np.round(Cc * 255).astype(np.uint8), segment=z["segment"])
        if i % 20 == 0:
            print(f"[{i+1}/{len(ids)}] {s}", flush=True)
    meta = dict(source="coord/segment from segmentation/, color from scans/mesh_aligned_0.05.ply",
                excluded=args.exclude, seed=args.seed, mismatched=bad,
                train=sorted(set(ids) - val - set(bad)), val=sorted(val - set(bad)))
    (out / "split.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(meta['train'])} train / {len(meta['val'])} val, {len(bad)} mismatched")


if __name__ == "__main__":
    main()
