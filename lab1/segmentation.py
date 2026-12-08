"""Lab 1 Part B -- Learned segmentation.  [25 pts]

B1 permits starting from released weights, and says: if you do, SAY SO and
report both fine-tuned and zero-shot numbers. Do that. A fine-tuned number
presented as if trained from scratch is the kind of thing that unravels in
office hours.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SegmentationResult:
    """Predictions plus everything the summary table needs."""

    pred_labels: np.ndarray            # (N,) per-point predicted class
    gt_labels: np.ndarray              # (N,) per-point ground truth, -1 = ignore
    inference_latency_ms: float
    peak_memory_mb: float
    voxel_size_m: float
    from_pretrained: bool = False      # B1: you must report this

    def metrics(self, num_classes: int) -> dict:
        """PROVIDED. mIoU and per-class IoU via the shared metrics module."""
        from rob498.metrics import confusion_matrix, iou_from_confusion

        cm = confusion_matrix(self.pred_labels, self.gt_labels, num_classes)
        return iou_from_confusion(cm)

    def subset_miou(self, class_ids: list[int], num_classes: int) -> float:
        """PROVIDED. mIoU restricted to the classes your Part E task needs. [B3]

        B3 asks whether mIoU was a good proxy for what you actually needed. Run
        this with your task's classes and compare against the full mIoU. If they
        diverge -- and they usually do, because mIoU is dominated by large easy
        classes like floor and wall -- that divergence IS the answer to B3.
        """
        iou = self.metrics(num_classes)["per_class_iou"]
        sel = iou[class_ids]
        return float(np.nanmean(sel))


def voxelize(points: np.ndarray, voxel_size: float):
    """PROVIDED. Quantize points to a voxel grid.

    Returns (coords (M, 3) int32, inverse (N,) int) where `inverse` maps each
    original point to its voxel, so you can push per-voxel predictions back to
    per-point labels for evaluation.

    Evaluate at POINT level, not voxel level. Voxel-level mIoU at 10 cm looks
    much better than it is, and B2's whole finding -- which classes degrade
    fastest as resolution coarsens -- disappears if you evaluate in the same
    coarsened space you predicted in.
    """
    pts = np.asarray(points, dtype=float)
    coords = np.floor(pts / voxel_size).astype(np.int32)
    uniq, inverse = np.unique(coords, axis=0, return_inverse=True)
    # numpy 2.0.0 returned `inverse` as (N, 1) when `axis` is given; flatten so
    # the documented (N,) shape holds on every numpy version.
    return uniq, inverse.reshape(-1)


# --------------------------------------------------------------------------- #
# YOU WRITE THESE
# --------------------------------------------------------------------------- #
# Implementation notes (B1/B2):
#   * Model: MinkUNet34C (MinkowskiEngine 0.5 example architecture, 37.8M params),
#     imported from third_party/minkunet_me05.py (override with ROB498_MINKUNET_DIR).
#   * Labels: official ScanNet++ semantic-benchmark top-100 (classes renamed by
#     map_benchmark.csv, then indexed in top100.txt; see benchmark_label_map);
#     everything else -> -1 (ignored by rob498.metrics).
#   * Input features (`features=`): "rgb" = per-voxel mean colour rgb/255 - 0.5;
#     "ones" = constant 1 (geometry only); "height" = metres above the scene's
#     lowest voxel (geometry only). NOTE: in the course-provided segmentation/
#     split, `color` is the ScanNet++ *semantic label colormap*, not RGB (colour
#     predicts label for ~99% of points), so "rgb" leaks labels on that data.
#   * MinkowskiEngine is imported lazily so the provided helpers and contract
#     tests still import on machines without it.
import os
import sys
import time
from pathlib import Path

NUM_TOP_CLASSES = 100
IGNORE = -1
_DEFAULT_ME_MODEL_DIR = Path(__file__).resolve().parents[1] / "third_party"


def benchmark_label_map(class_names: list[str], map_csv, top100_txt):
    """Official ScanNet++ semantic benchmark mapping.

    Each raw class (a line of classes.txt) is renamed by the `semantic_map_to`
    column of metadata/semantic_benchmark/map_benchmark.csv (e.g. "office chair"
    -> "chair"), then looked up in top100.txt. Returns (lut, top100_names) with
    lut[raw_id] in [0, 100) or IGNORE.
    """
    import csv
    rename = {r["class"]: r["semantic_map_to"] for r in csv.DictReader(open(map_csv))}
    top = [ln.strip() for ln in Path(top100_txt).read_text().splitlines() if ln.strip()]
    idx = {n: i for i, n in enumerate(top)}
    lut = np.array([idx.get(rename.get(c) or c, IGNORE) for c in class_names], dtype=np.int64)
    return lut, top


def remap_top_classes(segment: np.ndarray, num_classes: int = NUM_TOP_CLASSES,
                      label_map: np.ndarray | None = None) -> np.ndarray:
    """ScanNet++ raw ids -> [0, num_classes), IGNORE otherwise.

    With `label_map` (from :func:`benchmark_label_map`) this is the official
    benchmark top-100; without it, the first `num_classes` raw ids.
    """
    seg = np.asarray(segment, dtype=np.int64)
    if label_map is not None:
        ok = (seg >= 0) & (seg < len(label_map))
        return np.where(ok, label_map[np.where(ok, seg, 0)], IGNORE)
    return np.where((seg >= 0) & (seg < num_classes), seg, IGNORE)


def _me():
    import MinkowskiEngine as ME
    return ME


def _minkunet_module():
    d = os.environ.get("ROB498_MINKUNET_DIR", str(_DEFAULT_ME_MODEL_DIR))
    if d not in sys.path:
        sys.path.insert(0, d)
    import minkunet_me05
    return minkunet_me05


def _safe_load_checkpoint(path):
    """torch.load with weights_only=True; allow only the numpy scalars the CSC
    checkpoint stores in its metadata (never unpickle arbitrary objects)."""
    import torch
    allow = [np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(allow):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    return ck.get("state_dict", ck)


# ----------------------------- data pipeline ------------------------------- #
def _voxel_aggregate(coords_int: np.ndarray, color: np.ndarray, labels: np.ndarray | None,
                     rng: np.random.Generator | None = None):
    """Unique voxels, mean colour feature, one label per voxel, point->voxel inverse.

    Uses a 1-D key instead of np.unique(axis=0) (same result, ~10x faster); the
    voxel label is the label of a random point in the voxel (ME RANDOM_SUBSAMPLE).
    """
    c = coords_int.astype(np.int64)
    c -= c.min(0)
    span = c.max(0) + 1
    key = (c[:, 0] * span[1] + c[:, 1]) * span[2] + c[:, 2]
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    nvox = len(first)
    cnt = np.bincount(inverse, minlength=nvox).astype(np.float32)
    feats = np.empty((nvox, 3), dtype=np.float32)
    col = color.astype(np.float32) / 255.0 - 0.5
    for k in range(3):
        feats[:, k] = np.bincount(inverse, weights=col[:, k], minlength=nvox) / cnt
    vox_labels = None
    if labels is not None:
        pick = first
        if rng is not None:       # random representative point per voxel
            perm = rng.permutation(len(inverse))
            _, j = np.unique(inverse[perm], return_index=True)
            pick = perm[j]
        vox_labels = labels[pick]
    return c[first].astype(np.int32), feats, vox_labels, inverse


FEATURE_CHANNELS = {"rgb": 3, "ones": 1, "height": 1}


def _features(mode: str, coords: np.ndarray, rgb_feats: np.ndarray | None, voxel: float):
    if mode == "rgb":
        return rgb_feats
    if mode == "ones":
        return np.ones((len(coords), 1), dtype=np.float32)
    if mode == "height":
        z = coords[:, 2].astype(np.float32) * voxel
        return (z - z.min())[:, None].astype(np.float32)
    raise ValueError(f"unknown feature mode {mode!r}")


class SegDataset:
    """Voxelized ScanNet++ scenes for MinkowskiEngine.

    train=True : augmented, returns (coords, feats, voxel_labels).
    train=False: unaugmented, returns a dict with voxel coords/feats plus the
                 point->voxel `inverse` and point labels for point-level eval.
    """

    def __init__(self, scenes, voxel_size: float, train: bool,
                 num_classes: int = NUM_TOP_CLASSES, max_voxels: int = 1_200_000,
                 seed: int = 0, features: str = "rgb", label_map: np.ndarray | None = None):
        self.scenes, self.voxel_size, self.train = scenes, float(voxel_size), train
        self.features, self.label_map = features, label_map
        self.num_classes, self.max_voxels, self.seed = num_classes, max_voxels, seed
        self.epoch = 0

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, i):
        sc = self.scenes[i]
        labels = remap_top_classes(sc.segment, self.num_classes, self.label_map)
        if not self.train:
            coords, inverse = voxelize(sc.coord, self.voxel_size)    # provided helper
            nvox = len(coords)
            cnt = np.bincount(inverse, minlength=nvox).astype(np.float32)
            col = sc.color.astype(np.float32) / 255.0 - 0.5
            feats = np.stack([np.bincount(inverse, weights=col[:, k], minlength=nvox) / cnt
                              for k in range(3)], 1).astype(np.float32)
            feats = _features(self.features, coords, feats, self.voxel_size)
            return dict(name=sc.name, coords=coords.astype(np.int32), feats=feats,
                        inverse=inverse, labels=labels)

        rng = np.random.default_rng((self.seed, self.epoch, i))
        xyz = sc.coord.astype(np.float64)
        th = rng.uniform(0, 2 * np.pi)                              # yaw only: gravity is z
        R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        xyz = xyz @ R.T * rng.uniform(0.9, 1.1)
        if rng.random() < 0.5:
            xyz[:, 0] = -xyz[:, 0]
        color = sc.color.astype(np.float32)
        color = color * rng.uniform(0.9, 1.1) + rng.normal(0, 5, size=3)     # brightness/shift
        color = np.clip(color + rng.normal(0, 2, size=color.shape), 0, 255)
        coords = np.floor(xyz / self.voxel_size).astype(np.int64)
        coords, feats, vlab, _ = _voxel_aggregate(coords, color, labels, rng)
        if len(coords) > self.max_voxels:                            # crop around a random voxel
            ctr = coords[rng.integers(len(coords))]
            d = np.abs(coords[:, :2] - ctr[:2]).max(1)
            keep = np.argsort(d, kind="stable")[: self.max_voxels]
            coords, feats, vlab = coords[keep], feats[keep], vlab[keep]
        feats = _features(self.features, coords, feats, self.voxel_size)
        return coords, feats, vlab


def _crop_xy(coords, feats, labels, k, rng):
    """Keep the k voxels nearest (Chebyshev, in xy) to a random voxel."""
    ctr = coords[rng.integers(len(coords))]
    keep = np.argsort(np.abs(coords[:, :2] - ctr[:2]).max(1), kind="stable")[:k]
    return coords[keep], feats[keep], labels[keep]


def _collate_train(batch, batch_voxel_budget: int | None = None, seed: int = 0):
    """sparse_collate, after cropping every scene by the same fraction if the batch
    exceeds `batch_voxel_budget` voxels in total. Memory scales with total voxels,
    and a random batch of several of the largest scenes (up to 4 x 1.2M at 2 cm)
    otherwise runs out of GPU memory."""
    import torch
    ME = _me()
    total = sum(len(b[0]) for b in batch)
    if batch_voxel_budget and total > batch_voxel_budget:
        rng = np.random.default_rng((seed, total))
        f = batch_voxel_budget / total
        batch = [_crop_xy(c, x, l, max(1, int(len(c) * f)), rng) for c, x, l in batch]
    coords, feats, labels = zip(*batch)
    return ME.utils.sparse_collate(
        [torch.from_numpy(c) for c in coords], [torch.from_numpy(f) for f in feats],
        [torch.from_numpy(l.astype(np.int64)) for l in labels])


def _collate_eval(batch):
    assert len(batch) == 1, "evaluation runs one scene at a time (per-scene latency)"
    return batch[0]


def make_loader(scenes, voxel_size: float, train: bool, batch_size: int = 4,
                num_workers: int = 8, seed: int = 0, batch_voxel_budget: int | None = 2_400_000,
                **kw):
    """DataLoader over SegDataset. Eval loaders always use batch size 1."""
    import functools
    import torch
    ds = SegDataset(scenes, voxel_size, train, seed=seed, **kw)
    coll = (functools.partial(_collate_train, batch_voxel_budget=batch_voxel_budget, seed=seed)
            if train else _collate_eval)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size if train else 1, shuffle=train,
        num_workers=num_workers, collate_fn=coll,
        persistent_workers=False, drop_last=train,
        generator=torch.Generator().manual_seed(seed))


def _sparse_input(coords_b, feats, device):
    ME = _me()
    return ME.SparseTensor(feats.to(device), coords_b.to(device))


def _confusion_gpu(pred, gt, num_classes):
    import torch
    valid = (gt >= 0) & (gt < num_classes)
    idx = gt[valid] * num_classes + pred[valid]
    return torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)


# ------------------------------- graded API -------------------------------- #
def build_model(architecture: str = "minkowski", num_classes: int = 20, **kwargs):
    """Build a sparse-conv net (MinkowskiNet) or point transformer (PTv3). [B1]

    kwargs:
      variant      MinkUNet class name (default "MinkUNet34C").
      in_channels  input feature channels (default 3, RGB).
      pretrained   checkpoint path; loads every tensor except the classifier
                   (`final.*`), which is re-initialised for `num_classes`.
    The returned model carries `.from_pretrained` (bool) for SegmentationResult.
    """
    if architecture != "minkowski":
        raise NotImplementedError(f"architecture {architecture!r}: only 'minkowski' is implemented")
    mk = _minkunet_module()
    variant = kwargs.get("variant", "MinkUNet34C")
    cls = getattr(mk, variant)
    model = cls(kwargs.get("in_channels", 3), num_classes, D=3,
                conv0_kernel_size=kwargs.get("conv0_kernel_size", 3))
    model.from_pretrained = False
    if kwargs.get("pretrained"):
        sd = _safe_load_checkpoint(kwargs["pretrained"])
        own = model.state_dict()
        keep = {k: v for k, v in sd.items()
                if not k.startswith("final.") and k in own and own[k].shape == v.shape}
        missing = [k for k in own if k not in keep and not k.startswith("final.")]
        if missing:
            raise ValueError(f"pretrained checkpoint is missing {len(missing)} tensors, e.g. {missing[:3]}")
        model.load_state_dict(keep, strict=False)
        model.from_pretrained = True
    return model


def train(model, train_loader, val_loader, epochs: int = 50, **kwargs):
    """Train and return the fitted model plus a training log.  [B1, 12 pts]

    Log per-epoch train and val mIoU and keep the curve for your report. If val
    mIoU peaks at epoch 12 and decays after, report the peak and say you
    early-stopped -- do not quietly report the last epoch.

    kwargs: lr (0.1), momentum (0.9), weight_decay (1e-4), num_classes (100),
    voxel_size (taken from the loader), device ("cuda"), ckpt_dir (None),
    max_hours (None: stop starting new epochs after this), patience (None).
    Returns (model loaded with the best-val weights, log dict).
    """
    import json
    import torch
    import torch.nn.functional as F
    from rob498.metrics import iou_from_confusion

    device = torch.device(kwargs.get("device", "cuda"))
    nc = kwargs.get("num_classes", NUM_TOP_CLASSES)
    voxel = kwargs.get("voxel_size", train_loader.dataset.voxel_size)
    lr0 = kwargs.get("lr", 0.1)
    ckpt_dir = Path(kwargs["ckpt_dir"]) if kwargs.get("ckpt_dir") else None
    max_hours, patience = kwargs.get("max_hours"), kwargs.get("patience")
    if ckpt_dir:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr0, momentum=kwargs.get("momentum", 0.9),
                          weight_decay=kwargs.get("weight_decay", 1e-4), nesterov=True)
    total = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (1 - it / total) ** 0.9)

    log = dict(voxel_size_m=voxel, num_classes=nc, lr=lr0, epochs_planned=epochs,
               from_pretrained=bool(getattr(model, "from_pretrained", False)), epochs=[])
    best, best_state, t_start = -1.0, None, time.time()
    for ep in range(epochs):
        train_loader.dataset.epoch = ep
        model.train()
        cm = torch.zeros(nc, nc, dtype=torch.long, device=device)
        loss_sum, n, t0, skipped = 0.0, 0, time.time(), 0
        torch.cuda.reset_peak_memory_stats(device)
        for coords, feats, labels in train_loader:
            labels = labels.to(device)
            try:
                out = model(_sparse_input(coords, feats, device)).F
                loss = F.cross_entropy(out, labels, ignore_index=IGNORE)
                opt.zero_grad(set_to_none=True)
                loss.backward()
            except (torch.cuda.OutOfMemoryError, MemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower():
                    raise
                # safety net behind the batch voxel budget: drop this batch, keep training
                out = loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                skipped += 1
                sched.step()
                continue
            opt.step()
            sched.step()
            if (n + 1) % 50 == 0:
                # MinkowskiEngine allocates its kernel maps with raw cudaMalloc, outside
                # PyTorch's caching allocator; return PyTorch's cached (fragmented) blocks
                # so they are not left holding the GPU when ME needs memory.
                torch.cuda.empty_cache()
            loss_sum += loss.item(); n += 1
            cm += _confusion_gpu(out.detach().argmax(1), labels, nc)
        train_peak_mb = torch.cuda.max_memory_allocated(device) / 2 ** 20   # before evaluate() resets it
        train_miou = iou_from_confusion(cm.cpu().numpy())["miou"]   # voxel-level, augmented
        torch.cuda.empty_cache()
        res = evaluate(model, val_loader, voxel)
        val = res.metrics(nc)
        rec = dict(epoch=ep + 1, loss=loss_sum / max(n, 1), train_miou=train_miou,
                   val_miou=val["miou"], val_acc=val["pixel_acc"],
                   lr=opt.param_groups[0]["lr"], epoch_s=time.time() - t0,
                   train_peak_gpu_mb=train_peak_mb,
                   oom_skipped_batches=skipped)
        log["epochs"].append(rec)
        if val["miou"] > best:
            best = val["miou"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            log.update(best_epoch=ep + 1, best_val_miou=best)
            if ckpt_dir:
                torch.save(best_state, ckpt_dir / "best.pt")
        print(f"[ep {ep+1:3d}/{epochs}] loss {rec['loss']:.3f} train mIoU {train_miou:.3f} "
              f"val mIoU {val['miou']:.3f} acc {val['pixel_acc']:.3f} "
              f"({rec['epoch_s']/60:.1f} min, train peak {rec['train_peak_gpu_mb']/1024:.1f} GB"
              f"{', skipped ' + str(skipped) + ' OOM batches' if skipped else ''})", flush=True)
        if ckpt_dir:
            (ckpt_dir / "log.json").write_text(json.dumps(log, indent=2))
        if patience and ep + 1 - log["best_epoch"] >= patience:
            log["stopped"] = f"early stop: no val gain for {patience} epochs"
            break
        if max_hours and (time.time() - t_start) / 3600 > max_hours:
            log["stopped"] = f"time budget {max_hours} h reached"
            break
    log["epochs_run"] = len(log["epochs"])
    if best_state is not None:
        model.load_state_dict(best_state)
    if ckpt_dir:
        (ckpt_dir / "log.json").write_text(json.dumps(log, indent=2))
    return model, log


def evaluate(model, loader, voxel_size: float) -> SegmentationResult:
    """Run inference and package a SegmentationResult.  [B1]

    Measure latency and peak GPU memory here rather than estimating them later:
    ``torch.cuda.max_memory_allocated`` after ``reset_peak_memory_stats``, and
    ``torch.cuda.synchronize()`` before you stop the clock. Without the
    synchronize you are timing kernel launches, not kernels, and the number will
    be absurdly good.

    Point-level: per-voxel predictions are pushed back to every point through
    `voxelize`'s inverse. Latency = mean per scene of (sparse tensor build +
    forward + argmax + voxel->point gather), excluding disk I/O and CPU
    voxelization; one warm-up scene is run first and not timed.
    """
    import torch

    ds_voxel = getattr(loader.dataset, "voxel_size", voxel_size)
    if abs(ds_voxel - voxel_size) > 1e-9:
        raise ValueError(f"loader voxelizes at {ds_voxel} m but evaluate() was told {voxel_size} m")
    device = next(model.parameters()).device
    ME = _me()
    was_training = model.training
    model.eval()

    def run(item):
        coords = ME.utils.batched_coordinates([torch.from_numpy(item["coords"])])
        feats = torch.from_numpy(item["feats"])
        inv = torch.from_numpy(item["inverse"])
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        x = ME.SparseTensor(feats.to(device), coords.to(device))
        pred = model(x).F.argmax(1)[inv.to(device)]
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1e3
        return pred.cpu().numpy(), ms, torch.cuda.max_memory_allocated(device) / 2**20

    preds, gts, lat, mem = [], [], [], []
    with torch.no_grad():
        warm = True
        for item in loader:
            if warm:
                run(item); warm = False
            p, ms, mb = run(item)
            preds.append(p); gts.append(item["labels"]); lat.append(ms); mem.append(mb)
    model.train(was_training)
    res = SegmentationResult(
        pred_labels=np.concatenate(preds), gt_labels=np.concatenate(gts),
        inference_latency_ms=float(np.mean(lat)), peak_memory_mb=float(np.max(mem)),
        voxel_size_m=float(voxel_size),
        from_pretrained=bool(getattr(model, "from_pretrained", False)))
    res.per_scene_latency_ms = lat
    return res


def voxel_size_ablation(models, loader, voxel_sizes=(0.02, 0.05, 0.10)) -> list:
    """Ablate voxel size; plot mIoU and latency against it.  [B2, 7 pts]

    `models` maps each voxel size to a model TRAINED at that voxel size. Running
    one model at voxel sizes it was not trained at measures train/test mismatch
    -- its kernels' receptive field in metres changes with the voxel -- rather
    than what the resolution costs, so train once per size. Returns one record
    per voxel size: mIoU, per-class IoU, and latency.

    B2 asks which classes degrade fastest as resolution coarsens and what they
    have in common. Sort per-class IoU by the drop from 2 cm to 10 cm and look
    at the top of that list before you write the explanation -- the answer is a
    property of the objects, and it will be obvious once you see them together.

    `loader` may be a callable voxel_size -> eval loader (each size must
    voxelize the same scenes at its own resolution) or a dict keyed by size.
    """
    nc = NUM_TOP_CLASSES
    records = []
    for vs in voxel_sizes:
        ld = loader(vs) if callable(loader) else loader[vs]
        res = evaluate(models[vs], ld, vs)
        m = res.metrics(nc)
        records.append(dict(voxel_size_m=vs, miou=m["miou"], pixel_acc=m["pixel_acc"],
                            per_class_iou=m["per_class_iou"],
                            latency_ms=res.inference_latency_ms,
                            peak_memory_mb=res.peak_memory_mb, result=res))
    return records


def ablation_class_drops(records, class_names=None, lo=0.02, hi=0.10):
    """Per-class IoU drop from `lo` to `hi` voxel size, largest drop first (B2)."""
    by = {r["voxel_size_m"]: r["per_class_iou"] for r in records}
    a, b = by[lo], by[hi]
    rows = [(c, float(a[c]), float(b[c]), float(a[c] - b[c]))
            for c in range(len(a)) if np.isfinite(a[c]) and np.isfinite(b[c])]
    rows.sort(key=lambda r: -r[3])
    if class_names is not None:
        rows = [(class_names[c], x, y, d) for c, x, y, d in rows]
    return rows


def plot_ablation(records, out_path):
    """mIoU and latency vs voxel size (B2 figure)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vs = [r["voxel_size_m"] * 100 for r in records]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(vs, [r["miou"] * 100 for r in records], "o-", color="tab:blue")
    ax.set_xlabel("voxel size (cm)"); ax.set_ylabel("val mIoU (%)", color="tab:blue")
    ax2 = ax.twinx()
    ax2.plot(vs, [r["latency_ms"] for r in records], "s--", color="tab:orange")
    ax2.set_ylabel("latency (ms / scene)", color="tab:orange")
    ax.set_xticks(vs)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
