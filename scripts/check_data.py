#!/usr/bin/env python3
"""Check an unpacked Lab 1 release, end to end.

    python scripts/check_data.py --data data/lab1

Layout, segmentation labels against classes.txt, the camera file, and the test
that matters most: whether each view's depth image agrees with the depth the
ground-truth mesh predicts from that view's pose. Poses, intrinsics, depth
units and mesh are mutually consistent exactly when it passes.

Prints one line per check and exits non-zero if a required check failed. Bring
its output to office hours if the data is the problem.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lab1")]

RESULTS: list[tuple[str, str, str]] = []          # (status, name, detail)


def record(status: str, name: str, detail: str = "") -> None:
    RESULTS.append((status, name, detail))


def check_segmentation(ds, root: Path, max_scenes: int) -> set[str]:
    names: set[str] = set()
    classes = ds.load_class_names(root)
    for split in ("train", "val"):
        d = root / "segmentation" / split
        files = sorted([*d.glob("*.npz"), *d.glob("*.pth")])
        if not files:
            record("FAIL", f"segmentation/{split}", f"no .npz or .pth scenes in {d}")
            continue
        names |= {f.stem for f in files}
        sub = files if not max_scenes else files[:max_scenes]
        n_pts, present, ignored, bad = 0, set(), 0, []
        for f in sub:
            s = ds.load_seg_scene(f)
            n_pts += len(s)
            ignored += int((s.segment < 0).sum())
            present |= set(np.unique(s.segment[s.segment >= 0]).tolist())
            if s.segment.max(initial=-1) >= len(classes):
                bad.append(f"{f.name} (label {s.segment.max()})")
        if bad:
            record("FAIL", f"segmentation/{split}",
                   f"labels beyond the {len(classes)} classes in classes.txt: {', '.join(bad[:3])}")
        else:
            record("ok", f"segmentation/{split}",
                   f"{len(sub)}{'' if len(sub) == len(files) else f' of {len(files)}'} scenes, "
                   f"{n_pts:,} points, {len(present)}/{len(classes)} classes present, "
                   f"{ignored / max(n_pts, 1):.1%} ignore")
    return names


def check_eval_scene(ds, root: Path, n_views: int, seg_names: set[str]) -> None:
    scene = ds.load_eval_scene(root)                   # validates poses and the split
    missing = []
    for n in scene.names:
        try:
            scene.image_path(n)
            scene.depth_path(n)
        except FileNotFoundError as e:
            missing.append(str(e))
    if missing:
        record("FAIL", "eval_scene files", f"{len(missing)} missing, e.g. {missing[0]}")
        return
    shapes = {scene.depth_shape(n) for n in scene.names}
    h, w = next(iter(shapes))
    scene.image(scene.names[0])                        # raises if the RGB size disagrees with K
    record("ok", "eval_scene/cameras.json",
           f"{len(scene.names)} frames ({len(scene.train)} train / {len(scene.test)} test), "
           f"RGB {scene.width}x{scene.height}, depth {w}x{h}")
    if len(shapes) > 1:
        record("FAIL", "depth sizes", f"depth images differ in size: {sorted(shapes)[:4]}")
    if abs((w / h) / (scene.width / scene.height) - 1) > 0.01:
        record("FAIL", "depth aspect ratio",
               f"depth {w}x{h} and RGB {scene.width}x{scene.height} differ in aspect ratio; "
               f"scaled intrinsics cannot describe a cropped depth image")

    rep = scene.check_alignment(n_views=n_views)
    meds = np.array([r["median_abs_error_m"] for r in rep])
    within = np.mean([r["frac_within_tol"] for r in rep])
    detail = (f"median |depth - mesh| {100 * np.median(meds):.1f} cm over {len(rep)} views "
              f"(worst view {100 * meds.max():.1f} cm), {within:.0%} of depth pixels within 5 cm")
    if all(r["ok"] for r in rep):
        record("ok", "depth agrees with mesh", detail)
    else:
        record("FAIL", "depth agrees with mesh",
               detail + ". Poses, intrinsics or depth are inconsistent; a cameras.json made "
               "from ScanNet++'s nerfstudio transforms.json without its world rotation "
               "fails exactly this way -- rebuild with lab1/prepare_scannetpp.py")

    prov = root / "eval_scene" / "provenance.json"
    if prov.exists():
        p = json.loads(prov.read_text())
        sid = p.get("scannetpp_scene")
        if sid and sid in seg_names:
            record("FAIL", "Part B / Part E separation",
                   f"the evaluation scene {sid} is also a segmentation scene: Part B's model "
                   f"would have trained on Part E's scene")
        if "RENDERED" in str(p.get("depth_source", "")):
            record("warn", "depth source", "depth is rendered from the mesh (DSLR release): the "
                   "'sensor' geometry of Parts B and E equals the ground truth")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/lab1"))
    ap.add_argument("--views", type=int, default=6, help="views compared against the mesh")
    ap.add_argument("--max-seg-scenes", type=int, default=0,
                    help="segmentation scenes read per split (0 = all)")
    ap.add_argument("--verbose", action="store_true", help="print tracebacks")
    args = ap.parse_args()

    import dataset as ds

    root = args.data
    need = ["segmentation/classes.txt", "segmentation/train", "segmentation/val",
            "eval_scene/cameras.json", "eval_scene/images", "eval_scene/depth", "eval_scene/mesh.ply"]
    missing = [p for p in need if not (root / p).exists()]
    record("FAIL" if missing else "ok", "layout",
           f"missing under {root}: {', '.join(missing)}" if missing else str(root.resolve()))

    seg_names: set[str] = set()
    for name, fn in (("segmentation", lambda: check_segmentation(ds, root, args.max_seg_scenes)),
                     ("eval_scene", lambda: check_eval_scene(ds, root, args.views, seg_names))):
        if not (root / name).exists():
            continue
        try:
            out = fn()
            if name == "segmentation":
                seg_names |= out
        except Exception as e:  # noqa: BLE001
            record("FAIL", name, f"{type(e).__name__}: {e}".splitlines()[0][:300])
            if args.verbose:
                traceback.print_exc()

    width = max(len(n) for _, n, _ in RESULTS)
    for status, name, detail in RESULTS:
        print(f"[{status:>4}] {name:<{width}}  {detail}")
    failed = [n for s, n, _ in RESULTS if s == "FAIL"]
    print()
    if failed:
        print(f"{len(failed)} check(s) failed: {', '.join(failed)}")
        return 1
    print("data OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
