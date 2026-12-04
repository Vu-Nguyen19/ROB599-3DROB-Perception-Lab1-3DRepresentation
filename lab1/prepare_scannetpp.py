#!/usr/bin/env python3
"""Build the Lab 1 release (data/lab1/) from a ScanNet++ download.  STAFF TOOL.

Students do not need this: fetch_data.py downloads the built release. It is
here so that the release is reproducible, and so that anyone starting from
their own ScanNet++ download gets exactly the layout lab1/dataset.py reads.

    # Parts C-E: the evaluation scene
    python lab1/prepare_scannetpp.py eval-scene --scannetpp /data/scannetpp \\
        --scene <scene_id> --device iphone --out data/lab1

    # Part B: segmentation scenes, from the ScanNet++ toolbox's .pth files
    python lab1/prepare_scannetpp.py segmentation --scannetpp /data/scannetpp \\
        --pth-dir /data/scannetpp_pth --out data/lab1

What eval-scene reads, under <scannetpp>/data/<scene_id>/:

    scans/mesh_aligned_0.05.ply                   -> eval_scene/mesh.ply
    iphone/colmap/{cameras,images}.txt            poses, intrinsics     (--device iphone)
    iphone/rgb/frame_XXXXXX.jpg                   } extracted by the toolbox:
    iphone/depth/frame_XXXXXX.png                 }  python -m iphone.prepare_iphone_data
    dslr/colmap/images.txt                        poses                 (--device dslr)
    dslr/nerfstudio/transforms_undistorted.json   intrinsics, train/test split
    dslr/resized_undistorted_images/              images (if absent, undistorted here
                                                  from resized_images + transforms.json)

POSES come from the scene's COLMAP model, which ScanNet++ documents as aligned
with the laser scan, metric, and the one to use for 2D-3D matching against the
mesh (the toolbox renders mesh depth from it, common/render.py).
nerfstudio/transforms.json is not in the mesh frame -- see
dataset.SCANNETPP_NERFSTUDIO_WORLD -- and is used here only for its intrinsics
and its train/test split.

DEPTH. --device iphone uses the LiDAR depth (uint16 mm, 256x192, registered to
the 1920x1440 RGB): real sensor depth, which Parts B and E treat as "the
sensor". The DSLR has no depth sensor, so --device dslr RENDERS depth from
mesh.ply: the "sensor" geometry of Parts B and E is then the ground truth
itself, and the TSDF baseline is near perfect by construction. Choose it only
if that is what the lab intends.

LENS. Every image comes out pinhole. DSLR: ScanNet++'s undistorted images, or
the toolbox's own fisheye undistortion (dslr/undistort.py, ported below).
iPhone: frames are undistorted with the COLMAP OPENCV model, keeping K, when
the correction moves some pixel by 0.5 px or more -- and their depth with the
same coefficients and nearest-neighbour sampling, so it stays registered.

SPLIT. DSLR keeps ScanNet++'s own held-out views (test_frames). iPhone holds
out every --test-every-th of the selected frames.

SEGMENTATION. Run the toolbox's semantic preparation first
(python -m semantic.prep.prepare_training_data <config>) with labels_path =
metadata/semantic_benchmark/top100.txt, its mapping_file, and the multilabel
option off. This step converts its <scene>.pth files to compact .npz, checks
every label against the class list, and leaves out the evaluation scene (read
from eval_scene/provenance.json, so build eval-scene first) and any --exclude.

The run ends by comparing each view's depth with the mesh
(dataset.EvalScene.check_alignment) and exits non-zero if they disagree.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataset as ds                                        # noqa: E402
from rob498.se3 import inverse, pose_from_rt, quat_to_rot   # noqa: E402

_PNG16 = {"compress_level": 6}


# --------------------------------------------------------------------------- #
# COLMAP text model
# --------------------------------------------------------------------------- #
def read_colmap_camera(model_dir: Path) -> dict:
    """The single camera of a COLMAP text model: model, width, height, params."""
    rows = [ln.split() for ln in (model_dir / "cameras.txt").read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]
    if len(rows) != 1:
        raise ValueError(f"{model_dir / 'cameras.txt'}: expected one camera, found {len(rows)}")
    e = rows[0]
    return {"model": e[1], "width": int(e[2]), "height": int(e[3]),
            "params": [float(x) for x in e[4:]]}


def read_colmap_poses(model_dir: Path) -> dict[str, np.ndarray]:
    """{image name: T_wc} from a COLMAP images.txt.

    COLMAP stores world-to-camera, ``QW QX QY QZ TX TY TZ`` with a scalar-FIRST
    quaternion, OpenCV camera axes. This returns camera-to-world. Each image
    line is followed by one POINTS2D line, possibly empty, which is skipped.
    """
    poses: dict[str, np.ndarray] = {}
    lines = iter((model_dir / "images.txt").read_text().splitlines())
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        e = s.split()
        q = np.array([float(x) for x in e[1:5]])
        t = np.array([float(x) for x in e[5:8]])
        w2c = pose_from_rt(quat_to_rot(np.r_[q[1:], q[0]]), t)
        poses[" ".join(e[9:])] = inverse(w2c)
        next(lines, None)
    if not poses:
        raise ValueError(f"no images in {model_dir / 'images.txt'}")
    return poses


# --------------------------------------------------------------------------- #
# Lens and depth
# --------------------------------------------------------------------------- #
def fisheye_undistortion(K: np.ndarray, D: np.ndarray, w: int, h: int):
    """Pinhole K and remap tables, exactly as the toolbox's dslr/undistort.py."""
    import cv2

    new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        K, D, (w, h), np.eye(3), balance=0.0)
    new_K[0, 2], new_K[1, 2] = w / 2.0, h / 2.0
    maps = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), new_K, (w, h), cv2.CV_32FC1)
    return new_K, maps


def opencv_undistortion(K: np.ndarray, dist: np.ndarray, w: int, h: int):
    """Remap tables that remove OPENCV-model distortion while keeping K, and
    the largest displacement they apply, in pixels."""
    import cv2

    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_32FC1)
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return (m1, m2), float(max(np.abs(m1 - u).max(), np.abs(m2 - v).max()))


class MeshDepth:
    """z-depth of the mesh seen through a pinhole camera (DSLR depth, checks)."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        import open3d as o3d

        tm = o3d.t.geometry.TriangleMesh()
        tm.vertex.positions = o3d.core.Tensor(np.asarray(vertices, np.float32))
        tm.triangle.indices = o3d.core.Tensor(np.asarray(faces, np.int32))
        self._scene = o3d.t.geometry.RaycastingScene()
        self._scene.add_triangles(tm)

    def render(self, K: np.ndarray, w: int, h: int, T_wc: np.ndarray) -> np.ndarray:
        import open3d as o3d

        u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
        d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)],
                     -1).reshape(-1, 3) @ T_wc[:3, :3].T
        rays = np.hstack([np.broadcast_to(T_wc[:3, 3], d.shape), d]).astype(np.float32)
        t = self._scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(h, w)
        return np.where(np.isfinite(t), t, 0.0)          # z-depth: rays have unit z


def _write_depth_png(path: Path, depth_m: np.ndarray) -> None:
    from PIL import Image

    mm = np.clip(np.rint(depth_m * 1000.0), 0, 65535).astype(np.uint16)
    Image.fromarray(mm).save(path, **_PNG16)


def _frame_index(name: str) -> int:
    m = re.findall(r"\d+", Path(name).stem)
    return int(m[-1]) if m else -1


# --------------------------------------------------------------------------- #
# eval_scene
# --------------------------------------------------------------------------- #
def _iphone_frames(sd: Path, max_frames: int | None, test_every: int):
    cam = read_colmap_camera(sd / "iphone" / "colmap")
    if cam["model"] not in ("OPENCV", "PINHOLE"):
        raise ValueError(f"unexpected iPhone camera model {cam['model']}")
    fx, fy, cx, cy = cam["params"][:4]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    dist = np.array(cam["params"][4:8] if cam["model"] == "OPENCV" else [0.0] * 4)
    poses = read_colmap_poses(sd / "iphone" / "colmap")
    names = sorted(poses, key=_frame_index)
    if max_frames and len(names) > max_frames:
        names = [names[i] for i in np.round(np.linspace(0, len(names) - 1, max_frames)).astype(int)]
    test = {n for i, n in enumerate(names) if i % test_every == test_every // 2}
    frames = []
    for n in names:
        stem = Path(n).stem
        rgb, depth = sd / "iphone" / "rgb" / Path(n).name, sd / "iphone" / "depth" / f"{stem}.png"
        if not (rgb.exists() and depth.exists()):
            raise FileNotFoundError(
                f"{rgb if not rgb.exists() else depth} is missing. Extract the iPhone frames first "
                f"with the ScanNet++ toolbox: python -m iphone.prepare_iphone_data <config> "
                f"(extract_rgb and extract_depth on).")
        frames.append({"name": stem, "T_wc": poses[n], "rgb": rgb, "depth": depth, "test": n in test})
    return K, dist, cam["width"], cam["height"], frames


def _dslr_frames(sd: Path, max_frames: int | None, drop_bad: bool):
    ns = sd / "dslr" / "nerfstudio"
    und_json, und_dir = ns / "transforms_undistorted.json", sd / "dslr" / "resized_undistorted_images"
    if und_json.exists() and und_dir.is_dir():
        tf = json.loads(und_json.read_text())
        K = np.array([[tf["fl_x"], 0, tf["cx"]], [0, tf["fl_y"], tf["cy"]], [0, 0, 1]], float)
        src_dir, maps = und_dir, None
    else:
        tf = json.loads((ns / "transforms.json").read_text())
        if tf.get("camera_model") != "OPENCV_FISHEYE":
            raise ValueError(f"expected OPENCV_FISHEYE in transforms.json, got {tf.get('camera_model')}")
        K0 = np.array([[tf["fl_x"], 0, tf["cx"]], [0, tf["fl_y"], tf["cy"]], [0, 0, 1]], float)
        D = np.array([tf["k1"], tf["k2"], tf["k3"], tf["k4"]], float)
        K, maps = fisheye_undistortion(K0, D, int(tf["w"]), int(tf["h"]))
        src_dir = sd / "dslr" / "resized_images"
    by_base = {Path(n).name: T for n, T in read_colmap_poses(sd / "dslr" / "colmap").items()}

    def keep(frs):
        return [f for f in frs if not (drop_bad and f.get("is_bad", False))]

    train, test = keep(tf.get("frames", [])), keep(tf.get("test_frames", []))
    if max_frames and len(train) > max_frames:
        train = [train[i] for i in np.round(np.linspace(0, len(train) - 1, max_frames)).astype(int)]
    frames = []
    for f, is_test in [(f, False) for f in train] + [(f, True) for f in test]:
        base = Path(f["file_path"]).name
        if base not in by_base:
            raise KeyError(f"{base} is in transforms.json but not in dslr/colmap/images.txt")
        frames.append({"name": Path(base).stem, "T_wc": by_base[base], "rgb": src_dir / base,
                       "depth": None, "test": is_test})
    return K, maps, int(tf["w"]), int(tf["h"]), frames


def build_eval_scene(scannetpp: Path, scene: str, out: Path, device: str = "iphone",
                     max_frames: int | None = 300, test_every: int = 8,
                     drop_bad: bool = True, n_check: int = 8) -> list[dict]:
    """Write <out>/eval_scene for one ScanNet++ scene. Returns the alignment report."""
    import cv2

    sd = Path(scannetpp) / "data" / scene
    es = Path(out) / "eval_scene"
    if es.exists():
        shutil.rmtree(es)
    (es / "images").mkdir(parents=True)
    (es / "depth").mkdir()
    shutil.copyfile(sd / "scans" / "mesh_aligned_0.05.ply", es / "mesh.ply")
    v, f = ds.read_ply_mesh(es / "mesh.ply")
    prov = {"scannetpp_scene": scene, "device": device, "pose_source": f"{device}/colmap/images.txt",
            "built_with": "lab1/prepare_scannetpp.py"}

    if device == "iphone":
        K, dist, W, H, frames = _iphone_frames(sd, max_frames, test_every)
        rgb_maps, shift = opencv_undistortion(K, dist, W, H)
        undistort = shift >= 0.5
        d_maps = None
        prov.update(depth_source="iPhone LiDAR (iphone/depth)", undistorted=bool(undistort),
                    max_undistortion_shift_px=round(shift, 3), colmap_distortion=dist.tolist())
        for fr in frames:
            dst = es / "images" / f"{fr['name']}.jpg"
            if undistort:
                img = cv2.remap(cv2.imread(str(fr["rgb"])), *rgb_maps, interpolation=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT_101)
                cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                shutil.copyfile(fr["rgb"], dst)
            depth = cv2.imread(str(fr["depth"]), cv2.IMREAD_UNCHANGED)
            if undistort:
                if d_maps is None:
                    h, w = depth.shape
                    Kd = ds.scale_intrinsics(K, (W, H), (w, h))
                    d_maps, _ = opencv_undistortion(Kd, dist, w, h)
                depth = cv2.remap(depth, *d_maps, interpolation=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            cv2.imwrite(str(es / "depth" / f"{fr['name']}.png"), depth.astype(np.uint16))
    elif device == "dslr":
        K, maps, W, H, frames = _dslr_frames(sd, max_frames, drop_bad)
        prov.update(depth_source="RENDERED from mesh.ply (the DSLR has no depth sensor)",
                    undistorted_here=maps is not None)
        renderer = MeshDepth(v, f)
        for fr in frames:
            dst = es / "images" / f"{fr['name']}.JPG"
            if maps is None:
                shutil.copyfile(fr["rgb"], dst)
            else:
                img = cv2.remap(cv2.imread(str(fr["rgb"])), *maps, interpolation=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT_101)
                cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            _write_depth_png(es / "depth" / f"{fr['name']}.png", renderer.render(K, W, H, fr["T_wc"]))
    else:
        raise ValueError(f"device must be 'iphone' or 'dslr', got {device!r}")

    cams = {"K": K.tolist(), "width": W, "height": H, "depth_scale": 1000.0,
            "frames": [{"name": fr["name"], "T_wc": np.asarray(fr["T_wc"]).tolist()} for fr in frames],
            "train": [fr["name"] for fr in frames if not fr["test"]],
            "test": [fr["name"] for fr in frames if fr["test"]]}
    (es / "cameras.json").write_text(json.dumps(cams, indent=1))
    prov.update(n_train=len(cams["train"]), n_test=len(cams["test"]))

    scene_obj = ds.load_eval_scene(out)
    report = scene_obj.check_alignment(n_views=n_check)
    prov["alignment_check"] = report
    (es / "provenance.json").write_text(json.dumps(prov, indent=1))
    return report


# --------------------------------------------------------------------------- #
# segmentation
# --------------------------------------------------------------------------- #
def _read_list(p: Path) -> list[str]:
    return [ln.strip() for ln in Path(p).read_text().splitlines() if ln.strip()]


def build_segmentation(pth_dir: Path, out: Path, classes: Path, splits: dict[str, list[str]],
                       limits: dict[str, int | None], exclude: set[str]) -> dict[str, int]:
    """Convert the toolbox's <scene>.pth files to segmentation/<split>/<scene>.npz."""
    seg = Path(out) / "segmentation"
    n_classes = len(_read_list(classes))
    seg.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(classes, seg / "classes.txt")
    counts = {}
    for split, ids in splits.items():
        ids = sorted(i for i in ids if i not in exclude)
        lim = limits.get(split)
        if lim and len(ids) > lim:
            ids = [ids[i] for i in np.round(np.linspace(0, len(ids) - 1, lim)).astype(int)]
        d = seg / split
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
        for sid in ids:
            s = ds.load_seg_scene(Path(pth_dir) / f"{sid}.pth")
            if s.segment.max(initial=-1) >= n_classes:
                raise ValueError(f"{sid}: label {s.segment.max()} >= {n_classes} classes in {classes}; "
                                 f"run the toolbox with labels_path pointing at this class list")
            np.savez_compressed(d / f"{sid}.npz", coord=s.coord, color=s.color,
                                segment=s.segment.astype(np.int16))
        counts[split] = len(ids)
    return counts


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eval-scene", help="build <out>/eval_scene from one scene")
    e.add_argument("--scannetpp", type=Path, required=True, help="ScanNet++ root (holds data/, splits/)")
    e.add_argument("--scene", required=True)
    e.add_argument("--device", choices=["iphone", "dslr"], default="iphone")
    e.add_argument("--out", type=Path, default=Path("data/lab1"))
    e.add_argument("--max-frames", type=int, default=300,
                   help="iPhone: frames kept, evenly spaced; DSLR: training views kept (0 = all)")
    e.add_argument("--test-every", type=int, default=8, help="iPhone: hold out every k-th frame")
    e.add_argument("--keep-bad", action="store_true", help="DSLR: keep frames ScanNet++ flags is_bad")

    s = sub.add_parser("segmentation", help="build <out>/segmentation from toolbox .pth files")
    s.add_argument("--scannetpp", type=Path, required=True)
    s.add_argument("--pth-dir", type=Path, required=True,
                   help="output of the toolbox's semantic/prep/prepare_training_data.py")
    s.add_argument("--out", type=Path, default=Path("data/lab1"))
    s.add_argument("--classes", type=Path, help="default: metadata/semantic_benchmark/top100.txt")
    s.add_argument("--train-list", type=Path, help="default: splits/nvs_sem_train.txt")
    s.add_argument("--val-list", type=Path, help="default: splits/nvs_sem_val.txt")
    s.add_argument("--max-train", type=int)
    s.add_argument("--max-val", type=int)
    s.add_argument("--exclude", nargs="*", default=[], help="scene ids to leave out")
    a = ap.parse_args()

    if a.cmd == "eval-scene":
        report = build_eval_scene(a.scannetpp, a.scene, a.out, a.device, a.max_frames or None,
                                  a.test_every, drop_bad=not a.keep_bad)
        print(f"wrote {a.out / 'eval_scene'}")
        for r in report:
            print(f"  [{'ok' if r['ok'] else 'FAIL':>4}] {r['name']:<16} median |depth - mesh| "
                  f"{100 * r['median_abs_error_m']:7.2f} cm, within 5 cm {100 * r['frac_within_tol']:5.1f}%")
        if not all(r["ok"] for r in report):
            print("depth and mesh disagree: poses, intrinsics or depth are not consistent", file=sys.stderr)
            return 1
        if a.device == "dslr":
            print("note: DSLR depth is rendered from the mesh, so the 'sensor' geometry IS the ground truth")
        return 0

    root = a.scannetpp
    classes = a.classes or root / "metadata" / "semantic_benchmark" / "top100.txt"
    splits = {"train": _read_list(a.train_list or root / "splits" / "nvs_sem_train.txt"),
              "val": _read_list(a.val_list or root / "splits" / "nvs_sem_val.txt")}
    exclude = set(a.exclude)
    prov = a.out / "eval_scene" / "provenance.json"
    if prov.exists():
        exclude.add(json.loads(prov.read_text())["scannetpp_scene"])
        print(f"excluding the evaluation scene from Part B: {sorted(exclude)}")
    counts = build_segmentation(a.pth_dir, a.out, classes, splits,
                                {"train": a.max_train, "val": a.max_val}, exclude)
    print(f"wrote {a.out / 'segmentation'}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
