"""Lab 1 data loading -- PROVIDED.

Loading the dataset is bookkeeping, not an algorithm, so it is provided: every
student reads the same views, the same poses, and the same held-out split.
``lab1/DATA.md`` is the walk-through (which array goes with which intrinsics,
and the conventions that cost points); ``python scripts/check_data.py --data
data/lab1`` checks an unpacked release end to end.

Expected layout of the released subset (what ``fetch_data.py`` unpacks)::

    <data>/
      segmentation/                        Part B
        classes.txt                        one class name per line; line i = label i
        train/<scene>.npz | <scene>.pth    one labelled point cloud per scene
        val/<scene>.npz | <scene>.pth
      eval_scene/                          Parts C, D, E
        cameras.json                       intrinsics, poses, train/test split
        images/<name>.png|jpg              undistorted (pinhole) RGB, width x height
        depth/<name>.png                   uint16 depth, 0 = no return
        mesh.ply                           ground-truth mesh, world frame, metres

SEGMENTATION FILES. A scene is three arrays of one length N: coordinates (N, 3)
in metres, colours (N, 3) uint8, labels (N,) int with negative = ignore. The
first key set present wins:

    coord / color / segment                            the course's .npz
    sampled_coords / sampled_colors / sampled_labels   ScanNet++ toolbox .pth
    vtx_coords / vtx_colors / vtx_labels               toolbox .pth, sampling off

The toolbox (semantic/prep/prepare_training_data.py) samples points uniformly
on the mesh and keeps only the ``sampled_*`` arrays; ScanNet++ warns that mesh
vertices are not a uniform sample of the surface, so ``sampled_*`` is preferred
when both are present. Float colours in [0, 1] (the toolbox stores Open3D's)
become uint8. A label array of shape (N, k), as Pointcept's ScanNet++ export
writes it, is reduced to its column 0, where Pointcept puts the label of the
smallest overlapping instance. (The toolbox's own multilabel option keeps
annotation order instead, so build a release from its default single-label
output.) ScanNet++'s ignore label is -100, which every metric here drops
because it is negative.

``cameras.json``::

    {
      "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],    pinhole intrinsics of the RGB images
      "width": W, "height": H,                       RGB size in pixels
      "depth_scale": 1000.0,                         raw depth units per metre (mm)
      "frames": [{"name": "frame_000", "T_wc": [[...4x4...]]}, ...],
      "train": ["frame_000", ...],                   views a method may see
      "test":  ["frame_007", ...]                    held-out views (C1)
    }

DEPTH RESOLUTION. The depth image may be smaller than the RGB. ScanNet++'s
iPhone LiDAR depth is 256x192 against 1920x1440 RGB, registered to the same
view, and ScanNet++ prescribes the RGB intrinsics scaled to the depth size.
``K`` belongs to ``image()``; :meth:`EvalScene.depth_intrinsics` belongs to
``depth()``. Pass the latter wherever a function takes a depth image and
intrinsics together (the TSDF baseline, your own back-projection).

CAMERA CONVENTION. ``T_wc`` maps camera-frame points into the world, as
everywhere in this course, and the camera axes are OpenCV's: x right, y down,
z forward -- the axes ``rob498.io3d.depth_to_points`` assumes. The world is the
frame of ``mesh.ply`` (ScanNet++'s laser scan), in metres.

ScanNet++ ships two pose files per capture and only one of them is in that
world. ``colmap/images.txt`` is aligned with the laser scan (ScanNet++: "use this
if you want to do 2D-3D matching between the provided mesh"), and
``lab1/prepare_scannetpp.py`` builds the release from it. ``nerfstudio/
transforms.json`` is written by instant-ngp's colmap2nerf conversion, which
flips the camera axes to OpenGL AND rotates the world (swaps x and y, negates
z). :func:`cameras_from_nerfstudio` undoes both; before this was fixed it undid
only the first, which leaves every camera rotated 180 degrees away from the
mesh.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rob498.io3d import depth_to_points, sample_mesh
from rob498.se3 import is_valid_rotation, transform_points

# OpenGL camera axes (x right, y up, z backward) -> OpenCV (x right, y down, z forward).
# The same matrix converts back: it is its own inverse.
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])

# The world rotation in ScanNet++'s nerfstudio/transforms.json. The toolbox
# writes the file with (common/utils/nerfstudio.py, convert_frames)
#     c2w[0:3, 1:3] *= -1          # OpenCV camera axes -> OpenGL
#     c2w = c2w[[1, 0, 2, 3], :]   # swap world x and y
#     c2w[2, :] *= -1              # negate world z
# so transform_matrix = SCANNETPP_NERFSTUDIO_WORLD @ T_wc @ GL_TO_CV, where T_wc
# is the COLMAP pose in the mesh frame. This is a 180-degree rotation about
# (1, 1, 0) and is its own inverse.
SCANNETPP_NERFSTUDIO_WORLD = np.array([[0.0, 1.0, 0.0, 0.0],
                                       [1.0, 0.0, 0.0, 0.0],
                                       [0.0, 0.0, -1.0, 0.0],
                                       [0.0, 0.0, 0.0, 1.0]])

# (coordinates, colours, labels) key sets, in order of preference.
_KEY_SETS = (
    ("coord", "color", "segment"),
    ("sampled_coords", "sampled_colors", "sampled_labels"),
    ("vtx_coords", "vtx_colors", "vtx_labels"),
    ("points", "colors", "labels"),
    ("xyz", "rgb", "semantic_gt"),
)


# --------------------------------------------------------------------------- #
# Part B: segmentation scenes
# --------------------------------------------------------------------------- #
@dataclass
class SegScene:
    """One labelled point cloud. ``segment`` < 0 means ignore."""

    name: str
    coord: np.ndarray           # (N, 3) float32, metres
    color: np.ndarray           # (N, 3) uint8
    segment: np.ndarray         # (N,) int64

    def __len__(self) -> int:
        return len(self.coord)


def _pick_arrays(d, path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    for keys in _KEY_SETS:
        if all(k in d for k in keys):
            return tuple(np.asarray(d[k]) for k in keys)
    # Mixed names from an older export: take each array from any key set.
    out = []
    for pos, what in enumerate(("coordinate", "colour", "label")):
        aliases = [ks[pos] for ks in _KEY_SETS]
        hit = next((k for k in aliases if k in d), None)
        if hit is None:
            raise KeyError(f"{path}: no {what} array; looked for {aliases}, "
                           f"found {sorted(map(str, d.keys()))}")
        out.append(np.asarray(d[hit]))
    return tuple(out)


def load_seg_scene(path: str | Path) -> SegScene:
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
    elif path.suffix == ".pth":
        import torch

        d = torch.load(path, map_location="cpu", weights_only=False)
    else:
        raise ValueError(f"unsupported segmentation file {path}")
    coord, color, segment = _pick_arrays(d, path)
    coord = coord.astype(np.float32)
    if color.dtype != np.uint8:                      # the toolbox stores [0, 1] floats
        color = np.clip(color * (255.0 if color.max() <= 1.0 else 1.0), 0, 255)
    color = color[:, :3]
    if segment.ndim == 2 and segment.shape[0] == len(coord):
        segment = segment[:, 0]                      # (N, k) multilabel: primary label
    segment = segment.astype(np.int64).reshape(-1)
    if not (len(coord) == len(color) == len(segment)):
        raise ValueError(f"{path}: length mismatch {len(coord)}/{len(color)}/{len(segment)}")
    return SegScene(path.stem, coord, color.astype(np.uint8), segment)


def load_segmentation_split(data_root: str | Path, split: str) -> list[SegScene]:
    """All scenes of one split (``"train"`` or ``"val"``), sorted by name.

    Raises if a label is outside ``classes.txt`` -- the sign of a class list
    and labels taken from different label sets (ScanNet++'s top-100 benchmark
    classes versus its full ``semantic_classes.txt``).
    """
    d = Path(data_root) / "segmentation" / split
    files = sorted([*d.glob("*.npz"), *d.glob("*.pth")])
    if not files:
        raise FileNotFoundError(f"no .npz or .pth scenes in {d}")
    scenes = [load_seg_scene(f) for f in files]
    if (Path(data_root) / "segmentation" / "classes.txt").exists():
        n = len(load_class_names(data_root))
        for s in scenes:
            top = int(s.segment.max(initial=-1))
            if top >= n:
                raise ValueError(f"{s.name}: label {top}, but classes.txt lists {n} classes "
                                 f"(labels 0..{n - 1}); the labels and the class list do not match")
    return scenes


def load_class_names(data_root: str | Path) -> list[str]:
    path = Path(data_root) / "segmentation" / "classes.txt"
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


# --------------------------------------------------------------------------- #
# Parts C-E: the evaluation scene
# --------------------------------------------------------------------------- #
def scale_intrinsics(K: np.ndarray, src_size: tuple[int, int],
                     dst_size: tuple[int, int]) -> np.ndarray:
    """Intrinsics for the same view resampled from ``src_size`` to ``dst_size``
    (both (width, height)), pixel centres aligned as ``cv2.resize`` aligns them.

    In the integer-pixel-centre convention of ``depth_to_points``, a resize by
    ``s`` maps pixel u to ``(u + 0.5) s - 0.5``, so ``fx' = s fx`` and
    ``cx' = (cx + 0.5) s - 0.5`` -- not ``s cx``, which drifts by up to half a
    pixel.
    """
    sx, sy = dst_size[0] / src_size[0], dst_size[1] / src_size[1]
    K = np.asarray(K, dtype=float)
    out = K.copy()
    out[0, 0], out[0, 1], out[1, 1] = K[0, 0] * sx, K[0, 1] * sx, K[1, 1] * sy
    out[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    out[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return out


@dataclass
class EvalScene:
    """Posed RGB-D views of the evaluation scene plus its ground-truth mesh."""

    root: Path
    K: np.ndarray                         # (3, 3), for the RGB images
    width: int
    height: int
    depth_scale: float
    names: list[str]                      # every frame, in file order
    T_wc: dict[str, np.ndarray]           # name -> (4, 4), OpenCV camera axes
    train: list[str]
    test: list[str]
    _mesh: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    _depth_hw: dict[str, tuple[int, int]] = field(default_factory=dict, repr=False)

    # -- per-view access ---------------------------------------------------- #
    def image_path(self, name: str) -> Path:
        for ext in (".png", ".jpg", ".jpeg", ".JPG", ".PNG", ".JPEG"):
            p = self.root / "images" / f"{name}{ext}"
            if p.exists():
                return p
        raise FileNotFoundError(f"no image for frame {name!r} in {self.root / 'images'}")

    def image(self, name: str, dtype=np.float32) -> np.ndarray:
        """(H, W, 3) RGB: float in [0, 1], or the raw 0-255 values if
        ``dtype=np.uint8`` (a quarter of the memory -- 300 full-size views are
        about 7 GB as float32)."""
        from PIL import Image

        with Image.open(self.image_path(name)) as im:
            arr = np.asarray(im.convert("RGB"))
        if arr.shape[:2] != (self.height, self.width):
            raise ValueError(f"image {name!r} is {arr.shape[1]}x{arr.shape[0]}, but cameras.json "
                             f"gives K for {self.width}x{self.height}")
        if np.dtype(dtype) == np.uint8:
            return arr
        return arr.astype(dtype) / 255.0

    def depth_path(self, name: str) -> Path:
        p = self.root / "depth" / f"{name}.png"
        if not p.exists():
            raise FileNotFoundError(f"no depth for frame {name!r}: {p}")
        return p

    def depth_raw(self, name: str) -> np.ndarray:
        """(h, w) raw depth in sensor units (divide by ``depth_scale`` for
        metres), at the DEPTH resolution, which may be smaller than the RGB."""
        from PIL import Image

        path = self.depth_path(name)
        with Image.open(path) as im:
            arr = np.asarray(im)
        if arr.ndim != 2 or arr.dtype == np.uint8:
            raise ValueError(f"{path}: expected a single-channel 16-bit PNG, got "
                             f"{arr.dtype} with shape {arr.shape}")
        self._depth_hw[name] = arr.shape
        return arr.astype(np.float32)

    def depth(self, name: str) -> np.ndarray:
        """(h, w) float32 depth in metres; 0 where there was no return.
        Its intrinsics are :meth:`depth_intrinsics`, not ``K``."""
        return self.depth_raw(name) / self.depth_scale

    def depths(self, names: list[str]) -> np.ndarray:
        """(V, h, w) depth in metres, e.g. for the TSDF baseline."""
        return np.stack([self.depth(n) for n in names])

    def depth_shape(self, name: str) -> tuple[int, int]:
        """(h, w) of the depth image, from the PNG header."""
        if name not in self._depth_hw:
            from PIL import Image

            with Image.open(self.depth_path(name)) as im:
                w, h = im.size
            self._depth_hw[name] = (h, w)
        return self._depth_hw[name]

    def depth_intrinsics(self, name: str | None = None) -> np.ndarray:
        """(3, 3) intrinsics of the DEPTH image of `name` (default: the first
        frame): ``K`` when depth and RGB are the same size, otherwise ``K``
        scaled to the depth size (:func:`scale_intrinsics`)."""
        h, w = self.depth_shape(self.names[0] if name is None else name)
        return scale_intrinsics(self.K, (self.width, self.height), (w, h))

    def pose(self, name: str) -> np.ndarray:
        return self.T_wc[name].copy()

    def poses(self, names: list[str]) -> np.ndarray:
        return np.stack([self.T_wc[n] for n in names])

    def images(self, names: list[str], dtype=np.float32) -> np.ndarray:
        return np.stack([self.image(n, dtype=dtype) for n in names])

    def image_paths(self, names: list[str]) -> list[Path]:
        return [self.image_path(n) for n in names]

    # -- ground truth ------------------------------------------------------- #
    def gt_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """(vertices (V, 3), faces (F, 3)) of the ground-truth mesh."""
        if self._mesh is None:
            self._mesh = read_ply_mesh(self.root / "mesh.ply")
        return self._mesh

    def gt_points(self, n: int = 200_000, seed: int = 0) -> np.ndarray:
        """Area-weighted surface samples of the GT mesh -- what the metrics take."""
        v, f = self.gt_mesh()
        return sample_mesh(v, f, n_points=n, seed=seed)

    def bounds(self, pad: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        v, _ = self.gt_mesh()
        return v.min(axis=0) - pad, v.max(axis=0) + pad

    # -- sensor geometry ---------------------------------------------------- #
    def fused_points(self, names: list[str] | None = None, stride: int = 2,
                     max_depth: float = 8.0, voxel: float | None = 0.01
                     ) -> tuple[np.ndarray, np.ndarray]:
        """World-frame points and uint8 colours back-projected from the depth of
        `names` (default: the training views). This is the SENSOR's geometry --
        what the segmenter and the TSDF see -- not the ground truth.

        `stride` subsamples the depth image; each point takes the colour of the
        RGB pixel that sees the same ray, whatever the depth resolution."""
        names = self.train if names is None else names
        pts, cols = [], []
        for n in names:
            d = self.depth_raw(n)
            h, w = d.shape
            K = self.depth_intrinsics(n)
            K[:2] /= stride                 # strided pixel u' is full pixel s u'
            p, pix = depth_to_points(d[::stride, ::stride], K,
                                     depth_scale=self.depth_scale, max_depth=max_depth)
            uv = pix * stride               # depth pixel -> RGB pixel, centres aligned
            u = np.clip(np.rint((uv[:, 0] + 0.5) * self.width / w - 0.5), 0, self.width - 1)
            v = np.clip(np.rint((uv[:, 1] + 0.5) * self.height / h - 0.5), 0, self.height - 1)
            img = self.image(n)
            pts.append(transform_points(self.T_wc[n], p))
            cols.append((img[v.astype(int), u.astype(int)] * 255).astype(np.uint8))
        pts = np.concatenate(pts) if pts else np.zeros((0, 3))
        cols = np.concatenate(cols) if cols else np.zeros((0, 3), np.uint8)
        if voxel and len(pts):
            key = np.floor(pts / voxel).astype(np.int64)
            _, first = np.unique(key, axis=0, return_index=True)
            pts, cols = pts[first], cols[first]
        return pts, cols

    # -- consistency -------------------------------------------------------- #
    def check_alignment(self, names: list[str] | None = None, n_views: int = 6,
                        tol_m: float = 0.05) -> list[dict]:
        """Compare each view's depth image with the depth the GT mesh predicts
        from the same pose and intrinsics.

        Poses, intrinsics, depth units and mesh are mutually consistent exactly
        when these agree, so this is the end-to-end test of a release, and of
        your own loading code if you write any. Real LiDAR should agree to
        about a centimetre (ScanNet++ kept only the iPhone frames whose depth
        agrees with the laser scan), and rendered depth to the millimetre; a
        pose in the wrong frame gives tens of centimetres or more. Returns one
        dict per view; ``ok`` is median |error| < `tol_m`.
        """
        import open3d as o3d

        if names is None:
            idx = np.linspace(0, len(self.names) - 1, min(n_views, len(self.names)))
            names = [self.names[int(round(i))] for i in idx]
        v, f = self.gt_mesh()
        tm = o3d.t.geometry.TriangleMesh()
        tm.vertex.positions = o3d.core.Tensor(np.asarray(v, np.float32))
        tm.triangle.indices = o3d.core.Tensor(np.asarray(f, np.int32))
        rc = o3d.t.geometry.RaycastingScene()
        rc.add_triangles(tm)
        out = []
        for n in names:
            d = self.depth(n)
            h, w = d.shape
            K = self.depth_intrinsics(n)
            uu, vv = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
            dirs = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1],
                             np.ones_like(uu)], -1).reshape(-1, 3)   # z = 1: t_hit is z-depth
            T = self.T_wc[n]
            dw = dirs @ T[:3, :3].T
            rays = np.hstack([np.broadcast_to(T[:3, 3], dw.shape), dw]).astype(np.float32)
            t = rc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(h, w)
            has = d > 0
            both = has & np.isfinite(t)
            err = np.abs(d[both] - t[both])
            med = float(np.median(err)) if err.size else float("inf")
            out.append({"name": n, "n_depth_pixels": int(has.sum()),
                        "median_abs_error_m": med,
                        "frac_within_tol": float((err < tol_m).mean()) if err.size else 0.0,
                        "frac_no_mesh_hit": float((has & ~np.isfinite(t)).sum() / max(has.sum(), 1)),
                        "ok": med < tol_m})
        return out


def load_eval_scene(data_root: str | Path) -> EvalScene:
    root = Path(data_root) / "eval_scene"
    meta = json.loads((root / "cameras.json").read_text())
    K = np.asarray(meta["K"], dtype=float)
    if K.shape != (3, 3) or not np.allclose(K[2], [0, 0, 1]) or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError(f"cameras.json: K must be [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], got {K.tolist()}")
    names, T = [], {}
    for fr in meta["frames"]:
        n = fr["name"]
        M = np.asarray(fr["T_wc"], dtype=float)
        if M.shape != (4, 4):
            raise ValueError(f"frame {n}: T_wc must be 4x4, got {M.shape}")
        if not (np.allclose(M[3], [0, 0, 0, 1]) and is_valid_rotation(M[:3, :3], tol=1e-4)):
            raise ValueError(f"frame {n}: T_wc is not a rigid transform (its rotation block is not "
                             f"orthonormal with determinant +1). A scaled or mirrored pose cannot be "
                             f"camera-to-world in metres with OpenCV axes.")
        if n in T:
            raise ValueError(f"cameras.json lists frame {n!r} twice")
        names.append(n)
        T[n] = M
    train, test = list(meta["train"]), list(meta["test"])
    unknown = (set(train) | set(test)) - set(T)
    if unknown:
        raise ValueError(f"cameras.json: train/test name frames with no pose: {sorted(unknown)[:5]}")
    leak = set(train) & set(test)
    if leak:
        raise ValueError(f"cameras.json lists {sorted(leak)} as both train and test")
    if not train:
        raise ValueError("cameras.json: empty train split")
    return EvalScene(root=root, K=K, width=int(meta["width"]), height=int(meta["height"]),
                     depth_scale=float(meta.get("depth_scale", 1000.0)),
                     names=names, T_wc=T, train=train, test=test)


_PINHOLE_MODELS = {"PINHOLE", "SIMPLE_PINHOLE"}
_PERSPECTIVE_MODELS = {"OPENCV", "SIMPLE_RADIAL", "RADIAL", "FULL_OPENCV"}   # pinhole iff no distortion


def cameras_from_nerfstudio(transforms: dict, world: str | np.ndarray = "auto",
                            drop_bad: bool = False) -> dict:
    """Convert a nerfstudio ``transforms.json`` to ``cameras.json``.

    Three things separate a ``transform_matrix`` from this course's ``T_wc``:

    1. Camera axes. nerfstudio stores OpenGL axes; ``@ GL_TO_CV`` gives OpenCV's.
    2. World frame. ScanNet++'s files are written by instant-ngp's colmap2nerf
       conversion, which also rotates the world 180 degrees
       (:data:`SCANNETPP_NERFSTUDIO_WORLD`). Unless that is undone the cameras
       do not line up with ``mesh.ply``. ``world`` selects the correction:

       - ``"auto"`` (default): the inverse of the file's ``applied_transform``
         if it has one (nerfstudio's ns-process-data records its world change
         there), else ScanNet++'s rotation;
       - ``"scannetpp"``, or ``"none"`` for a file already in the mesh frame;
       - a (4, 4) matrix ``W``: ``T_wc = W @ transform_matrix @ GL_TO_CV``.

    3. Lens. Only a pinhole camera matches a pinhole ``K``. ScanNet++'s
       ``dslr/nerfstudio/transforms.json`` describes the fisheye
       ``resized_images`` and is refused; use ``transforms_undistorted.json``
       with ``resized_undistorted_images``.

    ``drop_bad`` skips frames ScanNet++ flags ``is_bad`` (blurry or heavily
    shadowed). ScanNet++ lists held-out views under ``test_frames``.

    Prefer ``lab1/prepare_scannetpp.py``, which takes poses from COLMAP, and
    whichever you use, confirm the result with ``scripts/check_data.py``: the
    poses are right when the depth images agree with the mesh.
    """
    model = str(transforms.get("camera_model", "PINHOLE")).upper()
    dist = {k: float(transforms.get(k) or 0.0) for k in ("k1", "k2", "k3", "k4", "p1", "p2")}
    nonzero = {k: v for k, v in dist.items() if v != 0.0}
    if not (model in _PINHOLE_MODELS or (model in _PERSPECTIVE_MODELS and not nonzero)):
        raise ValueError(
            f"camera_model={model} with distortion {nonzero or 'none'}: these images are not "
            f"pinhole, so no K describes them. For ScanNet++ DSLR use "
            f"dslr/nerfstudio/transforms_undistorted.json with dslr/resized_undistorted_images "
            f"(the toolbox's dslr/undistort.py regenerates both).")

    if isinstance(world, str):
        if world == "auto" and "applied_transform" in transforms:
            A = np.eye(4)
            A[:3, :] = np.asarray(transforms["applied_transform"], dtype=float)[:3, :4]
            W = np.linalg.inv(A)
        elif world in ("auto", "scannetpp"):
            W = SCANNETPP_NERFSTUDIO_WORLD
        elif world == "none":
            W = np.eye(4)
        else:
            raise ValueError(f"world must be 'auto', 'scannetpp', 'none' or a 4x4 matrix, got {world!r}")
    else:
        W = np.asarray(world, dtype=float)
        if W.shape != (4, 4):
            raise ValueError(f"world must be 4x4, got {W.shape}")

    K = [[float(transforms["fl_x"]), 0.0, float(transforms["cx"])],
         [0.0, float(transforms["fl_y"]), float(transforms["cy"])],
         [0.0, 0.0, 1.0]]

    def conv(frames):
        out = []
        for fr in frames:
            if drop_bad and fr.get("is_bad", False):
                continue
            M = np.eye(4)
            M[:3, :] = np.asarray(fr["transform_matrix"], dtype=float)[:3, :4]
            out.append({"name": Path(fr["file_path"]).stem, "T_wc": (W @ M @ GL_TO_CV).tolist()})
        return out

    train = conv(transforms.get("frames", []))
    test = conv(transforms.get("test_frames", []))
    return {"K": K, "width": int(transforms["w"]), "height": int(transforms["h"]),
            "depth_scale": 1000.0, "frames": train + test,
            "train": [f["name"] for f in train], "test": [f["name"] for f in test]}


def read_ply_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a triangle mesh (vertices (V, 3) float64, faces (F, 3) int64)."""
    path = Path(path)
    try:
        import open3d as o3d

        m = o3d.io.read_triangle_mesh(str(path))
        v, f = np.asarray(m.vertices), np.asarray(m.triangles)
        if len(v) and len(f):
            return v.astype(float), f.astype(np.int64)
    except ImportError:
        pass
    from plyfile import PlyData

    ply = PlyData.read(str(path))
    vx = ply["vertex"]
    v = np.stack([vx["x"], vx["y"], vx["z"]], axis=1).astype(float)
    face = ply["face"]
    key = "vertex_indices" if "vertex_indices" in face.data.dtype.names else "vertex_index"
    f = np.stack(face[key]).astype(np.int64)
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"{path}: faces must be triangles, got shape {f.shape}")
    return v, f
