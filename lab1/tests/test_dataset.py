"""Regression tests for the provided data loaders (lab1/dataset.py) and the
release builder (lab1/prepare_scannetpp.py), written against ScanNet++'s own
file conventions. These test provided code, so nothing skips except for a
missing package.

    pytest lab1/tests/test_dataset.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
# Append, never prepend: test_contracts.py may have put ROB498_LAB1_IMPL ahead
# of lab1/, and reordering the path here would make it test the stubs instead.
for _p in (str(ROOT), str(ROOT / "lab1")):
    if _p not in sys.path:
        sys.path.append(_p)

import dataset as ds                                     # noqa: E402
from rob498 import se3                                   # noqa: E402
from rob498.io3d import write_ply_mesh                   # noqa: E402


def _rand_pose(rng):
    return se3.pose_from_rt(se3.quat_to_rot(rng.normal(size=4)), rng.normal(size=3))


# --------------------------------------------------------------------------- #
# Part B: segmentation files
# --------------------------------------------------------------------------- #
def _toolbox_arrays(n, prefix, rng):
    lab = rng.integers(-1, 7, n).astype(np.int16)
    lab[lab < 0] = -100
    return {f"{prefix}coords": rng.uniform(0, 4, (n, 3)),
            f"{prefix}colors": rng.integers(0, 256, (n, 3)) / 255.0,   # Open3D floats in [0, 1]
            f"{prefix}labels": lab,
            f"{prefix}num_labels": np.ones(n, np.int16),
            f"{prefix}instance_labels": np.full(n, -100, np.int16)}


def test_toolbox_pth_is_read_from_its_sampled_arrays(tmp_path):
    """ScanNet++'s semantic/prep/prepare_training_data.py keeps only sampled_* arrays."""
    torch = pytest.importorskip("torch")
    d = {"scene_id": "s0", **_toolbox_arrays(500, "sampled_", np.random.default_rng(0))}
    torch.save(d, tmp_path / "s0.pth")
    s = ds.load_seg_scene(tmp_path / "s0.pth")
    assert len(s) == 500 and s.coord.dtype == np.float32 and s.color.dtype == np.uint8
    assert np.array_equal(s.color, np.rint(d["sampled_colors"] * 255))
    assert np.array_equal(s.segment, d["sampled_labels"])


def test_sampled_points_are_preferred_over_mesh_vertices(tmp_path):
    rng = np.random.default_rng(1)
    np.savez(tmp_path / "s1.npz", **_toolbox_arrays(300, "vtx_", rng), **_toolbox_arrays(700, "sampled_", rng))
    assert len(ds.load_seg_scene(tmp_path / "s1.npz")) == 700


def test_multilabel_segment_keeps_the_first_column(tmp_path):
    """(N, k) labels: the toolbox's multilabel option and Pointcept's ScanNet++ export."""
    rng = np.random.default_rng(2)
    seg = rng.integers(-1, 5, (400, 3))
    np.savez(tmp_path / "s2.npz", coord=rng.normal(size=(400, 3)),
             color=rng.integers(0, 256, (400, 3), dtype=np.uint8), segment=seg)
    assert np.array_equal(ds.load_seg_scene(tmp_path / "s2.npz").segment, seg[:, 0])


def test_labels_outside_the_class_list_are_rejected(tmp_path):
    seg_dir = tmp_path / "segmentation"
    (seg_dir / "train").mkdir(parents=True)
    (seg_dir / "classes.txt").write_text("wall\nfloor\nchair\n")
    np.savez(seg_dir / "train" / "s3.npz", coord=np.zeros((4, 3)), color=np.zeros((4, 3), np.uint8),
             segment=np.array([0, 1, 2, 5]))
    with pytest.raises(ValueError, match="classes.txt lists 3 classes"):
        ds.load_segmentation_split(tmp_path, "train")


# --------------------------------------------------------------------------- #
# Camera files
# --------------------------------------------------------------------------- #
def _scannetpp_transform_matrix(T_wc):
    """ScanNet++'s writer, common/utils/nerfstudio.py convert_frames, verbatim."""
    c2w = np.array(T_wc, dtype=float)
    c2w[0:3, 1:3] *= -1
    c2w = c2w[np.array([1, 0, 2, 3]), :]
    c2w[2, :] *= -1
    return c2w


def _transforms(matrices, **camera):
    t = {"fl_x": 500.0, "fl_y": 501.0, "cx": 320.0, "cy": 240.0, "w": 640, "h": 480,
         "camera_model": "PINHOLE", **camera}
    frames = [{"file_path": f"DSC{i:05d}.JPG", "transform_matrix": np.asarray(m).tolist()}
              for i, m in enumerate(matrices)]
    t["frames"], t["test_frames"] = frames[:-1], frames[-1:]
    return t


def test_cameras_from_nerfstudio_recovers_scannetpp_colmap_poses():
    """transforms.json -> T_wc must give back the COLMAP pose, which is what the mesh is in."""
    rng = np.random.default_rng(0)
    T = [_rand_pose(rng) for _ in range(5)]
    cams = ds.cameras_from_nerfstudio(_transforms([_scannetpp_transform_matrix(t) for t in T]))
    got = {f["name"]: np.asarray(f["T_wc"]) for f in cams["frames"]}
    for i, t in enumerate(T):
        assert np.allclose(got[f"DSC{i:05d}"], t, atol=1e-12)
    assert cams["test"] == ["DSC00004"] and len(cams["train"]) == 4


def test_cameras_from_nerfstudio_undoes_an_applied_transform():
    """nerfstudio's own colmap_to_json records its world change as applied_transform."""
    T = _rand_pose(np.random.default_rng(1))
    c2w = T.copy()
    c2w[0:3, 1:3] *= -1
    c2w = c2w[np.array([0, 2, 1, 3]), :]
    c2w[2, :] *= -1
    applied = np.eye(4)[:3, :][np.array([0, 2, 1]), :]
    applied[2, :] *= -1
    tf = _transforms([c2w, c2w])
    tf["applied_transform"] = applied.tolist()
    assert np.allclose(ds.cameras_from_nerfstudio(tf)["frames"][0]["T_wc"], T, atol=1e-12)


def test_cameras_from_nerfstudio_refuses_a_distorted_camera():
    m = [np.eye(4), np.eye(4)]
    with pytest.raises(ValueError, match="not pinhole"):
        ds.cameras_from_nerfstudio(_transforms(m, camera_model="OPENCV_FISHEYE",
                                               k1=0.03, k2=-0.01, k3=0.0, k4=0.0))
    with pytest.raises(ValueError, match="not pinhole"):        # a fisheye with zero k is still a fisheye
        ds.cameras_from_nerfstudio(_transforms(m, camera_model="OPENCV_FISHEYE", k1=0.0))
    # transforms_undistorted.json: PINHOLE, k1..k4 set to 0.0 by dslr/undistort.py
    ds.cameras_from_nerfstudio(_transforms(m, k1=0.0, k2=0.0, k3=0.0, k4=0.0))


def test_scale_intrinsics_matches_a_pixel_centre_aligned_resize():
    K = np.array([[1450.0, 0, 959.3], [0, 1449.0, 721.6], [0, 0, 1]])
    Kd = ds.scale_intrinsics(K, (1920, 1440), (256, 192))      # ScanNet++ iPhone RGB -> LiDAR
    p = np.random.default_rng(0).uniform([-1, -1, 1], [1, 1, 4], (50, 3))
    uv = p[:, :2] / p[:, 2:] * np.diag(K)[:2] + K[:2, 2]
    uvd = p[:, :2] / p[:, 2:] * np.diag(Kd)[:2] + Kd[:2, 2]
    assert np.allclose(uvd, (uv + 0.5) * (256 / 1920) - 0.5)


def _cams(**over):
    c = {"K": [[100.0, 0, 50], [0, 100.0, 40], [0, 0, 1]], "width": 100, "height": 80,
         "frames": [{"name": "a", "T_wc": np.eye(4).tolist()}, {"name": "b", "T_wc": np.eye(4).tolist()}],
         "train": ["a"], "test": ["b"]}
    c.update(over)
    return c


@pytest.mark.parametrize("over, match", [
    ({"frames": [{"name": "a", "T_wc": (2 * np.eye(4)).tolist()}, {"name": "b", "T_wc": np.eye(4).tolist()}]},
     "not a rigid transform"),
    ({"train": ["a", "c"]}, "no pose"),
    ({"train": ["a", "b"]}, "both train and test"),
])
def test_load_eval_scene_rejects_inconsistent_cameras(tmp_path, over, match):
    (tmp_path / "eval_scene").mkdir()
    (tmp_path / "eval_scene" / "cameras.json").write_text(json.dumps(_cams(**over)))
    with pytest.raises(ValueError, match=match):
        ds.load_eval_scene(tmp_path)


def test_image_size_must_match_the_intrinsics(tmp_path):
    from PIL import Image

    (tmp_path / "eval_scene" / "images").mkdir(parents=True)
    (tmp_path / "eval_scene" / "cameras.json").write_text(json.dumps(_cams()))
    Image.fromarray(np.zeros((80, 120, 3), np.uint8)).save(tmp_path / "eval_scene" / "images" / "a.png")
    scene = ds.load_eval_scene(tmp_path)
    with pytest.raises(ValueError, match="gives K for 100x80"):
        scene.image("a")


# --------------------------------------------------------------------------- #
# Evaluation scene geometry (needs Open3D for ray casting)
# --------------------------------------------------------------------------- #
def _room():
    """A 4 x 3 x 2.5 m room with a table, as (vertices, faces)."""
    def box(lo, hi):
        v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
        f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        return v, f
    v1, f1 = box((0, 0, 0), (4, 3, 2.5))
    v2, f2 = box((1.5, 1.0, 0), (2.5, 2.0, 0.75))
    return np.vstack([v1, v2]), np.vstack([f1, f2 + 8])


def _raycast(v, f, T, dirs_cam):
    o3d = pytest.importorskip("open3d")
    tm = o3d.t.geometry.TriangleMesh()
    tm.vertex.positions = o3d.core.Tensor(v.astype(np.float32))
    tm.triangle.indices = o3d.core.Tensor(f.astype(np.int32))
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(tm)
    d = dirs_cam @ T[:3, :3].T
    t = sc.cast_rays(o3d.core.Tensor(np.hstack([np.broadcast_to(T[:3, 3], d.shape), d]).astype(np.float32)))
    t = t["t_hit"].numpy()
    return np.where(np.isfinite(t), t, 0.0)                   # z-depth: dirs have unit z


def _pinhole_dirs(K, w, h):
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)


def _look_at(c, t):
    c, t = np.asarray(c, float), np.asarray(t, float)
    z = (t - c) / np.linalg.norm(t - c)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return se3.pose_from_rt(np.stack([x, np.cross(z, x), z], 1), c)


def _cameras_in_room(n):
    for i in range(n):
        th = 2 * np.pi * i / n
        yield i, _look_at((2 + 1.2 * np.cos(th), 1.5 + 0.8 * np.sin(th), 1.4),
                          (2 - 0.5 * np.cos(th), 1.5 - 0.4 * np.sin(th), 0.5))


def _resized_K(K, src, dst):
    """Reference intrinsics for a pixel-centre-aligned resize (independent of dataset.py)."""
    a, b = dst[0] / src[0], dst[1] / src[1]
    return np.array([[K[0, 0] * a, 0, (K[0, 2] + 0.5) * a - 0.5],
                     [0, K[1, 1] * b, (K[1, 2] + 0.5) * b - 0.5], [0, 0, 1.0]])


def _write_eval_scene(root, rgb_size=(160, 120), depth_size=(40, 30), n=6):
    """eval_scene/ whose depth is smaller than its RGB, as with ScanNet++ iPhone LiDAR."""
    from PIL import Image

    v, f = _room()
    es = root / "eval_scene"
    (es / "images").mkdir(parents=True)
    (es / "depth").mkdir()
    write_ply_mesh(es / "mesh.ply", v, f)
    (W, H), (w, h) = rgb_size, depth_size
    K = np.array([[0.9 * W, 0, (W - 1) / 2], [0, 0.9 * W, (H - 1) / 2], [0, 0, 1.0]])
    Kd = _resized_K(K, rgb_size, depth_size)
    frames = []
    for i, T in _cameras_in_room(n):
        name = f"frame_{i:03d}"
        z = _raycast(v, f, T, _pinhole_dirs(Kd, w, h)).reshape(h, w)
        Image.fromarray(np.rint(z * 1000).astype(np.uint16)).save(es / "depth" / f"{name}.png")
        Image.fromarray(np.full((H, W, 3), 128, np.uint8)).save(es / "images" / f"{name}.png")
        frames.append({"name": name, "T_wc": T.tolist()})
    cams = {"K": K.tolist(), "width": W, "height": H, "depth_scale": 1000.0, "frames": frames,
            "train": [fr["name"] for fr in frames[:-1]], "test": [frames[-1]["name"]]}
    (es / "cameras.json").write_text(json.dumps(cams))
    return v, f, cams


def test_depth_smaller_than_rgb_backprojects_onto_the_mesh(tmp_path):
    o3d = pytest.importorskip("open3d")
    v, f, _ = _write_eval_scene(tmp_path)
    scene = ds.load_eval_scene(tmp_path)
    assert scene.depth(scene.names[0]).shape == (30, 40)
    pts, cols = scene.fused_points(stride=1, voxel=None)
    assert len(pts) == len(cols) > 1000
    tm = o3d.t.geometry.TriangleMesh()
    tm.vertex.positions = o3d.core.Tensor(v.astype(np.float32))
    tm.triangle.indices = o3d.core.Tensor(f.astype(np.int32))
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(tm)
    dist = sc.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()
    assert np.median(dist) < 0.003, "depth back-projected with the RGB intrinsics lands off the mesh"


def test_check_alignment_catches_poses_in_the_wrong_world_frame(tmp_path):
    pytest.importorskip("open3d")
    _, _, cams = _write_eval_scene(tmp_path)
    assert all(r["ok"] for r in ds.load_eval_scene(tmp_path).check_alignment())
    for fr in cams["frames"]:          # the old cameras_from_nerfstudio's output
        fr["T_wc"] = (ds.SCANNETPP_NERFSTUDIO_WORLD @ np.asarray(fr["T_wc"])).tolist()
    (tmp_path / "eval_scene" / "cameras.json").write_text(json.dumps(cams))
    rep = ds.load_eval_scene(tmp_path).check_alignment()
    assert not any(r["ok"] for r in rep)


def test_read_ply_mesh_without_open3d(tmp_path, monkeypatch):
    """ScanNet++'s mesh layout -- float xyz, uchar rgb, int vertex_indices -- via plyfile."""
    plyfile = pytest.importorskip("plyfile")
    v, f = _room()
    vert = np.empty(len(v), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vert["x"], vert["y"], vert["z"] = v.T
    vert["red"] = vert["green"] = vert["blue"] = 200
    face = np.empty(len(f), dtype=[("vertex_indices", "i4", (3,))])
    face["vertex_indices"] = f
    plyfile.PlyData([plyfile.PlyElement.describe(vert, "vertex"),
                     plyfile.PlyElement.describe(face, "face")]).write(str(tmp_path / "m.ply"))
    monkeypatch.setitem(sys.modules, "open3d", None)
    v2, f2 = ds.read_ply_mesh(tmp_path / "m.ply")
    assert np.allclose(v2, v) and np.array_equal(f2, f)


# --------------------------------------------------------------------------- #
# Release builder, on a minimal ScanNet++ scene
# --------------------------------------------------------------------------- #
def test_prepare_scannetpp_builds_an_aligned_iphone_scene(tmp_path):
    """COLMAP text model with OPENCV distortion, LiDAR depth smaller than RGB."""
    pytest.importorskip("open3d")
    cv2 = pytest.importorskip("cv2")
    from PIL import Image

    import prepare_scannetpp as prep

    v, f = _room()
    sd = tmp_path / "spp" / "data" / "sc0"
    for d in ("scans", "iphone/colmap", "iphone/rgb", "iphone/depth"):
        (sd / d).mkdir(parents=True)
    write_ply_mesh(sd / "scans" / "mesh_aligned_0.05.ply", v, f)
    (W, H), (w, h) = (192, 144), (64, 48)
    K = np.array([[150.0, 0, 95.7], [0, 150.0, 71.6], [0, 0, 1]])
    dist = np.array([0.08, -0.05, 0.001, -0.001])
    Kd = _resized_K(K, (W, H), (w, h))
    uv = np.stack(np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float)), -1).reshape(-1, 1, 2)
    n = cv2.undistortPointsIter(uv, Kd, dist, None, None,
                                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)).reshape(-1, 2)
    dirs = np.hstack([n, np.ones((len(n), 1))])                # rays of the DISTORTED depth pixels
    lines, poses = [], {}
    for i, T in _cameras_in_room(8):
        name = f"frame_{10 * i:06d}.jpg"
        z = _raycast(v, f, T, dirs).reshape(h, w)
        Image.fromarray(np.rint(z * 1000).astype(np.uint16)).save(sd / "iphone" / "depth" / f"frame_{10 * i:06d}.png")
        Image.fromarray(np.full((H, W, 3), 90, np.uint8)).save(sd / "iphone" / "rgb" / name)
        w2c = se3.inverse(T)
        q = se3.rot_to_quat(w2c[:3, :3])                       # (qx, qy, qz, qw); COLMAP is scalar-first
        lines.append(" ".join(map(str, [i + 1, q[3], q[0], q[1], q[2], *w2c[:3, 3], 1, name])) + "\n\n")
        poses[Path(name).stem] = T
    (sd / "iphone" / "colmap" / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n"
        + " ".join(map(str, [1, "OPENCV", W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dist])) + "\n")
    (sd / "iphone" / "colmap" / "images.txt").write_text("# Image list with two lines of data per image:\n"
                                                         + "".join(lines))
    rep = prep.build_eval_scene(tmp_path / "spp", "sc0", tmp_path / "lab1", device="iphone",
                                max_frames=None, test_every=4)
    assert all(r["ok"] for r in rep) and max(r["median_abs_error_m"] for r in rep) < 0.01
    scene = ds.load_eval_scene(tmp_path / "lab1")
    assert scene.test == ["frame_000020", "frame_000060"]
    for name, T in poses.items():
        assert np.allclose(scene.pose(name), T, atol=1e-9)
