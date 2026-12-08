"""Build Lab 1's eval_scene/ (Parts C, D, E) from a complete ScanNet++ scene.

The course archive that should contain eval_scene/ was never released, so we build
it in the layout lab1/dataset.py documents:

  eval_scene/cameras.json   via the PROVIDED dataset.cameras_from_nerfstudio on
                            dslr/nerfstudio/transforms_undistorted.json, minus the
                            frames ScanNet++ flags is_bad (blur) from the train split
  eval_scene/images/        symlinks to dslr/resized_undistorted_images/*.JPG
  eval_scene/masks/         symlinks to dslr/resized_undistorted_masks/*.png
  eval_scene/depth/         uint16 mm depth RENDERED from the GT mesh at each DSLR pose
                            (the DSLR has no depth sensor) -- z-depth, pixel centres
                            on integer coords, matching rob498.io3d.depth_to_points
  eval_scene/mesh.ply       symlink to scans/mesh_aligned_0.05.ply (GT, metres)

It also checks that the DSLR poses are registered to the mesh: the mesh's vertex
colours raycast from each pose must look like the photo (PSNR vs a pose-perturbed
control).

  python build_eval_scene.py --scene 39f36da05b --out $ROB498_DATA/eval_scene
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)
sys.path[:0] = [str(ROOT), str(ROOT / "lab1")]
from dataset import cameras_from_nerfstudio  # noqa: E402


def raycast(scene, K, T_wc, w, h):
    """z-depth (m, inf = miss), triangle ids, barycentrics for one view."""
    import open3d as o3d
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    d_w = d_cam.reshape(-1, 3) @ T_wc[:3, :3].T.astype(np.float32)    # z_cam = 1 => t_hit = z-depth
    o = np.broadcast_to(T_wc[:3, 3].astype(np.float32), d_w.shape)
    rays = o3d.core.Tensor(np.concatenate([o, d_w], 1).astype(np.float32))
    ans = scene.cast_rays(rays)
    return (ans["t_hit"].numpy().reshape(h, w), ans["primitive_ids"].numpy().reshape(h, w),
            ans["primitive_uvs"].numpy().reshape(h, w, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="39f36da05b")
    ap.add_argument("--spp", default=f"{DATA_ROOT}/scannet_plus_plus/data")
    ap.add_argument("--out", default=f"{DATA_ROOT}/eval_scene")
    ap.add_argument("--max-depth", type=float, default=65.0)
    args = ap.parse_args()
    import open3d as o3d

    src = Path(args.spp) / args.scene
    out = Path(args.out)
    for d in ("images", "masks", "depth"):
        (out / d).mkdir(parents=True, exist_ok=True)

    tf = json.loads((src / "dslr/nerfstudio/transforms_undistorted.json").read_text())
    n_all = len(tf["frames"])
    tf["frames"] = [f for f in tf["frames"] if not f.get("is_bad", False)]
    n_bad_test = sum(f.get("is_bad", False) for f in tf.get("test_frames", []))
    # Provided converter: GL -> CV camera axes AND (since course source b994896) the
    # nerfstudio world rotation (dataset.SCANNETPP_NERFSTUDIO_WORLD), so poses land in
    # the mesh frame. Our original build applied that world fix here by hand; the
    # resulting cameras.json is identical (max abs diff 0.0). Do not re-add it.
    cams = cameras_from_nerfstudio(tf)
    cams["source"] = dict(world_axis_fix="dataset.cameras_from_nerfstudio (SCANNETPP_NERFSTUDIO_WORLD)",
                          dataset="ScanNet++", scene=args.scene,
                          transforms="dslr/nerfstudio/transforms_undistorted.json",
                          dropped_is_bad_train=n_all - len(tf["frames"]),
                          is_bad_test_kept=n_bad_test,
                          depth="rendered from scans/mesh_aligned_0.05.ply (Open3D raycast), uint16 mm",
                          mesh="scans/mesh_aligned_0.05.ply")
    (out / "cameras.json").write_text(json.dumps(cams, indent=1))
    K = np.asarray(cams["K"]); w, h = cams["width"], cams["height"]

    def link(dst, target):
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(target, dst)

    link(out / "mesh.ply", src / "scans/mesh_aligned_0.05.ply")
    for fr in cams["frames"]:
        n = fr["name"]
        link(out / "images" / f"{n}.JPG", src / "dslr/resized_undistorted_images" / f"{n}.JPG")
        m = src / "dslr/resized_undistorted_masks" / f"{n}.png"
        if m.exists():
            link(out / "masks" / f"{n}.png", m)

    mesh = o3d.io.read_triangle_mesh(str(src / "scans/mesh_aligned_0.05.ply"))
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
    C = np.asarray(mesh.vertex_colors)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    print(f"scene {args.scene}: {len(cams['train'])} train (dropped {n_all-len(tf['frames'])} is_bad), "
          f"{len(cams['test'])} test, {w}x{h}, mesh {len(V)} verts", flush=True)

    checks = []
    for i, fr in enumerate(cams["frames"]):
        T = np.asarray(fr["T_wc"])
        z, tri, uv = raycast(scene, K, T, w, h)
        hit = np.isfinite(z) & (z < args.max_depth)
        dmm = np.where(hit, np.round(z * 1000), 0).clip(0, 65535).astype(np.uint16)
        Image.fromarray(dmm).save(out / "depth" / f"{fr['name']}.png")
        if i % 25 == 0:                                   # registration check
            photo = np.asarray(Image.open(out / "images" / f"{fr['name']}.JPG").convert("RGB"), np.float32) / 255
            def render(zz, tt, uu):
                ok = np.isfinite(zz)
                f = F[np.where(ok, tt, 0)]
                a, b = uu[..., :1], uu[..., 1:]
                col = (1 - a - b) * C[f[..., 0]] + a * C[f[..., 1]] + b * C[f[..., 2]]
                return col, ok
            col, ok = render(z, tri, uv)
            Tp = T.copy(); Tp[:3, 3] += Tp[:3, :3] @ np.array([0.15, 0.0, 0.0])   # 15 cm sideways
            colp, okp = render(*raycast(scene, K, Tp, w, h))
            psnr = lambda a, b, m: float(10 * np.log10(1 / np.mean((a[m] - b[m]) ** 2)))
            checks.append(dict(frame=fr["name"], hit_frac=float(hit.mean()),
                               psnr_mesh_vs_photo=psnr(col, photo, ok),
                               psnr_perturbed_control=psnr(colp, photo, okp)))
            print(f"  [{i+1}/{len(cams['frames'])}] {fr['name']}: depth hit {hit.mean():.2f}, "
                  f"median {np.median(z[hit]):.2f} m | mesh-vs-photo PSNR {checks[-1]['psnr_mesh_vs_photo']:.1f} dB "
                  f"(15 cm-shifted control {checks[-1]['psnr_perturbed_control']:.1f})", flush=True)
    (out / "build_checks.json").write_text(json.dumps(checks, indent=1))
    good = np.mean([c["psnr_mesh_vs_photo"] > c["psnr_perturbed_control"] + 1 for c in checks])
    print(f"registration check: aligned beats perturbed control in {good*100:.0f}% of sampled views")


if __name__ == "__main__":
    main()
