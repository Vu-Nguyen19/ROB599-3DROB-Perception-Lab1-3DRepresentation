"""Is 3DGS's poor collision checking caused by how we treat anisotropic Gaussians?

Three tests on the Part C model (results/c/splats.npz) and the Part E queries
(results/e/pred_any_surface.npz):

  1. Where each group of Gaussians sits relative to the GT mesh: distance of the
     mean AND of the 1-sigma tip along the longest axis, and the angle between the
     longest axis and the mesh normal (90 deg = lies along the surface, 0 = sticks
     out of it, e.g. stretched along a viewing ray).
  2. C3 F-score under variants of the keep rule (needle threshold, opacity).
  3. Part E any-surface FNR/FPR under variants of the occupancy definition, and,
     for every 3DGS false alarm, the shape of the Gaussian that fired.

  python c2_anisotropy_diag.py   # -> results/c/anisotropy_diag.json, figures/c2_anisotropy.jpg
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT
sys.path[:0] = [str(LAB), str(LAB / "lab1"), str(ROOT / "experiments")]
import downstream as E  # noqa: E402
import splatting as C  # noqa: E402
from dataset import load_eval_scene  # noqa: E402
from make_cd_figures import render_points, label, grid, save, RES  # noqa: E402

R_ROBOT, THR = 0.15, 0.05


def rotations(q):
    return E._quat_xyzw_to_rot(q).astype(np.float64)


def main():
    import open3d as o3d
    scene = load_eval_scene(str(LAB / "data/lab1"))
    mesh = o3d.io.read_triangle_mesh(str(scene.root / "mesh.ply"))
    mesh.compute_triangle_normals()
    rs = o3d.t.geometry.RaycastingScene()
    rs.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    tri_n = np.asarray(mesh.triangle_normals)

    def closest(p):
        a = rs.compute_closest_points(o3d.core.Tensor(np.asarray(p, np.float32)))
        d = np.linalg.norm(a["points"].numpy() - p, axis=1)
        return d, tri_n[a["primitive_ids"].numpy()]

    z = np.load(RES / "c/splats.npz")
    model = C.SplatModel(means=z["means"], scales=z["scales"], rotations=z["rotations"],
                         opacities=z["opacities"], sh_coeffs=z["sh_coeffs"])
    m = C._anisotropy_masks(model, 0.5, 10.0, 0.02, None)
    mu = model.means.astype(np.float64); sc = model.scales.astype(np.float64)
    a = model.opacities.astype(np.float64)
    R = rotations(model.rotations)
    order = np.argsort(-sc, 1); s = np.take_along_axis(sc, order, 1)          # s1 >= s2 >= s3
    ax1 = R[np.arange(len(mu)), :, order[:, 0]]                               # world dir of longest axis
    d_mean, nrm = closest(mu)
    d_tip = np.maximum(closest(mu + ax1 * s[:, :1])[0], closest(mu - ax1 * s[:, :1])[0])
    ang = np.degrees(np.arccos(np.clip(np.abs((ax1 * nrm).sum(1)), 0, 1)))    # 90 = along surface
    disc = (s[:, 1] / s[:, 2] > 3) & ~m["needle"]
    groups = {
        "removed: opacity < 0.5": ~m["opaque"],
        "removed: needle (opaque)": m["opaque"] & m["needle"],
        "kept: disc (s2/s3>3)": m["keep"] & disc,
        "kept: blob / other": m["keep"] & ~disc,
    }
    out = {"groups": {}}
    print(f"{'group':28s} {'n':>9s} {'mean d':>8s} {'tip d':>8s} {'<5cm':>6s} {'tip<5cm':>8s} {'s1 cm':>6s} {'axis-normal angle':>18s}")
    for k, g in groups.items():
        r = dict(n=int(g.sum()), median_mean_dist_cm=float(np.median(d_mean[g]) * 100),
                 median_tip_dist_cm=float(np.median(d_tip[g]) * 100),
                 frac_mean_within_5cm=float((d_mean[g] < THR).mean()),
                 frac_tip_within_5cm=float((d_tip[g] < THR).mean()),
                 median_s1_cm=float(np.median(s[g, 0]) * 100),
                 frac_axis_along_surface=float((ang[g] > 60).mean()),
                 frac_axis_out_of_surface=float((ang[g] < 30).mean()))
        out["groups"][k] = r
        print(f"{k:28s} {r['n']:9,d} {r['median_mean_dist_cm']:7.1f}c {r['median_tip_dist_cm']:7.1f}c "
              f"{r['frac_mean_within_5cm']:6.1%} {r['frac_tip_within_5cm']:8.1%} {r['median_s1_cm']:6.1f} "
              f"along {r['frac_axis_along_surface']:.0%} / out {r['frac_axis_out_of_surface']:.0%}")

    # ---- 2. C3 under keep-rule variants
    gt = scene.gt_points(n=1_000_000, seed=0)
    variants = {"current (opacity>=0.5, needle 10x & >2cm removed)": {},
                "keep needles (opacity only)": dict(needle_ratio=np.inf),
                "stricter needles (5x)": dict(needle_ratio=5.0),
                "opacity >= 0.3, needle 10x": dict(opacity_min=0.3),
                "opacity >= 0.7, needle 10x": dict(opacity_min=0.7)}
    out["c3_variants"] = {}
    for name, kw in variants.items():
        pts, info = C.extract_surface(model, "opacity_threshold", return_info=True, **kw)
        rr = C.evaluate_geometry(pts, gt, threshold=THR).summary()
        out["c3_variants"][name] = dict(kept=info["kept"], **{k: rr[k] for k in rr})
        print(f"C3 {name:50s} kept {info['kept']:>8,}  P {rr['precision']:.3f} R {rr['recall']:.3f} F {rr['f_score']:.3f}")

    # ---- 3. Part E: occupancy variants + who fires on false alarms
    P = np.load(RES / "e/pred_any_surface.npz"); X, gtocc = P["X"], P["gt"].astype(bool)
    keep = m["keep"]

    def rates(pred):
        fp = (pred & ~gtocc).sum(); fn = (~pred & gtocc).sum()
        return dict(fnr=float(fn / gtocc.sum()), fpr=float(fp / (~gtocc).sum()))

    def iso(scale_fn):
        mm = C.SplatModel(means=model.means, scales=np.repeat(scale_fn(s)[:, None], 3, 1).astype(np.float32),
                          rotations=model.rotations, opacities=model.opacities, sh_coeffs=model.sh_coeffs)
        return E.SplatOccupancy(mm, R_ROBOT, keep=keep).is_occupied(X)

    surf = C.extract_surface(model, "opacity_threshold")
    occ_vars = {
        "current: full covariance + r^2 I, tau 0.5, C2 keep": E.SplatOccupancy(model, R_ROBOT, keep=keep).is_occupied(X),
        "isotropic, radius = smallest scale s3": iso(lambda s: s[:, 2]),
        "isotropic, radius = middle scale s2": iso(lambda s: s[:, 1]),
        "isotropic, radius = largest scale s1": iso(lambda s: s[:, 0]),
        "C2 point set, distance <= r (no Gaussian volume)": cKDTree(surf).query(X, distance_upper_bound=R_ROBOT)[0] <= R_ROBOT,
    }
    out["e_variants"] = {}
    for k, pred in occ_vars.items():
        out["e_variants"][k] = rates(pred)
        print(f"E  {k:55s} FNR {out['e_variants'][k]['fnr']:.3f}  FPR {out['e_variants'][k]['fpr']:.3f}")

    # who fires on each false alarm of the current definition
    cur = occ_vars["current: full covariance + r^2 I, tau 0.5, C2 keep"]
    fp_idx = np.flatnonzero(cur & ~gtocc)
    sel = np.flatnonzero(keep & (a > 0.5))
    tree = cKDTree(mu[sel])
    rho_max = np.sqrt(2 * np.log(a[sel] / 0.5) * (s[sel, 0] ** 2 + R_ROBOT ** 2)).max()
    inv = 1 / (sc[sel] ** 2 + R_ROBOT ** 2)
    culprit = []
    for i in fp_idx:
        c = np.asarray(tree.query_ball_point(X[i], rho_max), int)
        dl = np.einsum("mji,mj->mi", R[sel[c]], X[i] - mu[sel[c]])
        resp = a[sel[c]] * np.exp(-0.5 * (dl * dl * inv[c]).sum(1))
        culprit.append(sel[c[np.argmax(resp)]])
    culprit = np.asarray(culprit, int)
    d_x, _ = closest(X[fp_idx])
    gz = np.asarray(mesh.vertices)[:, 2]; zlo, zhi = np.quantile(gz, 0.01), np.quantile(gz, 0.99)
    off = keep & (d_mean > 0.10)
    shp = np.where(m["needle"][culprit], "needle", np.where(disc[culprit], "disc", "blob"))
    out["false_alarms"] = dict(
        n=int(len(fp_idx)),
        config_dist_to_mesh_cm_median=float(np.median(d_x) * 100),
        config_dist_to_mesh_cm_quartiles=[float(q * 100) for q in np.quantile(d_x, [0.25, 0.75])],
        frac_within_1_2r=float((d_x < 1.2 * R_ROBOT).mean()),
        culprit_shape={k: float((shp == k).mean()) for k in ("disc", "blob", "needle")},
        culprit_mean_dist_cm_median=float(np.median(d_mean[culprit]) * 100),
        culprit_s1_cm_median=float(np.median(s[culprit, 0]) * 100),
        culprit_frac_mean_within_5cm=float((d_mean[culprit] < THR).mean()),
        culprit_height_frac_median=float(np.median((mu[culprit, 2] - zlo) / (zhi - zlo))),
        config_height_frac_all_median=float(np.median((X[:, 2] - zlo) / (zhi - zlo))),
        frac_offsurface_kept_in_top_third=float(((mu[off, 2] - zlo) / (zhi - zlo) > 2 / 3).mean()),
        n_kept_offsurface_10cm=int(off.sum()))
    print("false alarms:", json.dumps(out["false_alarms"], indent=1))
    (RES / "c/anisotropy_diag.json").write_text(json.dumps(out, indent=1))

    # ---- figure
    s_ = 0.5
    K = scene.K.copy(); K[:2] *= s_; w, h = round(scene.width * s_), round(scene.height * s_)
    views = ["DSC00779", "DSC00784"]; poses = dict(zip(views, scene.poses(views)))
    gV = np.asarray(mesh.vertices); gC = np.full((len(gV), 3), 215, np.uint8)
    def angle_col(g):
        t = np.clip(ang[g] / 90, 0, 1)[:, None]          # 0 out of surface (red) -> 1 along (blue)
        return (np.array([[220, 40, 40]]) * (1 - t) + np.array([[40, 90, 230]]) * t).astype(np.uint8)
    def tipdist_col(g):
        t = np.clip(d_tip[g] / (2 * THR), 0, 1)[:, None]
        return (np.array([[0, 170, 60]]) * (1 - t) + np.array([[220, 30, 30]]) * t).astype(np.uint8)
    def overlay(pts, cols, rad):
        P_ = np.concatenate([gV, pts]); Cc = np.concatenate([gC, cols])
        return [render_points(P_, Cc, K, poses[v], w, h, rad) for v in views]
    nd = groups["removed: needle (opaque)"]; kp = keep
    rows = []
    a1 = overlay(mu[nd], angle_col(nd), 2)
    rows.append([label(a1[0], "removed needles: blue lies along surface, red sticks out"), label(a1[1], "")])
    a2 = overlay(mu[kp][::3], tipdist_col(kp)[::3], 1)
    rows.append([label(a2[0], "kept: distance to mesh, green 0, red 10+ cm"), label(a2[1], "")])
    fpc = np.tile([[230, 0, 200]], (len(fp_idx), 1)).astype(np.uint8)
    cc = np.tile([[255, 140, 0]], (len(culprit), 1)).astype(np.uint8)
    a3 = overlay(np.concatenate([X[fp_idx], mu[culprit]]), np.concatenate([fpc, cc]), 4)
    rows.append([label(a3[0], "E false alarms (magenta), Gaussian that fired (orange)"), label(a3[1], "")])
    save(grid(rows), "c2_anisotropy.jpg")


if __name__ == "__main__":
    main()
