"""Qualitative figures for Lab 1 Parts C and D (reads cached results only).

  conda activate rob498-me
  python make_cd_figures.py            # -> $ROB498_DATA/results/figures/

Figures (all point clouds drawn with the same z-buffered point renderer, from the
same cameras, so panels are directly comparable):
  c1_heldout.jpg        held-out photo vs 3DGS render
  c2_removed.jpg        what the C2 keep-rule removes (top-down + held-out view)
  cd_accuracy.jpg       predicted points coloured by distance to GT (accuracy)
  cd_completeness.jpg   GT points coloured by distance to prediction (what is missed)
  d_views.jpg           VGGT geometry vs number of input views
  d3_worst_decile.jpg   VGGT worst-decile points over the GT
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)
LAB = ROOT
sys.path[:0] = [str(LAB), str(LAB / "lab1")]
import splatting as C  # noqa: E402
from dataset import load_eval_scene  # noqa: E402

RES = Path(f"{DATA_ROOT}/results")
OUT = RES / "figures"
THR = 0.05
DEV = torch.device("cuda")


# ----------------------------------------------------------------------------- render
def render_points(pts, cols, K, T_wc, w, h, radius=1, bg=255, ortho=None):
    """Z-buffered point splat. ortho=(xmin, ymin, m_per_px) => top-down view (look -z)."""
    p = torch.as_tensor(pts, dtype=torch.float32, device=DEV)
    c = torch.as_tensor(cols, dtype=torch.uint8, device=DEV)
    if ortho is None:
        T = torch.as_tensor(np.linalg.inv(T_wc), dtype=torch.float32, device=DEV)
        pc = p @ T[:3, :3].T + T[:3, 3]
        z = pc[:, 2]
        ok = z > 0.05
        u = (K[0, 0] * pc[:, 0] / z + K[0, 2]).round().long()
        v = (K[1, 1] * pc[:, 1] / z + K[1, 2]).round().long()
    else:
        x0, y0, s = ortho
        u = ((p[:, 0] - x0) / s).round().long()
        v = (h - 1 - (p[:, 1] - y0) / s).round().long()
        z = -p[:, 2]
        ok = torch.ones_like(z, dtype=torch.bool)
    img = torch.full((h * w, 3), bg, dtype=torch.uint8, device=DEV)
    zbuf = torch.full((h * w,), float("inf"), device=DEV)
    offs = [(du, dv) for du in range(-radius, radius + 1) for dv in range(-radius, radius + 1)
            if du * du + dv * dv <= radius * radius]
    U = torch.cat([u + du for du, _ in offs]); V = torch.cat([v + dv for _, dv in offs])
    Z = z.repeat(len(offs)); CC = c.repeat(len(offs), 1); OK = ok.repeat(len(offs))
    OK &= (U >= 0) & (U < w) & (V >= 0) & (V < h)
    idx = (V * w + U)[OK]; Z = Z[OK]; CC = CC[OK]
    zbuf.scatter_reduce_(0, idx, Z, reduce="amin")
    win = Z <= zbuf[idx]
    img[idx[win]] = CC[win]
    return img.view(h, w, 3).cpu().numpy()


def err_colors(d, thr=THR):
    """green (0) -> yellow (thr) -> red (>= 2 thr)."""
    e = np.clip(d / (2 * thr), 0, 1)
    r = np.clip(2 * e, 0, 1); g = np.clip(2 - 2 * e, 0, 1)
    return (np.stack([r, g, np.zeros_like(e)], 1) * 230).astype(np.uint8)


def label(img, text, size=28):
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        f = ImageFont.load_default()
    x0, y0, x1, y1 = d.textbbox((10, 8), text, font=f)
    d.rectangle((x0 - 6, y0 - 4, x1 + 6, y1 + 4), fill=(255, 255, 255))
    d.text((10, 8), text, fill=(0, 0, 0), font=f)
    return np.asarray(im)


def grid(rows, pad=6):
    H = max(i.shape[0] for r in rows for i in r)
    rr = []
    for r in rows:
        ims = [np.pad(i, ((0, H - i.shape[0]), (0, pad), (0, 0)), constant_values=255) for i in r]
        rr.append(np.pad(np.concatenate(ims, 1), ((0, pad), (0, 0), (0, 0)), constant_values=255))
    W = max(r.shape[1] for r in rr)
    return np.concatenate([np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0)), constant_values=255) for r in rr], 0)


def save(img, name, max_w=3000):
    im = Image.fromarray(img)
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    im.save(OUT / name, quality=90); print("wrote", OUT / name, im.size, flush=True)


# ----------------------------------------------------------------------------- main
def main():
    import open3d as o3d
    OUT.mkdir(parents=True, exist_ok=True)
    scene = load_eval_scene(str(LAB / "data/lab1"))
    mesh = o3d.io.read_triangle_mesh(str(scene.root / "mesh.ply"))
    gtV = np.asarray(mesh.vertices); gtC = (np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)
    gt_samp = scene.gt_points(n=500_000, seed=0)

    # cameras: two held-out views at half resolution + top-down with the ceiling cut
    s = 0.5
    K = scene.K.copy(); K[:2] *= s; w, h = round(scene.width * s), round(scene.height * s)
    views = ["DSC00779", "DSC00786"]
    poses = dict(zip(views, scene.poses(views)))
    z_cut = np.quantile(gtV[:, 2], 0.98) - 0.35
    lo, hi = gtV.min(0), gtV.max(0)
    mpp = max((hi[0] - lo[0]) / 1100, (hi[1] - lo[1]) / 1100)
    tw, th = int((hi[0] - lo[0]) / mpp) + 1, int((hi[1] - lo[1]) / mpp) + 1
    ortho = (lo[0], lo[1], mpp)

    def views_of(pts, cols, r_persp=1, r_top=1):
        below = pts[:, 2] < z_cut
        out = [render_points(pts[below], cols[below], None, None, tw, th, r_top, ortho=ortho)]
        out += [render_points(pts, cols, K, poses[v], w, h, r_persp) for v in views]
        return out

    def fit_h(im, H):                                   # resize to common height
        return np.asarray(Image.fromarray(im).resize((round(im.shape[1] * H / im.shape[0]), H), Image.LANCZOS))

    def row(ims, H=600):
        return [fit_h(i, H) for i in ims]

    # ---- C1: held-out photo vs render (existing jpgs are [gt | render])
    c1 = []
    for v in ["DSC00779", "DSC00784", "DSC00786"]:
        im = np.asarray(Image.open(RES / f"c/renders/test_{v}_gt_vs_render.jpg"))
        half = im.shape[1] // 2
        gt_im, rd = im[:, :half], im[:, half:]
        p = C.psnr(rd.astype(np.float32) / 255, gt_im.astype(np.float32) / 255)
        c1.append(row([label(gt_im, f"{v} photo (held out)", 44), label(rd, f"3DGS render  PSNR {p:.1f} dB", 44)], 500))
    save(grid(c1), "c1_heldout.jpg")

    # ---- C2: what the keep rule removes
    z = np.load(RES / "c/splats.npz")
    model = C.SplatModel(means=z["means"], scales=z["scales"], rotations=z["rotations"],
                         opacities=z["opacities"], sh_coeffs=z["sh_coeffs"])
    m = C._anisotropy_masks(model, 0.5, 10.0, 0.02, None)
    rgb = (np.clip(0.5 + 0.28209479 * model.sh_coeffs[:, 0], 0, 1) * 255).astype(np.uint8)
    low = ~m["opaque"]; needle = m["opaque"] & m["needle"]
    floater = m["opaque"] & ~m["needle"] & ~m["not_floater"]; keep = m["keep"]
    mu = model.means
    cat = np.full((len(mu), 3), 200, np.uint8)
    cat[low] = (60, 110, 230); cat[needle] = (230, 40, 40); cat[floater] = (200, 0, 200)
    rows = [
        row([label(i, t) for i, t in zip(views_of(mu, rgb), ["all means, SH colour"] + views)]),
        row([label(i, t) for i, t in zip(views_of(mu[low], np.tile([[60, 110, 230]], (low.sum(), 1)).astype(np.uint8)),
                                         [f"removed: opacity < 0.5 ({low.sum():,})"] + [""] * 2)]),
        row([label(i, t) for i, t in zip(views_of(mu[needle], np.tile([[230, 40, 40]], (needle.sum(), 1)).astype(np.uint8), 2, 2),
                                         [f"removed: needles s1/s2>10, s1>2cm ({needle.sum():,})"] + [""] * 2)]),
        row([label(i, t) for i, t in zip(views_of(mu[keep], rgb[keep]), [f"kept ({keep.sum():,})"] + [""] * 2)]),
    ]
    save(grid(rows), "c2_removed.jpg")
    ln = np.sort(model.scales, 1)[:, ::-1]
    print(f"needles: median s1 {np.median(ln[needle,0])*100:.1f} cm, median s1/s2 {np.median(ln[needle,0]/ln[needle,1]):.0f}; "
          f"floaters {floater.sum()}", flush=True)
    del model, z

    # ---- predictions
    def load_ply(p):
        pc = o3d.io.read_point_cloud(str(p)); return np.asarray(pc.points)
    preds = {}
    gs = load_ply(RES / "c/surface_opacity_threshold_err.ply")
    preds["3DGS surface (C2)"] = gs
    for n in (4, 16, 229):
        d = np.load(RES / f"d/vggt_{n:03d}views.npz")
        preds[f"VGGT {n} views"] = d["points_world"].astype(np.float64)
    gt_tree = cKDTree(gt_samp)
    acc = {k: gt_tree.query(p, workers=-1)[0] for k, p in preds.items()}

    # ---- accuracy figure: GT colour | 3DGS err | VGGT-229 err
    rows = []
    gt_views = views_of(gtV, gtC, 2, 1)
    keys = ["3DGS surface (C2)", "VGGT 229 views"]
    for vi, vname in enumerate(["top-down (ceiling cut)"] + views):
        r = [label(gt_views[vi], f"GT mesh — {vname}")]
        for k in keys:
            r.append(label(views_of(preds[k], err_colors(acc[k]))[vi],
                           f"{k}: dist to GT (green 0, red >=10 cm)" if vi == 0 else k))
        rows.append(row(r))
    save(grid(rows), "cd_accuracy.jpg")

    # ---- completeness: GT vertices coloured by distance to the nearest predicted point
    rows = []
    comp = {k: cKDTree(preds[k]).query(gtV, workers=-1)[0] for k in keys}
    for vi, vname in enumerate(["top-down"] + views):
        r = [label(gt_views[vi], f"GT mesh — {vname}")]
        for k in keys:
            r.append(label(views_of(gtV, err_colors(comp[k]), 2, 1)[vi],
                           f"GT coloured by dist to {k} (red = missed)" if vi == 0 else k))
        rows.append(row(r))
    save(grid(rows), "cd_completeness.jpg")

    # ---- D: view count
    rows = []
    vk = ["VGGT 4 views", "VGGT 16 views", "VGGT 229 views"]
    for vi in range(2):
        rows.append(row([label(views_of(preds[k], err_colors(acc[k]))[vi], k) for k in vk]))
    save(grid(rows), "d_views.jpg")

    # ---- D3 worst decile over grey GT
    p = preds["VGGT 229 views"]; d = acc["VGGT 229 views"]
    worst = d >= np.quantile(d, 0.9)
    allp = np.concatenate([gtV, p[worst]])
    allc = np.concatenate([np.full((len(gtV), 3), 185, np.uint8), np.tile([[220, 20, 20]], (worst.sum(), 1)).astype(np.uint8)])
    ims = views_of(allp, allc, 2, 1)
    save(grid([row([label(ims[0], f"VGGT-229 worst decile (> {np.quantile(d,0.9)*100:.1f} cm) in red, GT grey"), ims[1], ims[2]])]),
         "d3_worst_decile.jpg")


if __name__ == "__main__":
    main()
