"""Write every report table as LaTeX from the result JSONs (no hand-typed numbers).

  python make_report_tables.py   # -> report/tables/*.tex, report/tables/numbers.tex (\\newcommand macros)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("ROB498_DATA", Path(__file__).resolve().parents[1] / "data" / "lab1"))  # data dir (see README)
RES = Path(f"{DATA_ROOT}/results")
OUT = ROOT / "report" / "tables"
FLOOR = 2
# Zero-shot CSC (ScanNet-20 weights) numbers: from the b1_zeroshot_minkunet.py run log
# (its JSON was not kept). Top-100 all classes / 19 mappable classes / ScanNet-20 space /
# on ScanNet val itself.
ZERO_SHOT = dict(top100=0.006, mappable19=0.020, mappable19_acc=0.272, scannet20=0.030, on_scannet=0.014)


def J(p):
    return json.loads((RES / p).read_text())


def tab(name, body, cols, caption=None):
    (OUT / f"{name}.tex").write_text(
        f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{body}\\bottomrule\n\\end{{tabular}}\n")


def row(*cells):
    return " & ".join(str(c) for c in cells) + " \\\\\n"


def f3(x):
    return f"{x:.3f}"


def binary_iou(run):
    z = np.load(RES / f"b/{run}/val_predictions.npz")
    p, g = z["pred"], z["gt"]
    ok = g >= 0
    p, g = p[ok] == FLOOR, g[ok] == FLOOR
    return float((p & g).sum() / (p | g).sum()), float((~p & ~g).sum() / (~p | ~g).sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    macros = {}

    # ---------------- B
    runs = [("all_geo_2cm", "2 cm"), ("all_geo_5cm", "5 cm"), ("all_geo_10cm", "10 cm")]
    B = {k: J(f"b/{k}/metrics.json") for k, _ in runs}
    body = row("Voxel", "mIoU", "Acc.", "Floor/obst. IoU", "ms/scene", "Peak GB") + "\\midrule\n"
    for k, lab in runs:
        m = B[k]; fi, oi = binary_iou(k)
        body += row(lab, f3(m["miou"]), f3(m["pixel_acc"]), f"{fi:.3f}/{oi:.3f}",
                    f"{m['latency_ms_mean']:.0f}", f"{m['peak_memory_mb']/1024:.1f}")
        w = {"2 cm": "Two", "5 cm": "Five", "10 cm": "Ten"}[lab]
        macros[f"Bfloor{w}"] = f"{fi:.3f}"; macros[f"Bobst{w}"] = f"{oi:.3f}"
    tab("b_voxel", body, "lccccc")

    names = list(B["all_geo_2cm"]["per_class_iou"].keys()) if isinstance(B["all_geo_2cm"]["per_class_iou"], dict) else None
    pc = {k: B[k]["per_class_iou"] for k, _ in runs}
    cls = [c for c in pc["all_geo_2cm"] if pc["all_geo_2cm"][c] is not None and pc["all_geo_2cm"][c] == pc["all_geo_2cm"][c]
           and pc["all_geo_2cm"][c] >= 0.25]
    drop = sorted(cls, key=lambda c: -(pc["all_geo_2cm"][c] - (pc["all_geo_10cm"][c] or 0)))[:7]
    body = row("Class", "2 cm", "5 cm", "10 cm") + "\\midrule\n"
    for c in drop:
        body += row(c, *(f"{pc[k][c]:.2f}" for k, _ in runs))
    tab("b_drop", body, "lccc")

    rgbr, rgbg = J("b/rgb190_rgb_2cm/metrics.json"), J("b/rgb190_geo_2cm/metrics.json")
    b3 = J("b/b3_task_classes.json")
    macros.update(BmIoU=f3(B["all_geo_2cm"]["miou"]), Bacc=f3(B["all_geo_2cm"]["pixel_acc"]),
                  BmIoUfive=f3(B["all_geo_5cm"]["miou"]), BmIoUten=f3(B["all_geo_10cm"]["miou"]),
                  Blat=f"{B['all_geo_2cm']['latency_ms_mean']:.0f}", Bpeak=f"{B['all_geo_2cm']['peak_memory_mb']/1024:.1f}",
                  Bparams=f"{B['all_geo_2cm']['params_m']:.1f}", Bntrain=str(B["all_geo_2cm"]["n_train_scenes"]),
                  Bnval=str(B["all_geo_2cm"]["n_val_scenes"]),
                  Brgb=f3(rgbr["miou"]), Brgbgeo=f3(rgbg["miou"]), Brgbacc=f3(rgbr["pixel_acc"]), Brgbgeoacc=f3(rgbg["pixel_acc"]),
                  Bzs=f3(ZERO_SHOT["mappable19"]), Bzsall=f3(ZERO_SHOT["top100"]), Bzsacc=f3(ZERO_SHOT["mappable19_acc"]),
                  Bzstwenty=f3(ZERO_SHOT["scannet20"]), Bzsscannet=f"{ZERO_SHOT['on_scannet']*100:.1f}",
                  Bsubset=f3(b3["subset_ge1pct"]), Bnsubset=str(b3["n_ge1pct"]), Bsubsetall=f3(b3["subset_all_deciding"]),
                  Bnsubsetall=str(b3["n_all"]), Bweighted=f3(b3["collision_weighted_iou"]))
    zero = sum(1 for v in pc["all_geo_2cm"].values() if v == 0)
    macros["Bnzero"] = str(zero)
    body = row("Class", "Share", "IoU") + "\\midrule\n"
    for r in b3["rows"]:
        if r["share"] >= 0.015:
            body += row(r["cls"], f"{r['share']*100:.1f}\\%", "--" if r["val_iou"] is None else f"{r['val_iou']:.2f}")
    rest = [r for r in b3["rows"] if r["share"] < 0.015]
    body += row(f"{len(rest)} others", f"{sum(r['share'] for r in rest)*100:.1f}\\%", "")
    tab("b3_classes", body, "lcc")

    # ---------------- C
    c = J("c/metrics.json"); curve = J("c/test_curve.json"); an = J("c/anisotropy_diag.json")
    s = c["C3"]["surfaces"]; info = s["opacity_threshold"]["info"]
    c1 = c["C1"]
    macros.update(Cpsnr=f"{c1['heldout']['psnr']:.2f}", Cssim=f3(c1["heldout"]["ssim"]), Clpips=f3(c1["heldout"]["lpips"]),
                  Cpsnrtrain=f"{c1['train_view_sample']['psnr']:.2f}", Cfit=f"{c1['fit_time_s']/60:.1f}",
                  Cpeak=f"{c1['peak_gpu_mb']/1024:.1f}", Cmb=f"{c1['memory_mb']:.0f}",
                  Cpsnrbest=f"{max(r['psnr'] for r in curve):.2f}",
                  Cbeststep=f"{[r['step'] for r in curve if r['psnr'] == max(q['psnr'] for q in curve)][0]//1000}k",
                  Cremlow=f"{info['removed_low_opacity']:,}", Cremneedle=f"{info['removed_needle']:,}",
                  Cremfloat=f"{info['removed_floater']:,}", Ckept=f"{info['kept']:,}", Cngauss=f"{info['n_gaussians']:,}")
    for k, v in c1.items():
        if k not in ("heldout", "heldout_per_view"):
            print("C1 extra key", k, str(v)[:120])
    body = row("Iterations", "PSNR", "SSIM", "LPIPS") + "\\midrule\n"
    for r in curve:
        body += row(f"{r['step']//1000}k", f"{r['psnr']:.2f}", f3(r["ssim"]), f3(r["lpips"]))
    tab("c1_curve", body, "lccc")
    body = row("Surface", "Acc.", "Comp.", "P", "R", "F") + "\\midrule\n"
    for k, lab in [("opacity_threshold", "C2 keep rule"), ("all_means_unfiltered", "All means"),
                   ("rendered_depth", "Rendered depth")]:
        m = s[k]
        body += row(lab, f"{m['accuracy_median_m']*100:.1f}", f"{m['completeness_median_m']*100:.1f}",
                    f3(m["precision"]), f3(m["recall"]), f3(m["f_score"]))
    body += "\\midrule\n"
    for k, lab in [("keep needles (opacity only)", "keep needles"), ("stricter needles (5x)", "needles at 5$\\times$"),
                   ("opacity >= 0.3, needle 10x", "opacity $\\geq$ 0.3"), ("opacity >= 0.7, needle 10x", "opacity $\\geq$ 0.7")]:
        m = an["c3_variants"][k]
        body += row(f"\\quad {lab}", f"{m['accuracy_median_m']*100:.1f}", f"{m['completeness_median_m']*100:.1f}",
                    f3(m["precision"]), f3(m["recall"]), f3(m["f_score"]))
    tab("c3_geometry", body, "lccccc")
    g = an["groups"]
    macros.update(Cneedlealong=f"{g['removed: needle (opaque)']['frac_axis_along_surface']*100:.0f}",
                  Cneedlewithin=f"{g['removed: needle (opaque)']['frac_mean_within_5cm']*100:.0f}",
                  Cneedledist=f"{g['removed: needle (opaque)']['median_mean_dist_cm']:.1f}",
                  Ckeptwithin=f"{(g['kept: disc (s2/s3>3)']['frac_mean_within_5cm']*g['kept: disc (s2/s3>3)']['n'] + g['kept: blob / other']['frac_mean_within_5cm']*g['kept: blob / other']['n'])/(g['kept: disc (s2/s3>3)']['n']+g['kept: blob / other']['n'])*100:.0f}")
    fa = an["false_alarms"]
    macros.update(Cfan=str(fa["n"]), Cfadisc=f"{fa['culprit_shape']['disc']*100:.0f}", Cfablob=f"{fa['culprit_shape']['blob']*100:.0f}",
                  Cfaneedle=f"{fa['culprit_shape']['needle']*100:.0f}", Cfadist=f"{fa['culprit_mean_dist_cm_median']:.0f}",
                  Cfawithin=f"{fa['culprit_frac_mean_within_5cm']*100:.0f}", Cfasone=f"{fa['culprit_s1_cm_median']:.0f}",
                  Cfaheight=f"{fa['culprit_height_frac_median']*100:.0f}", Cfaheightall=f"{fa['config_height_frac_all_median']*100:.0f}",
                  Cfaconfq=f"{fa['config_dist_to_mesh_cm_quartiles'][0]:.0f}--{fa['config_dist_to_mesh_cm_quartiles'][1]:.0f}",
                  Coff=f"{fa['n_kept_offsurface_10cm']:,}")
    ev = an["e_variants"]
    body = row("3DGS occupancy definition", "FNR", "FPR") + "\\midrule\n"
    for k, lab in [("current: full covariance + r^2 I, tau 0.5, C2 keep", "full $\\Sigma_i + r^2I$ (used)"),
                   ("isotropic, radius = smallest scale s3", "isotropic, $s_3$"),
                   ("isotropic, radius = middle scale s2", "isotropic, $s_2$"),
                   ("isotropic, radius = largest scale s1", "isotropic, $s_1$"),
                   ("C2 point set, distance <= r (no Gaussian volume)", "C2 points, $d\\leq r$")]:
        body += row(lab, f3(ev[k]["fnr"]), f3(ev[k]["fpr"]))
    tab("c_occ_variants", body, "lcc")

    # ---------------- D
    d = J("d/scaling.json")
    body = row("$N$", "s", "GB", "ATE", "Rot.", "Scale", "Acc.", "Comp.", "F") + "\\midrule\n"
    for r in d:
        body += row(r["n_views"], f"{r['wall_clock_s']:.2f}" if r["wall_clock_s"] < 10 else f"{r['wall_clock_s']:.1f}",
                    f"{r['peak_gpu_mb']/1024:.1f}", f"{r['ate_rmse_m']*100:.1f}", f"{r['mean_rotation_error_deg']:.2f}",
                    f"{r['scale_factor']:.2f}", f"{r['accuracy_median_m']*100:.1f}", f"{r['completeness_median_m']*100:.1f}",
                    f3(r["f_score"]))
    tab("d_scaling", body, "rcccccccc")
    dm = J("d/metrics.json")
    macros.update(Dconf=str(dm["conf_percentile"]))

    # ---------------- E
    e, e128 = J("e/metrics.json"), J("e_vggt128/metrics.json")
    order = [("tsdf", "TSDF (projective)"), ("tsdf_esdf", "TSDF (ESDF)"), ("3dgs", "3DGS (C2 keep)"),
             ("3dgs_unfiltered", "3DGS (unfiltered)"), ("vggt", "VGGT (229 views)"), ("segmentation", "Segmentation")]
    body = row("", "", "\\multicolumn{2}{c}{Any surface}", "\\multicolumn{2}{c}{Ground robot}", "", "") .replace(" &  & ", " & & ", 1)
    body = ("& & \\multicolumn{2}{c}{Any surface} & \\multicolumn{2}{c}{Ground robot} & & \\\\\n"
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n") + row("Map", "F", "FNR", "FPR", "FNR", "FPR", "$\\mu$s/q", "MB") + "\\midrule\n"
    for k, lab in order:
        a, gr = e["tasks"]["any_surface"][k], e["tasks"]["ground_robot"][k]
        body += row(lab, f3(e["fidelity_f_score"][k]), f3(a["false_negative_rate"]), f3(a["false_positive_rate"]),
                    f3(gr["false_negative_rate"]), f3(gr["false_positive_rate"]),
                    f"{a['query_latency_ms']*1000:.1f}", f"{a['memory_mb']:.0f}")
    a, gr = e128["tasks"]["any_surface"]["vggt"], e128["tasks"]["ground_robot"]["vggt"]
    body += row("VGGT (128 views)", f3(e128["fidelity_f_score"]["vggt"]), f3(a["false_negative_rate"]), f3(a["false_positive_rate"]),
                f3(gr["false_negative_rate"]), f3(gr["false_positive_rate"]), f"{a['query_latency_ms']*1000:.1f}", f"{a['memory_mb']:.0f}")
    o = e["tasks"]["ground_robot"]["segmentation_gt_labels"]
    body += row("Seg., GT labels", "--", "--", "--", f3(o["false_negative_rate"]), f3(o["false_positive_rate"]),
                f"{o['query_latency_ms']*1000:.1f}", f"{o['memory_mb']:.0f}")
    tab("e_results", body, "lccccccc")
    macros.update(Egtany=f"{e['gt_collision_frac']['any_surface']*100:.1f}", Egtground=f"{e['gt_collision_frac']['ground_robot']*100:.1f}",
                  Etsdfvox=f"{e['tsdf']['voxel_m']*100:.0f}", Etsdftrunc=f"{e['tsdf']['trunc_m']*100:.0f}",
                  Esegacc=f3(e["segmentation"]["scene_point_acc"]), Esegfloor=f3(e["segmentation"]["floor_iou"]),
                  Esplatmb=f"{e['splat_param_mb']:.0f}", En=str(e["n"]), Er=f"{e['robot_radius_m']:.2f}")
    for k, _ in order:
        for t in ("any_surface", "ground_robot"):
            tt = "A" if t == "any_surface" else "G"
            key = k.replace("_", "").replace("3dgs", "splat")
            macros[f"E{tt}{key}fnr"] = f3(e["tasks"][t][k]["false_negative_rate"])
            macros[f"E{tt}{key}fpr"] = f3(e["tasks"][t][k]["false_positive_rate"])
    macros["EAvggtfprOneTwoEight"] = f3(e128["tasks"]["any_surface"]["vggt"]["false_positive_rate"])
    macros["EvggtFOneTwoEight"] = f3(e128["fidelity_f_score"]["vggt"])
    flips = lambda m: ", ".join(f"({a}, {b})" for a, b in m["flips"]["any_surface"])
    print("flips 229:", flips(e)); print("flips 128:", flips(e128))

    # summary table (lab summary: fidelity, task, cost per representation); memory = occupancy query
    G = e["tasks"]["ground_robot"]
    def rr(k):
        return (f"{f3(G[k]['false_negative_rate'])} / {f3(G[k]['false_positive_rate'])}", f"{G[k]['memory_mb']:.0f}",
                f"{G[k]['query_latency_ms'] * 1000:.1f}")
    # peak GPU memory while building each map (torch.cuda.max_memory_allocated); TSDF fusion runs on the CPU
    b_train_peak = max(ep["train_peak_gpu_mb"] for ep in J("b/all_geo_2cm/log.json")["epochs"]) / 1024
    vram = {"segmentation": f"{b_train_peak:.1f} train, {B['all_geo_2cm']['peak_memory_mb'] / 1024:.1f} infer.",
            "3dgs": f"{c1['peak_gpu_mb'] / 1024:.1f}", "vggt": f"{dm['main']['peak_gpu_mb'] / 1024:.1f}",
            "tsdf_esdf": "CPU"}
    body = row("Representation", "Fidelity", "Memory (MB)", "Peak VRAM (GB)", "Build time", "Query latency ($\\mu$s)",
               "Task: FNR / FPR") + "\\midrule\n"
    for lab, fid, k, build in [("Seg.\\ (B, 2 cm)", f"mIoU {f3(B['all_geo_2cm']['miou'])}", "segmentation", f"{B['all_geo_2cm']['latency_ms_mean']:.0f} ms"),
                               ("3DGS (C, 30k)", f"F {f3(s['opacity_threshold']['f_score'])}", "3dgs", f"{c1['fit_time_s']/60:.0f} min"),
                               ("VGGT (D, 229)", f"F {f3(dm['main']['f_score'])}", "vggt", f"{dm['main']['wall_clock_s']:.0f} s"),
                               ("TSDF (ESDF)", f"F {f3(e['fidelity_f_score']['tsdf_esdf'])}", "tsdf_esdf", f"{e['build_s']['tsdf_esdf']:.0f} s")]:
        a, mb, lat = rr(k)
        body += row(lab, fid, mb, vram[k], build, lat, a)
    tab("summary", body, "llccccc")

    bad = [k for k in macros if not k.isalpha()]
    assert not bad, f"LaTeX macro names must be letters only: {bad}"
    (OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())))
    print(f"wrote {len(list(OUT.glob('*.tex')))} files, {len(macros)} macros")


if __name__ == "__main__":
    main()
