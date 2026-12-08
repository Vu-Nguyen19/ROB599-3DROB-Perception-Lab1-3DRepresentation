"""Lab 1 Part C -- Per-scene optimization (3D Gaussian Splatting).  [20 pts]

You are not asked to write a rasterizer. Use an existing 3DGS implementation and
record its version and commit -- C1's numbers are not reproducible without it.

C3 is the part that carries the lab's argument: report accuracy and completeness
against ground truth AT THE LAB'S FIXED THRESHOLD (``--recon-threshold``, the same
one D3 uses for the feed-forward reconstruction) so the numbers are comparable, then comment on the relationship between your PSNR and your
geometric accuracy. "They are not the same ordering, and the gap is the
finding."
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SplatModel:
    """A fitted 3DGS model, in the course conventions.

    Attributes:
        means: (N, 3) Gaussian centres, world frame, metres.
        scales: (N, 3) per-axis standard deviations in METRES (linear, > 0).
        rotations: (N, 4) unit quaternions ``(qx, qy, qz, qw)``, scalar LAST,
            mapping the Gaussian's local axes into the world frame.
        opacities: (N,) in [0, 1] (after the sigmoid).
        sh_coeffs: (N, K, 3) spherical-harmonic colour coefficients.

    Rasterizers store something else: gsplat and the reference 3DGS code keep
    LOG scales, LOGIT opacities, and SCALAR-FIRST ``(w, x, y, z)`` quaternions.
    Convert when you build this object -- ``exp``, ``sigmoid``, and a roll of
    the quaternion -- because every provided function, including
    :func:`filter_floaters`, reads these fields in the units above.
    :meth:`validate` catches the common slip of passing raw log-scales.
    """

    means: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray
    opacities: np.ndarray
    sh_coeffs: np.ndarray
    fit_time_s: float = float("nan")
    peak_gpu_mb: float = float("nan")

    @property
    def n_gaussians(self) -> int:
        return len(self.means)

    def validate(self) -> None:
        """PROVIDED. Raise if a field is not in the units documented above."""
        n = len(self.means)
        shapes = {"means": (self.means, (n, 3)), "scales": (self.scales, (n, 3)),
                  "rotations": (self.rotations, (n, 4)), "opacities": (self.opacities, (n,))}
        for name, (a, want) in shapes.items():
            if np.shape(a) != want:
                raise ValueError(f"SplatModel.{name} has shape {np.shape(a)}, expected {want}")
        if np.shape(self.sh_coeffs)[:1] != (n,) or np.ndim(self.sh_coeffs) != 3:
            raise ValueError(f"SplatModel.sh_coeffs has shape {np.shape(self.sh_coeffs)}, "
                             f"expected ({n}, K, 3)")
        if n and np.min(self.scales) <= 0:
            raise ValueError("SplatModel.scales must be linear standard deviations in metres "
                             "(> 0). Negative values mean log-scales were passed: apply exp().")
        if n and (np.min(self.opacities) < 0 or np.max(self.opacities) > 1):
            raise ValueError("SplatModel.opacities must be in [0, 1]. Values outside mean "
                             "logits were passed: apply a sigmoid.")
        if n and not np.allclose(np.linalg.norm(self.rotations, axis=1), 1.0, atol=1e-3):
            raise ValueError("SplatModel.rotations must be unit quaternions (qx, qy, qz, qw).")

    def memory_mb(self) -> float:
        """PROVIDED. Resident bytes of the fitted parameters held here.

        This counts the arrays a downstream consumer must keep -- means, scales,
        rotations, opacities, SH coefficients -- at their stored dtype, which is
        the representation's cost at query time (Part E). It deliberately
        excludes training-time state (Adam moments, gradient accumulators,
        densification counters), which can be several times larger: report that
        as ``peak_gpu_mb`` from the fit, and say which number the memory column
        of your summary table holds.
        """
        return sum(np.asarray(a).nbytes for a in
                   (self.means, self.scales, self.rotations,
                    self.opacities, self.sh_coeffs)) / 1024 ** 2

    def summary(self) -> dict[str, float]:
        return {"n_gaussians": self.n_gaussians, "memory_mb": self.memory_mb(),
                "fit_time_s": self.fit_time_s, "peak_gpu_mb": self.peak_gpu_mb}


def psnr(pred: np.ndarray, gt: np.ndarray, max_val: float = 1.0) -> float:
    """PROVIDED. PSNR in dB between two images in [0, max_val]."""
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")
    mse = float(np.mean((pred - gt) ** 2))
    return float("inf") if mse == 0 else float(10 * np.log10(max_val ** 2 / mse))


def filter_floaters(
    model: SplatModel, opacity_threshold: float = 0.1,
    max_scale_m: float = 0.5, k_neighbors: int = 8, max_neighbor_dist_m: float = 0.3
) -> np.ndarray:
    """PROVIDED. A defensible floater filter, returning a keep mask.

    Removes Gaussians that are (a) nearly transparent, (b) implausibly large, or
    (c) isolated from any neighbour. Provided so that everyone starts from the
    same baseline -- but C2 requires you to DOCUMENT THE PROCEDURE PRECISELY, so
    if you tune these thresholds, report the values you used and what changed.

    A splat fit always produces floaters. They barely affect PSNR, because they
    are nearly invisible from the training views, and they wreck geometric
    accuracy and collision checking. That asymmetry is the mechanism behind the
    ranking flip Part E3 asks you to find -- so do not silently tune them away
    and then report that no flip exists.
    """
    from scipy.spatial import cKDTree

    model.validate()          # linear scales and [0, 1] opacities, or this is meaningless
    keep = model.opacities > opacity_threshold
    keep &= np.max(model.scales, axis=1) < max_scale_m
    if keep.sum() > k_neighbors:
        pts = model.means[keep]
        d, _ = cKDTree(pts).query(pts, k=min(k_neighbors + 1, len(pts)))
        isolated = d[:, 1:].mean(axis=1) > max_neighbor_dist_m
        idx = np.where(keep)[0]
        keep[idx[isolated]] = False
    return keep


# --------------------------------------------------------------------------- #
# YOU WRITE THESE
# --------------------------------------------------------------------------- #
# Implementation: gsplat 1.5.3 (`rasterization` + `DefaultStrategy`, i.e. the
# original 3DGS densify/prune/opacity-reset schedule), Adam with gsplat's
# simple_trainer learning rates, loss 0.8*L1 + 0.2*(1 - SSIM), SH degree raised
# by one every 1000 steps up to 3. Training views only.
import time


def _ssim_torch(x, y, win: int = 11, sigma: float = 1.5):
    """Mean SSIM of (1, 3, H, W) images in [0, 1] (Gaussian window, as in 3DGS)."""
    import torch
    import torch.nn.functional as F
    g = torch.exp(-((torch.arange(win, device=x.device) - win // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).float()
    w = (g[:, None] @ g[None, :]).expand(3, 1, win, win).contiguous()
    f = lambda t: F.conv2d(t, w, padding=win // 2, groups=3)
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return s.mean()


def _rgb_to_sh0(rgb):
    return (rgb - 0.5) / 0.28209479177387814


def _knn_mean_dist(points: np.ndarray, k: int = 3) -> np.ndarray:
    from scipy.spatial import cKDTree
    d, _ = cKDTree(points).query(points, k=k + 1)
    return np.maximum(d[:, 1:].mean(1), 1e-4)


def _to_torch_params(model: "SplatModel", device):
    """SplatModel (course units) -> tensors in what gsplat.rasterization takes."""
    import torch
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    quats_wxyz = np.roll(model.rotations, 1, axis=1)          # (x,y,z,w) -> (w,x,y,z)
    return t(model.means), t(quats_wxyz), t(model.scales), t(model.opacities), t(model.sh_coeffs)


def render_splats(model: "SplatModel", poses, intrinsics, width: int, height: int,
                  mode: str = "RGB", device: str = "cuda", sh_degree: int | None = None):
    """Render (V, H, W, C) images (RGB in [0,1]) or expected depth ('ED') from a SplatModel.
    `poses` camera-to-world, OpenCV axes."""
    import torch
    from gsplat import rasterization
    from rob498.se3 import inverse
    means, quats, scales, opac, sh = _to_torch_params(model, device)
    deg = int(round(np.sqrt(sh.shape[1]))) - 1 if sh_degree is None else sh_degree
    K = torch.as_tensor(np.asarray(intrinsics), dtype=torch.float32, device=device)[None]
    out = []
    with torch.no_grad():
        for T in np.asarray(poses):
            vm = torch.as_tensor(inverse(T), dtype=torch.float32, device=device)[None]
            img, _, _ = rasterization(means, quats, scales, opac, sh, vm, K, width, height,
                                      sh_degree=deg, render_mode=mode, packed=False)
            out.append(img[0].clamp(0, 1).cpu().numpy() if mode == "RGB" else img[0].cpu().numpy())
    return np.stack(out)


def fit_splats(images, poses, intrinsics, n_iterations: int = 30_000, **kwargs) -> SplatModel:
    """Fit 3DGS to the evaluation scene.  [C1, 8 pts]

    `images` (V, H, W, 3) in [0, 1], `poses` (V, 4, 4) camera-to-world with
    OpenCV axes (``dataset.EvalScene`` provides both), `intrinsics` (3, 3). Pass the
    TRAINING views only. gsplat's ``rasterization`` wants world-to-camera
    ``viewmats``: invert the poses with ``rob498.se3.inverse``.

    C1 wants PSNR, SSIM, and LPIPS on the HELD-OUT views, the final Gaussian
    count, wall-clock fit time, and peak GPU memory. Held-out means held out --
    if the fit ever saw those views, every number in your report is optimistic
    and the comparison against the other two representations is void.

    kwargs: init_points (M,3) + init_colors (M,3) in [0,1] (e.g. COLMAP SfM points;
    default: 100k random points in the camera bounding box), sh_degree (3),
    device ("cuda"), seed (0), log_every (1000), callback(step, model_fn) for
    intermediate evaluation. The returned model carries `.train_log`.
    """
    import torch
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    from rob498.se3 import inverse

    device = torch.device(kwargs.get("device", "cuda"))
    seed = kwargs.get("seed", 0)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    sh_deg = kwargs.get("sh_degree", 3)
    log_every = kwargs.get("log_every", 1000)

    poses = np.asarray(poses, dtype=np.float64)
    V, H, W = len(poses), images.shape[1], images.shape[2]
    centers = poses[:, :3, 3]
    scene_scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)

    # images stay on the GPU as uint8 (V*H*W*3 bytes) and are converted per step
    imgs_u8 = torch.from_numpy((np.asarray(images) * 255 + 0.5).astype(np.uint8)).to(device)
    viewmats = torch.as_tensor(np.stack([inverse(T) for T in poses]), dtype=torch.float32, device=device)
    K = torch.as_tensor(np.asarray(intrinsics), dtype=torch.float32, device=device)[None]

    if kwargs.get("init_points") is not None:
        pts = np.asarray(kwargs["init_points"], dtype=np.float64)
        cols = np.asarray(kwargs.get("init_colors", np.full_like(pts, 0.5)), dtype=np.float64)
    else:
        lo, hi = centers.min(0) - scene_scale * 0.5, centers.max(0) + scene_scale * 0.5
        pts = rng.uniform(lo, hi, size=(100_000, 3)); cols = rng.uniform(0, 1, size=(100_000, 3))
    n0 = len(pts)
    dist = _knn_mean_dist(pts)
    f32 = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    K_sh = (sh_deg + 1) ** 2
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(f32(pts)),
        "scales": torch.nn.Parameter(f32(np.log(np.repeat(dist[:, None], 3, 1)))),
        "quats": torch.nn.Parameter(f32(rng.normal(size=(n0, 4)))),
        "opacities": torch.nn.Parameter(f32(np.full(n0, np.log(0.1 / 0.9)))),
        "sh0": torch.nn.Parameter(f32(_rgb_to_sh0(cols))[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(n0, K_sh - 1, 3, device=device)),
    })
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3,
           "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
            for k, lr in lrs.items()}
    means_sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / n_iterations))
    strategy = DefaultStrategy(refine_stop_iter=min(15_000, n_iterations // 2),
                               reset_every=3000, refine_every=100, verbose=False)
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=scene_scale)

    def snapshot() -> SplatModel:
        with torch.no_grad():
            q = torch.nn.functional.normalize(params["quats"], dim=-1).cpu().numpy()
            return SplatModel(
                means=params["means"].detach().cpu().numpy().astype(np.float32),
                scales=torch.exp(params["scales"]).detach().cpu().numpy().astype(np.float32),
                rotations=np.roll(q, -1, axis=1).astype(np.float32),        # (w,x,y,z) -> (x,y,z,w)
                opacities=torch.sigmoid(params["opacities"]).detach().cpu().numpy().astype(np.float32),
                sh_coeffs=torch.cat([params["sh0"], params["shN"]], 1).detach().cpu().numpy().astype(np.float32))

    log = dict(n_init=n0, scene_scale=scene_scale, n_views=V, width=W, height=H, steps=[])
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.time()
    order = rng.permutation(V); oi = 0
    l1_acc = n_acc = 0.0
    for step in range(n_iterations):
        if oi == V:
            order, oi = rng.permutation(V), 0
        i = int(order[oi]); oi += 1
        gt = imgs_u8[i].float() / 255.0
        deg = min(step // 1000, sh_deg)
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        img, _, info = rasterization(
            params["means"], params["quats"], torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), colors, viewmats[i:i + 1], K, W, H,
            sh_degree=deg, packed=False)
        img = img[0]
        strategy.step_pre_backward(params, opts, state, step, info)
        l1 = (img - gt).abs().mean()
        ssim = _ssim_torch(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = 0.8 * l1 + 0.2 * (1 - ssim)
        loss.backward()
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        means_sched.step()
        strategy.step_post_backward(params, opts, state, step, info, packed=False)
        l1_acc += l1.item() if step % 10 == 0 else 0.0; n_acc += 1 if step % 10 == 0 else 0
        if (step + 1) % log_every == 0 or step + 1 == n_iterations:
            rec = dict(step=step + 1, l1=l1_acc / max(n_acc, 1), n_gaussians=len(params["means"]),
                       elapsed_s=time.time() - t0)
            log["steps"].append(rec); l1_acc = n_acc = 0.0
            print(f"[3dgs {step+1:6d}/{n_iterations}] L1 {rec['l1']:.4f} "
                  f"N {rec['n_gaussians']:,} {rec['elapsed_s']/60:.1f} min", flush=True)
            if kwargs.get("callback"):
                kwargs["callback"](step + 1, snapshot)
    torch.cuda.synchronize(device)
    model = snapshot()
    model.fit_time_s = time.time() - t0
    model.peak_gpu_mb = torch.cuda.max_memory_allocated(device) / 2 ** 20
    model.validate()
    model.train_log = log
    return model


def _anisotropy_masks(model: SplatModel, opacity_min: float, needle_ratio: float,
                      needle_min_len_m: float, floater_kwargs: dict | None):
    """The C2 keep rule, returned as named boolean masks so each can be reported."""
    s = np.sort(model.scales, axis=1)[:, ::-1]            # s1 >= s2 >= s3
    opaque = model.opacities >= opacity_min
    # Needle: one axis much longer than the other two -- the shape a Gaussian takes
    # when it is stretched along a viewing ray to explain a pixel. A legitimate
    # surface element seen edge-on is a DISK (s1 ~ s2 >> s3), not a needle.
    needle = (s[:, 0] / s[:, 1] > needle_ratio) & (s[:, 0] > needle_min_len_m)
    not_floater = filter_floaters(model, **(floater_kwargs or {}))
    keep = opaque & ~needle & not_floater
    return dict(opaque=opaque, needle=needle, not_floater=not_floater, keep=keep)


def extract_surface(model: SplatModel, method: str = "opacity_threshold", **kwargs):
    """Extract a surface or occupancy estimate from the splats.  [C2, 6 pts]

    Returns (vertices, faces) or a point set -- state which and why.

    C2 requires the procedure documented precisely: the opacity threshold, how
    you treat ANISOTROPIC Gaussians, and how you handle floaters. The
    anisotropic question is the substantive one: a Gaussian that is long and
    thin is a legitimate surface element viewed edge-on, or an artefact
    stretched along a viewing ray, and distinguishing them is the whole problem.
    Whatever rule you adopt, state it as a predicate on the scales and show what
    it removes.

    Returns a POINT SET (M, 3), world frame, metres -- what C3's
    accuracy/completeness consumes directly, and what Part E's occupancy query
    needs; meshing would add a second set of choices (Poisson depth, trimming)
    unrelated to the splats themselves.

    method="opacity_threshold" (default). With s1 >= s2 >= s3 the sorted scales:
        keep  <=>  opacity >= opacity_min                          (default 0.5)
              AND NOT (s1/s2 > needle_ratio AND s1 > needle_min_len_m)   (10, 0.02 m)
              AND filter_floaters(model, **floater_kwargs)  (provided defaults:
                  opacity > 0.1, s1 < 0.5 m, mean 8-NN distance <= 0.3 m)
      Each kept Gaussian contributes its mean plus `samples_per_gaussian` (default 4)
      points drawn from its 1-sigma disk in the plane of its two largest axes, so
      large flat splats cover the area they actually render.
    method="rendered_depth": render expected depth at the given views (kwargs
      poses, intrinsics, width, height, stride=4) and back-project the pixels whose
      accumulated opacity >= alpha_min (0.5) -- the surface the training views see.

    With return_info=True also returns a dict of counts (what each rule removed).
    """
    rng = np.random.default_rng(kwargs.get("seed", 0))
    info = {"method": method, "n_gaussians": model.n_gaussians}
    if method == "opacity_threshold":
        p = dict(opacity_min=kwargs.get("opacity_min", 0.5),
                 needle_ratio=kwargs.get("needle_ratio", 10.0),
                 needle_min_len_m=kwargs.get("needle_min_len_m", 0.02),
                 floater_kwargs=kwargs.get("floater_kwargs"))
        m = _anisotropy_masks(model, **p)
        info.update({k: v for k, v in p.items() if k != "floater_kwargs"},
                    floater_kwargs=p["floater_kwargs"] or "filter_floaters defaults",
                    removed_low_opacity=int((~m["opaque"]).sum()),
                    removed_needle=int((m["opaque"] & m["needle"]).sum()),
                    removed_floater=int((m["opaque"] & ~m["needle"] & ~m["not_floater"]).sum()),
                    kept=int(m["keep"].sum()))
        k = kwargs.get("samples_per_gaussian", 4)
        mu, sc = model.means[m["keep"]].astype(np.float64), model.scales[m["keep"]].astype(np.float64)
        pts = [mu]
        if k > 0 and len(mu):
            from rob498.se3 import quat_to_rot
            R = np.stack([quat_to_rot(q) for q in model.rotations[m["keep"]]])
            order = np.argsort(-sc, axis=1)                      # local axes, largest first
            for _ in range(k):
                z = np.zeros_like(sc)
                rows = np.arange(len(sc))
                for j in (0, 1):                                 # the two largest axes
                    ax = order[:, j]
                    z[rows, ax] = rng.normal(size=len(sc)).clip(-1, 1) * sc[rows, ax]
                pts.append(mu + np.einsum("nij,nj->ni", R, z))
        pts = np.concatenate(pts)
    elif method == "rendered_depth":
        from rob498.io3d import depth_to_points
        from rob498.se3 import transform_points
        stride = kwargs.get("stride", 4)
        K = np.asarray(kwargs["intrinsics"], dtype=float)
        w, h = kwargs["width"], kwargs["height"]
        alpha_min = kwargs.get("alpha_min", 0.5)
        Ks = K.copy(); Ks[:2] /= stride
        ws, hs = w // stride, h // stride
        pts = []
        for T in np.asarray(kwargs["poses"]):
            ed = render_splats(model, T[None], Ks, ws, hs, mode="ED")[0, ..., 0]
            alpha = _render_alpha(model, T, Ks, ws, hs)
            d = np.where(alpha >= alpha_min, ed, 0.0)
            p, _ = depth_to_points(d, Ks, depth_scale=1.0, max_depth=kwargs.get("max_depth", 8.0))
            pts.append(transform_points(T, p))
        pts = np.concatenate(pts)
        info.update(stride=stride, alpha_min=alpha_min, n_views=len(kwargs["poses"]))
    else:
        raise ValueError(f"unknown method {method!r}")
    vox = kwargs.get("voxel_m", 0.005)
    if vox and len(pts):
        _, first = np.unique(np.floor(pts / vox).astype(np.int64), axis=0, return_index=True)
        pts = pts[first]
    info["n_points"] = len(pts); info["voxel_downsample_m"] = vox
    return (pts, info) if kwargs.get("return_info") else pts


def _render_alpha(model, T, K, w, h, device="cuda"):
    import torch
    from gsplat import rasterization
    from rob498.se3 import inverse
    means, quats, scales, opac, sh = _to_torch_params(model, device)
    with torch.no_grad():
        _, alpha, _ = rasterization(means, quats, scales, opac, sh,
                                    torch.as_tensor(inverse(T), dtype=torch.float32, device=device)[None],
                                    torch.as_tensor(K, dtype=torch.float32, device=device)[None],
                                    w, h, sh_degree=0, packed=False)
    return alpha[0, ..., 0].cpu().numpy()


def evaluate_geometry(surface_points: np.ndarray, gt_mesh_points: np.ndarray,
                      threshold: float = 0.05):
    """Accuracy and completeness against ground truth.  [C3, 6 pts]

    Call ``rob498.metrics.accuracy_completeness`` with the lab's fixed threshold
    (``--recon-threshold``), the same one D3 uses -- the point of holding it
    fixed is that the splat and feed-forward numbers become comparable -- and
    return its ``ReconResult``.

    Then answer the actual question: how does your PSNR ordering relate to your
    geometric accuracy ordering? If the model with the best PSNR does not have
    the best accuracy, say why. The mechanism is usually that view synthesis is
    rewarded for reproducing appearance from the training viewpoints and is
    indifferent to where the geometry actually sits along the ray.
    """
    from rob498.metrics import accuracy_completeness
    return accuracy_completeness(np.asarray(surface_points), np.asarray(gt_mesh_points), threshold)
