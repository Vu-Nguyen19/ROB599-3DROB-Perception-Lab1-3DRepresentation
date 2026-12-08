"""Lab 1 Part E -- The downstream task.  [40 pts]

THE TRAP IN THIS LAB, restated: three pipelines and a table of PSNR values,
concluding that the highest number wins, fails this part -- 40 of the lab's 100
points. The question is not which representation reconstructs best. It is which
one a robot can use.

The query harness below is PROVIDED and you should not modify it. E2 requires
the query procedure held fixed across representations so the comparison is about
the representation and not your query code. If each representation gets its own
bespoke query implementation, the comparison measures your three implementations
and the finding is worthless. What you implement is one `occupancy_query`
per representation behind a common interface.

The three representations are the ones Parts B-D built -- the segmented sensor
point cloud (B), the splats (C), and the feed-forward reconstruction (D) -- plus
a TSDF fused from the same depth, as the baseline every row is read against.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class OccupancyQuery(ABC):
    """One representation's answer to "is the point x occupied?".

    This interface is the whole lab in miniature. "Is the point x occupied?" has
    a different procedure and a different asymptotic cost for each of the three
    representations, and for a splat model the answer is not even well defined
    -- a Gaussian has support everywhere, so any occupancy answer depends on a
    threshold you chose. Implement one subclass per representation, and state in
    your report what each is really thresholding and what it costs per query.

    ROBOT RADIUS. Every subclass takes ``robot_radius_m``. With r > 0,
    ``is_occupied(x)`` asks whether a sphere of radius r centred at x touches
    the scene -- the configuration-space obstacle of a spherical robot, which is
    what collision checking needs. With r = 0 it is point occupancy. Use the SAME
    r for every representation and for :func:`label_ground_truth_occupancy`.
    """

    name: str = "unnamed"

    @abstractmethod
    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        """(N, 3) points -> (N,) boolean occupancy."""

    @abstractmethod
    def memory_mb(self) -> float:
        """Resident size of the representation, in MB. Measure, do not estimate."""

    def describe(self) -> str:
        """One sentence on what is being thresholded. Quote it in E2 and E4."""
        return f"{self.name}: no description provided"


@dataclass
class QueryTiming:
    """Latency of a batch of queries, for the summary table's latency column."""

    total_s: float
    n_queries: int

    @property
    def per_query_ms(self) -> float:
        return 1000.0 * self.total_s / max(self.n_queries, 1)


def time_queries(q: OccupancyQuery, points: np.ndarray, repeats: int = 3) -> QueryTiming:
    """PROVIDED. Time a batch of occupancy queries, best of `repeats`.

    Best-of rather than mean, to reduce the effect of an unlucky GC pause or a
    competing job on the cluster. Say `repeats` in your report.
    """
    import time

    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        q.is_occupied(points)
        best = min(best, time.perf_counter() - t0)
    return QueryTiming(total_s=best, n_queries=len(points))


def sample_configurations(
    bounds_min: np.ndarray, bounds_max: np.ndarray, n: int = 2000, seed: int = 0
) -> np.ndarray:
    """PROVIDED. Uniformly sample (n, 3) positions in an axis-aligned box.

    Provided so that every student queries the SAME distribution of points given
    the same seed, which makes your false-negative rates comparable to a
    classmate's. Report the seed.
    """
    rng = np.random.default_rng(seed)
    lo = np.asarray(bounds_min, dtype=float)
    hi = np.asarray(bounds_max, dtype=float)
    return rng.uniform(lo, hi, size=(n, 3))


def _raycasting_scene(vertices, faces):
    import open3d as o3d

    tm = o3d.t.geometry.TriangleMesh()
    tm.vertex.positions = o3d.core.Tensor(np.asarray(vertices, np.float32))
    tm.triangle.indices = o3d.core.Tensor(np.asarray(faces, np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tm)
    return scene


def observed_mask(points, poses, K, width, height, gt_mesh_vertices, gt_mesh_faces,
                  robot_radius_m: float = 0.0) -> np.ndarray:
    """PROVIDED. (N,) True where some camera saw the point.  [E1]

    A point counts as observed when it projects into at least one of the given
    camera views and lies no further from that camera than the ground-truth
    surface at that pixel, plus ``robot_radius_m``. Everything else -- behind a
    wall, inside a cabinet, outside every view -- is unobserved. No
    representation built from these images can know anything about unobserved
    space, so scoring it would measure luck, not the representation.
    """
    import open3d as o3d

    from rob498.se3 import inverse

    scene = _raycasting_scene(gt_mesh_vertices, gt_mesh_faces)
    pts = np.asarray(points, float)
    seen = np.zeros(len(pts), bool)
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    dirs_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    for T in poses:
        dirs = dirs_c @ T[:3, :3].T
        rays = np.hstack([np.broadcast_to(T[:3, 3], dirs.shape), dirs]).astype(np.float32)
        depth = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(height, width)
        pc = pts @ inverse(T)[:3, :3].T + inverse(T)[:3, 3]
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            px = np.round(K[0, 0] * pc[:, 0] / z + K[0, 2]).astype(int)
            py = np.round(K[1, 1] * pc[:, 1] / z + K[1, 2]).astype(int)
        ok = (z > 0) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
        dd = np.full(len(pts), -np.inf)
        dd[ok] = depth[py[ok], px[ok]]
        seen |= ok & (z <= dd + robot_radius_m)
    return seen


def sample_task_configurations(scene, n: int = 2000, seed: int = 0, robot_radius_m: float = 0.15,
                               cameras: list[str] | None = None, oversample: int = 10) -> np.ndarray:
    """PROVIDED. The (n, 3) configurations Part E is evaluated on.  [E1]

    Draws candidates with :func:`sample_configurations` in ``scene.bounds()``
    and keeps the first ``n`` that :func:`observed_mask` accepts, so everyone
    with the same seed and radius gets the same points. ``scene`` is a
    :class:`dataset.EvalScene`. Pass these points to
    :func:`label_ground_truth_occupancy` and :func:`evaluate_representations`,
    and report the seed and radius.
    """
    v, f = scene.gt_mesh()
    lo, hi = scene.bounds()
    cams = scene.names if cameras is None else cameras
    for factor in (oversample, oversample * 5):
        cand = sample_configurations(lo, hi, n=n * factor, seed=seed)
        keep = observed_mask(cand, scene.poses(cams), scene.K, scene.width, scene.height, v, f,
                             robot_radius_m)
        if keep.sum() >= n:
            return cand[keep][:n]
    raise RuntimeError(f"only {int(keep.sum())} of {n * factor} samples are in observed space")


def evaluate_representations(
    queries: list[OccupancyQuery],
    test_points: np.ndarray,
    gt_occupied: np.ndarray,
) -> dict[str, dict]:
    """PROVIDED. Run the identical evaluation across every representation.

    This is the fixed procedure E2 requires. Returns a dict keyed by
    representation name, each holding the binary rates from
    ``rob498.metrics.binary_rates`` plus latency and memory.

    Read the false-NEGATIVE rate first. For collision checking a false negative
    is a collision and a false positive is a detour, and E1 asks you to say what
    each costs. They are not symmetric and a single accuracy number hides it.
    """
    from rob498.metrics import binary_rates

    gt = np.asarray(gt_occupied).astype(bool)
    if len(gt) != len(test_points):
        raise ValueError(f"{len(gt)} labels for {len(test_points)} points")

    out: dict[str, dict] = {}
    for q in queries:
        pred = np.asarray(q.is_occupied(test_points)).astype(bool)
        if pred.shape != gt.shape:
            raise ValueError(
                f"{q.name}.is_occupied returned {pred.shape}, expected {gt.shape}")
        rates = binary_rates(pred, gt)
        timing = time_queries(q, test_points)
        out[q.name] = {
            **rates,
            "query_latency_ms": timing.per_query_ms,
            "memory_mb": q.memory_mb(),
            "description": q.describe(),
        }
    return out


def find_ranking_flip(
    fidelity: dict[str, float], task: dict[str, float], higher_is_better_task: bool = True
) -> list[tuple[str, str]]:
    """PROVIDED. Find pairs whose fidelity and task rankings disagree.  [E3]

    Args:
        fidelity: representation name -> fidelity score (higher is better).
        task: representation name -> task metric.

    Returns:
        Pairs (a, b) where a beats b on fidelity but loses on the task. A tie on
        either metric is not a flip.

    This finds the flip mechanically; it does not explain it, and E3 is graded
    on the explanation. If the list comes back empty, that is a reportable
    result -- E3 gives full credit for a well-supported negative -- but check
    first that your fidelity metric is the one that should rank things (PSNR
    ranks rendering, not geometry) before concluding no flip exists.
    """
    flips = []
    for a in fidelity:
        for b in fidelity:
            if a == b or a not in task or b not in task:
                continue
            better_fid = fidelity[a] > fidelity[b]
            worse_task = task[a] < task[b] if higher_is_better_task else task[a] > task[b]
            if better_fid and worse_task:
                flips.append((a, b))
    return flips


# --------------------------------------------------------------------------- #
# YOU WRITE THESE -- one subclass per representation
# --------------------------------------------------------------------------- #
# Shared choices (stated once, used by every representation and by the GT):
#   * Robot = sphere of radius r (--robot-radius); "occupied at x" = the sphere
#     centred at x touches the scene.
#   * Point-set representations (B, D) answer with one nearest-neighbour query on
#     a KD-tree: occupied <=> min_i |x - p_i| <= r. O(log N) per query.
#   * Queries run single-threaded on the CPU (workers=1) for every
#     representation, so the latency column compares data structures, not cores.
#   * memory_mb() is MEASURED: arrays by .nbytes, KD-trees by their serialised
#     size (nodes + index + point copy), i.e. what must be held to answer queries.
def _measured_mb(*objs) -> float:
    import pickle
    total = 0
    for o in objs:
        if o is None:
            continue
        if isinstance(o, np.ndarray):
            total += o.nbytes
        else:
            total += len(pickle.dumps(o, protocol=pickle.HIGHEST_PROTOCOL))
    return total / 2 ** 20


def _point_threshold(robot_radius_m: float, kwargs) -> float:
    """Contact distance for point sets: r, plus `tol_m` (default 0 when r > 0;
    2 cm when r == 0, since a sampled surface has no thickness)."""
    tol = kwargs.get("tol_m", 0.0 if robot_radius_m > 0 else 0.02)
    return float(robot_radius_m) + float(tol)


class _KDTreeOccupancy(OccupancyQuery):
    """occupied(x) <=> distance from x to the nearest stored point <= threshold."""

    def _build(self, points: np.ndarray, threshold: float, voxel_m: float | None = None):
        from scipy.spatial import cKDTree
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(1)]
        if voxel_m:                                     # one point per voxel: bounded density
            _, first = np.unique(np.floor(pts / voxel_m).astype(np.int64), axis=0, return_index=True)
            pts = pts[np.sort(first)]
        self.points = pts
        self.threshold = float(threshold)
        self.tree = cKDTree(pts) if len(pts) else None

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        x = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if self.tree is None:
            return np.zeros(len(x), bool)
        d, _ = self.tree.query(x, k=1, distance_upper_bound=self.threshold * (1 + 1e-9) + 1e-12,
                               workers=1)
        return d <= self.threshold

    def memory_mb(self) -> float:
        return _measured_mb(self.tree)          # the tree holds its own copy of the points


def _quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], 1)


class TSDFOccupancy(OccupancyQuery):
    """Occupancy from a TSDF baseline.  [E2]

    Fuse the TSDF from the dataset's training-view depth and poses with Open3D's
    ``open3d.pipelines.integration.UniformTSDFVolume``. That is permitted: the
    TSDF is the baseline here, not the thing assessed. The occupancy query on it
    is yours. ``extract_volume_tsdf()`` returns the dense grid -- (res**3, 2)
    rows of (tsdf, weight), x-major, tsdf normalised by ``sdf_trunc`` -- and
    trilinear interpolation of it at the query point, compared against the
    robot radius, is O(1) per query: the honest advantage of a grid, and worth
    saying out loud. (``ScalableTSDFVolume`` is the right class for extracting
    a mesh, but it does not expose its voxels for querying.)

    Three conventions bite here. ``integrate`` takes the WORLD-TO-CAMERA
    extrinsic, the inverse of the ``T_wc`` the dataset gives you. Voxels with
    weight 0 were never observed, and their tsdf of 0 is not "on the surface" --
    decide whether unobserved space is occupied, and say so. And the truncation
    distance must exceed the robot radius, or every query beyond it reads as free.
    """

    name = "tsdf"

    def __init__(self, depths, poses, intrinsics, voxel_size_m: float = 0.04,
                 robot_radius_m: float = 0.0, **kwargs):
        """`depths` (V, H, W) metres, `poses` (V, 4, 4) camera-to-world.

        Query: s(x) = trilinear interpolation of the fused signed distance (metres)
        over the 8 surrounding voxel centres; occupied <=> s(x) <= r. Unobserved
        voxels (weight 0) are skipped in the interpolation; if the observed corners
        carry < half the interpolation weight, x is UNKNOWN, and unknown is
        reported occupied (`unobserved_occupied=True`): a collision checker must
        not drive into space nobody has seen. sdf_trunc = max(3 voxels, r + 2
        voxels) > r, so free space beyond the truncation band still reads free.
        kwargs: sdf_trunc_m, unobserved_occupied, max_depth_m (10), bounds (lo, hi),
        keep_surface (store the zero-crossing points as `.surface_points`),
        distance ("projective" = the TSDF as fused; "esdf" = Euclidean distance to its
        zero crossing, see below).
        """
        import open3d as o3d

        from rob498.se3 import inverse

        depths = np.asarray(depths, dtype=np.float32)
        poses = np.asarray(poses, dtype=np.float64)
        K = np.asarray(intrinsics, dtype=np.float64)
        n_views, h, w = depths.shape
        self.r = float(robot_radius_m)
        self.voxel = float(voxel_size_m)
        self.trunc = float(kwargs.get("sdf_trunc_m", max(3 * self.voxel, self.r + 2 * self.voxel)))
        self.unobserved_occupied = bool(kwargs.get("unobserved_occupied", True))
        max_depth = float(kwargs.get("max_depth_m", 10.0))

        if kwargs.get("bounds") is not None:
            lo, hi = (np.asarray(b, dtype=np.float64) for b in kwargs["bounds"])
        else:                                   # extent of what the depth actually saw
            from rob498.io3d import depth_to_points
            from rob498.se3 import transform_points
            ext = [poses[:, :3, 3]]
            for d, T in zip(depths, poses):
                pc, _ = depth_to_points(d[::8, ::8], np.diag([1 / 8, 1 / 8, 1]) @ K,
                                        depth_scale=1.0, max_depth=max_depth)
                ext.append(transform_points(T, pc))
            ext = np.concatenate(ext)
            lo, hi = ext.min(0), ext.max(0)
        lo, hi = lo - self.trunc - self.voxel, hi + self.trunc + self.voxel
        dims = np.ceil((hi - lo) / self.voxel).astype(int)
        res = int(dims.max())
        vol = o3d.pipelines.integration.UniformTSDFVolume(
            length=res * self.voxel, resolution=res, sdf_trunc=self.trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor, origin=lo)
        intr = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        blank = o3d.geometry.Image(np.zeros((h, w, 3), np.uint8))
        for d, T in zip(depths, poses):
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                blank, o3d.geometry.Image(np.ascontiguousarray(d)), depth_scale=1.0,
                depth_trunc=max_depth, convert_rgb_to_intensity=False)
            vol.integrate(rgbd, intr, inverse(T))           # integrate wants world-to-camera
        # (res**3, 2) rows of (tsdf / sdf_trunc, weight), x-major; voxel (i, j, k) is
        # centred at origin + (ijk + 0.5) * voxel (checked on a synthetic wall).
        g = np.asarray(vol.extract_volume_tsdf(), dtype=np.float32).reshape(res, res, res, 2)
        if kwargs.get("keep_surface"):                       # zero-crossing points, for fidelity only
            self.surface_points = np.asarray(vol.extract_point_cloud().points)
        del vol
        g = g[: dims[0], : dims[1], : dims[2]]              # keep the box, not the cube
        self.sdf = np.ascontiguousarray(g[..., 0] * self.trunc)   # metres
        self.observed = np.ascontiguousarray(g[..., 1] > 0)
        self.origin = lo
        self.n_views = n_views
        self.distance = kwargs.get("distance", "projective")
        if self.distance == "esdf":
            # The stored TSDF is a PROJECTIVE distance (along each camera ray, averaged
            # over views): at oblique incidence it overestimates the Euclidean distance
            # by 1/cos(angle). Planners convert it to a Euclidean distance field first
            # (Voxblox-style): surface = observed voxels whose sdf changes sign against
            # an observed 6-neighbour; ESDF = Euclidean distance transform to that set
            # (voxel-level accuracy, error <= half a voxel), then the same trilinear
            # query and threshold as below.
            from scipy.ndimage import distance_transform_edt
            sg, ob = self.sdf, self.observed
            surf = np.zeros_like(ob)
            for ax in range(3):
                a = [slice(None)] * 3; b = [slice(None)] * 3
                a[ax], b[ax] = slice(0, -1), slice(1, None)
                a, b = tuple(a), tuple(b)
                cross = ob[a] & ob[b] & (np.sign(sg[a]) != np.sign(sg[b]))
                surf[a] |= cross & (np.abs(sg[a]) <= np.abs(sg[b]))
                surf[b] |= cross & (np.abs(sg[b]) < np.abs(sg[a]))
            self.sdf = (distance_transform_edt(~surf) * self.voxel).astype(np.float32)
            self.n_surface_voxels = int(surf.sum())

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        x = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        p = (x - self.origin) / self.voxel - 0.5               # continuous voxel-centre index
        i0 = np.floor(p).astype(np.int64)
        f = p - i0
        dims = np.array(self.sdf.shape)
        num = np.zeros(len(x)); den = np.zeros(len(x))
        for c in range(8):
            off = np.array([(c >> 2) & 1, (c >> 1) & 1, c & 1])
            idx = i0 + off
            inside = ((idx >= 0) & (idx < dims)).all(1)
            wgt = np.prod(np.where(off, f, 1 - f), axis=1)
            ii = np.where(inside[:, None], idx, 0)
            obs = inside & self.observed[ii[:, 0], ii[:, 1], ii[:, 2]]
            wgt = np.where(obs, wgt, 0.0)
            num += wgt * self.sdf[ii[:, 0], ii[:, 1], ii[:, 2]]
            den += wgt
        known = den >= 0.5
        s = np.divide(num, den, out=np.full(len(x), np.inf), where=den > 0)
        return np.where(known, s <= self.r, self.unobserved_occupied)

    def memory_mb(self) -> float:
        return _measured_mb(self.sdf, self.observed)

    def describe(self) -> str:
        kind = ("Euclidean distance (ESDF) to the zero crossing of" if self.distance == "esdf"
                else "projective signed distance of")
        return (f"tsdf: trilinear {kind} {self.n_views} fused depth views "
                f"({self.voxel*100:.0f} cm voxels, trunc {self.trunc*100:.0f} cm) thresholded at "
                f"s(x) <= r; unobserved space counted {'occupied' if self.unobserved_occupied else 'free'}")


class SplatOccupancy(OccupancyQuery):
    """Occupancy from your 3DGS model.  [E2 -- and the crux of E3]

    State precisely what quantity you are thresholding, and why the answer is
    not well defined. A Gaussian has support everywhere, so any occupancy answer
    depends on a threshold you chose;
    accumulated opacity along a ray, density at the point, and distance to the
    nearest Gaussian centre scaled by its covariance are all defensible and they
    disagree. Pick one, define it in an equation, and note what the others would
    have given.

    The robot radius has a clean form here: a sphere of radius r swept against a
    Gaussian with covariance Sigma behaves, to second order, like a Gaussian with
    covariance ``Sigma + r**2 I``.
    """

    name = "3dgs"

    def __init__(self, model, robot_radius_m: float = 0.0, **kwargs):
        """`model` is a :class:`splatting.SplatModel`, floaters handled your way.

        Thresholded quantity: the robot-inflated, opacity-weighted peak response

            o_r(x) = max_i  alpha_i exp(-1/2 (x - mu_i)^T (Sigma_i + r^2 I)^-1 (x - mu_i)),
            occupied  <=>  o_r(x) >= tau        (tau = 0.5 by default)

        i.e. x is within the tau-level set of at least one Gaussian after each
        Gaussian is grown by the robot sphere (Sigma + r^2 I). MAX, not sum: a sum
        (density) lets many faint Gaussians -- the haze 3DGS uses for view-dependent
        effects -- add up to an obstacle; accumulated opacity along a ray would need
        a viewpoint, which an occupancy query does not have.
        kwargs: tau (0.5), keep (boolean mask over the model's Gaussians, e.g. the
        C2 rule's `keep`, applied before the threshold).

        Cost: Gaussians are binned by their support radius
        rho_i = sqrt(2 ln(alpha_i / tau) (s_max,i^2 + r^2)) -- beyond it o_r < tau --
        with one KD-tree per bin; a query gathers the candidates within each bin's
        radius and evaluates the exact Mahalanobis term. O(log N + k) per query,
        with k the Gaussians whose support covers x.
        """
        from scipy.spatial import cKDTree

        self.r = float(robot_radius_m)
        self.tau = float(kwargs.get("tau", 0.5))
        sel = np.asarray(model.opacities) > self.tau          # alpha <= tau can never reach tau
        if kwargs.get("keep") is not None:
            sel &= np.asarray(kwargs["keep"], bool)
        self.n_total, self.n_used = len(model.opacities), int(sel.sum())
        mu = np.asarray(model.means)[sel].astype(np.float64)
        sc = np.asarray(model.scales)[sel].astype(np.float64)
        a = np.asarray(model.opacities)[sel].astype(np.float64)
        R = _quat_xyzw_to_rot(np.asarray(model.rotations)[sel])
        self.R = R.astype(np.float32)                          # local axes -> world
        self.inv_var = (1.0 / (sc ** 2 + self.r ** 2)).astype(np.float32)
        self.log_a_over_tau = np.log(a / self.tau).astype(np.float32)
        rho = np.sqrt(2 * np.log(a / self.tau) * (sc.max(1) ** 2 + self.r ** 2))
        self.mu = mu.astype(np.float32)
        # bins of support radius, factor-2 wide
        b = np.floor(np.log2(np.maximum(rho, 1e-4) / 1e-4)).astype(int)
        self.bins = []
        for v in np.unique(b):
            ids = np.flatnonzero(b == v)
            self.bins.append((cKDTree(mu[ids]), ids.astype(np.int64), float(rho[ids].max())))

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        x = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        occ = np.zeros(len(x), bool)
        for tree, ids, rad in self.bins:
            todo = np.flatnonzero(~occ)
            if not len(todo):
                break
            cand = tree.query_ball_point(x[todo], rad, workers=1)
            lens = np.fromiter((len(c) for c in cand), dtype=np.int64, count=len(cand))
            if not lens.sum():
                continue
            qi = np.repeat(todo, lens)
            gi = ids[np.concatenate([np.asarray(c, dtype=np.int64) for c in cand if len(c)])]
            d = x[qi] - self.mu[gi]                               # (M, 3) world
            dl = np.einsum("mji,mj->mi", self.R[gi], d)           # R^T d: Gaussian's local frame
            m = np.einsum("mi,mi->m", dl * dl, self.inv_var[gi])
            hit = 0.5 * m <= self.log_a_over_tau[gi]              # alpha exp(-m/2) >= tau
            occ[qi[hit]] = True
        return occ

    def memory_mb(self) -> float:
        return _measured_mb(self.mu, self.R, self.inv_var, self.log_a_over_tau,
                            *[t for t, _, _ in self.bins], *[i for _, i, _ in self.bins])

    def describe(self) -> str:
        return (f"3dgs: max_i alpha_i exp(-1/2 d^T (Sigma_i + r^2 I)^-1 d) >= tau={self.tau} over "
                f"{self.n_used:,} of {self.n_total:,} Gaussians (alpha > tau)")


class FeedForwardOccupancy(_KDTreeOccupancy):
    """Occupancy from the VGGT reconstruction.  [E2]

    Remember D2's scale factor. If you aligned with Sim(3) to report ATE, the
    raw geometry is NOT in metres, and a collision check in the wrong units will
    look like a catastrophic failure of the representation when it is actually a
    units bug in your query. Fix the scale, then evaluate, and say in the report
    that you did -- a robot that needs metric distances cannot apply a scale it
    learns from ground truth it does not have, which is itself the finding.
    """

    name = "vggt"

    def __init__(self, result, sim3, robot_radius_m: float = 0.0, **kwargs):
        """`result` is a :class:`feedforward.FeedForwardResult`; `sim3` is
        ``align_to_ground_truth(...)["sim3"]``, which puts it in metres.

        The confidence-filtered depth points are mapped by the Sim(3) (scale
        included -- the scale comes from GT poses, which a deployed robot would not
        have), voxel-downsampled at `voxel_m` (1 cm), and put in a KD-tree:
        occupied <=> nearest point within r.
        """
        from feedforward import apply_sim3
        pts = apply_sim3(np.asarray(sim3, dtype=np.float64), np.asarray(result.points, dtype=np.float64))
        self.scale = float(np.cbrt(abs(np.linalg.det(np.asarray(sim3)[:3, :3]))))
        self._build(pts, _point_threshold(robot_radius_m, kwargs), kwargs.get("voxel_m", 0.01))

    def describe(self) -> str:
        return (f"vggt: distance to nearest of {len(self.points):,} confidence-filtered depth points, "
                f"Sim(3)-scaled x{self.scale:.2f} to metres, <= {self.threshold:.2f} m")


class SegmentationOccupancy(_KDTreeOccupancy):
    """Occupancy from the Part B representation: the segmented sensor cloud.  [E2]

    The sensor's own points (back-projected training-view depth,
    ``dataset.EvalScene.fused_points``), labelled by your Part B model. Which
    predicted classes count as obstacles is part of your E1 definition: for a
    robot that drives on the floor the floor is not an obstacle, and this is
    the row where B3's "did mIoU measure what the task needed?" gets answered
    with a number.
    """

    name = "segmentation"

    def __init__(self, points, labels, obstacle_classes, robot_radius_m: float = 0.0,
                 **kwargs):
        """`points` (N, 3) world frame, metres; `labels` (N,) predicted classes.

        Only points whose PREDICTED class is in `obstacle_classes` are kept;
        occupied <=> nearest kept point within r. Which classes those are is the
        task definition (E1): every class for "touches any surface", everything but
        floor for a ground robot that may roll on the floor.
        """
        labels = np.asarray(labels).reshape(-1)
        keep = np.isin(labels, np.asarray(list(obstacle_classes)))
        self.n_total = len(labels)
        self.obstacle_classes = sorted(int(c) for c in obstacle_classes)
        self._build(np.asarray(points)[keep], _point_threshold(robot_radius_m, kwargs),
                    kwargs.get("voxel_m"))

    def describe(self) -> str:
        return (f"segmentation: distance to nearest sensor point predicted as one of "
                f"{len(self.obstacle_classes)} obstacle classes ({len(self.points):,} of "
                f"{self.n_total:,} points), <= {self.threshold:.2f} m")


def label_ground_truth_occupancy(
    points: np.ndarray, gt_mesh_vertices: np.ndarray, gt_mesh_faces: np.ndarray,
    robot_radius_m: float = 0.0,
) -> np.ndarray:
    """Label sampled configurations against the ground-truth mesh.  [E1, 8 pts]

    Returns (N,) boolean, True = in collision.

    E1 asks you to define your metric formally BEFORE running anything, and this
    function is where the definition lives. Decisions to state explicitly: is a
    point inside the mesh in collision, or within `robot_radius_m` of the
    surface? What happens for a query outside the scanned volume -- collision,
    free, or excluded? Those choices move the numbers more than the choice of
    representation does, which is exactly why they belong in the report.

    A scanned room mesh is not watertight, so an inside/outside test on it
    (ray parity, or the sign of Open3D's ``compute_signed_distance``) is not
    reliable: a closed room makes all of its free space read as "inside".
    Unsigned distance to the surface, compared against ``robot_radius_m``, is
    always well defined; restricting the sampled configurations to observed
    space keeps the interiors of furniture out of the count, and
    :func:`sample_task_configurations` already does that for you.

    Definition used: in collision <=> unsigned distance from x to the nearest GT
    triangle <= robot_radius_m (exact point-triangle distance, Open3D
    RaycastingScene.compute_distance). Queries outside the scanned volume are not
    labelled here: sample_task_configurations only returns observed points. To
    make some surfaces traversable (e.g. the floor for a ground robot), pass the
    mesh without those faces.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros(0, bool)
    import open3d as o3d
    scene = _raycasting_scene(gt_mesh_vertices, gt_mesh_faces)
    d = scene.compute_distance(o3d.core.Tensor(pts)).numpy()
    return d <= robot_radius_m
