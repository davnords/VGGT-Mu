"""Refinement of predicted cameras by triangulation and bundle adjustment, on the GPU.

After Keystone (Aung et al., "Proper Refinement Matters More Than Accurate SfM Initialization", 2026, MIT): only
the predicted cameras are used. The matches are verified by RANSAC, and every round triangulates tracks at the
current cameras and runs bundle adjustment with outlier filtering. The first round uses every match as a
two-view track; later rounds link the matches that agree with the current cameras into tracks, so that wrong
matches cannot chain distinct points together. Everything is batched over pairs, tracks and observations: RANSAC
on all pairs at once, tracks by label propagation, and Levenberg-Marquardt with the points eliminated by a Schur
complement and a dense Cholesky solve over the cameras.

Cameras are pinhole with one focal length, in pixels of the original images; ``Cameras.group`` shares one focal
length (and principal point) between images.
"""

import math
from dataclasses import dataclass, replace

import torch

NUM_ROUNDS = 5  # rounds of triangulation and refinement
NUM_INNER = 3  # bundle adjustment and filtering per round, until less than MIN_CHANGE of the observations change
MIN_CHANGE = 0.001
BA_ITERATIONS = 30  # Levenberg-Marquardt iterations per bundle adjustment, at most
BA_TOLERANCE = 1e-4  # relative cost decrease below which bundle adjustment stops, before the final round
FINAL_TOLERANCE = 1e-6  # the same in the final round
RANSAC_ITERATIONS = 512
RANSAC_ERROR = 4.0  # px, Sampson error of two-view RANSAC
MIN_INLIERS = 15  # verified matches of a pair
MAX_ANGLE_ERROR = 2.0  # degrees between a viewing ray and its triangulated point
FIRST_ANGLE_ERROR = 10.0  # the same in the first round, halved every round down to MAX_ANGLE_ERROR
MAX_REPROJECTION_ERROR = 4.0  # px, observations are filtered above
FIRST_REPROJECTION_ERROR = 16.0  # the same in the first round, halved every round down to MAX_REPROJECTION_ERROR
MIN_TRIANGULATION_ANGLE = 1.5  # degrees
TWO_VIEW_MATCHES = 2**21  # matches (at most, sampled) used as two-view tracks in the first round
LOSS_SCALE = 1.0  # px, soft-L1 loss
POINT_DAMPING = 1e-4  # relative, of the points in bundle adjustment
PAIR_CHUNK = 2**21  # observation pairs per chunk of the Schur complement
REFERENCE_SIZE = 1600  # px, long side the pixel thresholds above are for; they scale with each image


@dataclass
class Cameras:
    """``R`` (N, 3, 3) and ``t`` (N, 3) camera-from-world; ``calib`` (G, 3) focal length and principal point of
    each camera group, ``group`` (N,) the group of each image."""

    R: torch.Tensor
    t: torch.Tensor
    calib: torch.Tensor
    group: torch.Tensor

    @property
    def centers(self) -> torch.Tensor:
        return -(self.R.mT @ self.t[..., None])[..., 0]


@dataclass
class Tracks:
    """Observations sorted by point: ``point`` (M,), ``image`` (M,), ``xy`` (M, 2) pixels, ``node`` (M,) keypoint
    ids; ``unit`` (N,) the pixel scale of each image (long side / REFERENCE_SIZE)."""

    point: torch.Tensor
    image: torch.Tensor
    xy: torch.Tensor
    node: torch.Tensor
    unit: torch.Tensor

    def subset(self, keep: torch.Tensor) -> "Tracks":
        point = torch.unique(self.point[keep], return_inverse=True)[1]
        return replace(self, point=point, image=self.image[keep], xy=self.xy[keep], node=self.node[keep])

    @property
    def num_points(self) -> int:
        return int(self.point.max()) + 1 if len(self.point) else 0


@dataclass
class Matches:
    """Verified matches between keypoint ids (image * K + keypoint) ``a`` and ``b`` (E,), of keypoints at pixels
    ``xy`` (N, K, 2); ``unit`` (N,) the pixel scale of each image (long side / REFERENCE_SIZE)."""

    a: torch.Tensor
    b: torch.Tensor
    xy: torch.Tensor
    unit: torch.Tensor

    def tracks(self, keep: torch.Tensor | None = None) -> "Tracks":
        """Tracks linking the matches in ``keep`` (all by default)."""
        a, b = (self.a, self.b) if keep is None else (self.a[keep], self.b[keep])
        return build_tracks(a, b, self.xy.shape[1], self.xy, self.unit)

    def two_view_tracks(self, limit: int = TWO_VIEW_MATCHES, seed: int = 0) -> "Tracks":
        """Every match (at most ``limit``, sampled) as a track of its own."""
        index = torch.arange(len(self.a), device=self.a.device)
        if len(index) > limit:
            gen = torch.Generator(index.device).manual_seed(seed)
            index = torch.randperm(len(index), generator=gen, device=index.device)[:limit].sort().values
        node = torch.stack([self.a[index], self.b[index]], 1).flatten()
        point = torch.arange(len(index), device=index.device).repeat_interleave(2)
        return Tracks(point=point, image=node // self.xy.shape[1], xy=self.xy.flatten(0, 1)[node], node=node, unit=self.unit)

    def consistent(self, cams: "Cameras", max_error: float = MAX_REPROJECTION_ERROR, chunk: int = 2**22) -> torch.Tensor:
        """Matches (E,) that agree with the cameras in 3D: every keypoint gets the median depth along its ray of its
        matches' two-view triangulations, and a match is kept when the consensus point of each of its keypoints
        reprojects within ``max_error`` px of the other (unlike an epipolar test, this rejects wrong matches along
        the epipolar line)."""
        K, flat, C = self.xy.shape[1], self.xy.flatten(0, 1), cams.centers
        chunks = list(zip(self.a.split(chunk), self.b.split(chunk)))
        rays, depth_a, depth_b = [], [], []
        for a, b in chunks:  # depths s along ra and t along rb of the closest points of the two rays
            i, j = a // K, b // K
            ra, rb = _ray(cams, i, flat[a]), _ray(cams, j, flat[b])
            w, c = C[i] - C[j], (ra * rb).sum(-1)
            d, e = (ra * w).sum(-1), (rb * w).sum(-1)
            den = (1 - c * c).clamp_min(1e-12)
            rays.append((ra, rb))
            depth_a.append((c * e - d) / den)
            depth_b.append((e - c * d) / den)
        node, depth = torch.cat([self.a, self.b]), torch.cat(depth_a + depth_b)
        order = torch.argsort(depth, stable=True)
        order = order[torch.argsort(node[order], stable=True)]  # by keypoint, then depth
        counts = torch.unique_consecutive(node[order], return_counts=True)[1]
        median = depth[order[torch.cumsum(counts, 0) - counts + (counts - 1) // 2]]
        consensus = torch.empty_like(depth).index_put_((order,), torch.repeat_interleave(median, counts))
        consensus_a, consensus_b = consensus.split(len(self.a))
        keep, offset = [], 0
        for (a, b), (ra, rb) in zip(chunks, rays):
            i, j, da, db = a // K, b // K, consensus_a[offset:offset + len(a)], consensus_b[offset:offset + len(a)]
            ok = (da > 0) & (db > 0)
            for X, image, other in ((C[i] + da[:, None] * ra, j, b), (C[j] + db[:, None] * rb, i, a)):
                p = (cams.R[image] @ X[..., None])[..., 0] + cams.t[image]
                calib = cams.calib[cams.group[image]]
                err = (calib[:, :1] * p[:, :2] / p[:, 2:] + calib[:, 1:] - flat[other]).norm(dim=-1) / self.unit[image]
                ok &= (p[:, 2] > 0) & (err < max_error)
            keep.append(ok)
            offset += len(a)
        return torch.cat(keep)


# --- two-view verification --------------------------------------------------------------------------------------


def _eight_point(x1: torch.Tensor, x2: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Fundamental matrices (..., 3, 3) with x2^T F x1 = 0 from weighted correspondences (..., M, 2) in
    normalized coordinates, rank 2."""
    a = torch.cat([x2[..., :1] * torch.cat([x1, torch.ones_like(x1[..., :1])], -1),
                   x2[..., 1:] * torch.cat([x1, torch.ones_like(x1[..., :1])], -1),
                   torch.cat([x1, torch.ones_like(x1[..., :1])], -1)], -1).double()
    F = torch.linalg.eigh(a.mT @ (weight.double()[..., None] * a))[1][..., 0].reshape(*a.shape[:-2], 3, 3)
    U, S, Vh = torch.linalg.svd(F)
    return (U @ torch.diag_embed(S * S.new_tensor([1, 1, 0])) @ Vh).float()


def _sampson(F: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Squared Sampson errors (..., H, M) of hypotheses F (..., H, 3, 3) for x1, x2 (..., M, 2)."""
    h1, h2 = (torch.cat([x, torch.ones_like(x[..., :1])], -1)[..., None, :, :] for x in (x1, x2))
    Fx1, Ftx2 = h1 @ F.mT, h2 @ F
    num = (h2 * Fx1).sum(-1) ** 2
    return num / (Fx1[..., :2].square().sum(-1) + Ftx2[..., :2].square().sum(-1)).clamp_min(1e-12)


def verify(x1: torch.Tensor, x2: torch.Tensor, valid: torch.Tensor, threshold: torch.Tensor, seed: int = 0,
           chunk: int = 8) -> torch.Tensor:
    """Inliers (B, M) of the epipolar geometry of B image pairs with matches x1, x2 (B, M, 2) in pixels, padded
    (``valid`` first in each row), by RANSAC with the eight-point method and two least-squares refits.
    ``threshold`` (B,) in pixels. The pairs are verified ``chunk`` at a time from one seeded generator, so the
    (pairs, RANSAC_ITERATIONS, matches) hypothesis tensors stay bounded on GPUs with little memory: with the
    full batch in one call they took a single multi-gigabyte allocation and crashed a 16 GB card (issue #3)."""
    if chunk < 1:
        raise ValueError(f"chunk must be at least 1, not {chunk}")
    if not len(x1):
        return torch.zeros_like(valid)
    gen = torch.Generator(x1.device).manual_seed(seed)
    return torch.cat([_verify_batch(x1[i:i + chunk], x2[i:i + chunk], valid[i:i + chunk], threshold[i:i + chunk], gen)
                      for i in range(0, len(x1), chunk)])


def _verify_batch(x1: torch.Tensor, x2: torch.Tensor, valid: torch.Tensor, threshold: torch.Tensor,
                  gen: torch.Generator) -> torch.Tensor:
    n = valid.sum(1)
    w = valid.float()[..., None]
    center = [(x * w).sum(1) / n[:, None].clamp_min(1) for x in (x1, x2)]
    spread = [((x - c[:, None]).norm(dim=-1) * valid).sum(1) / n.clamp_min(1) / math.sqrt(2) for x, c in zip((x1, x2), center)]
    y1, y2 = ((x - c[:, None]) / s[:, None, None].clamp_min(1e-9) for x, c, s in zip((x1, x2), center, spread))
    thr = (threshold / (0.5 * (spread[0] + spread[1])).clamp_min(1e-9)).square()[:, None]  # normalized units

    sample = (torch.rand(len(x1), RANSAC_ITERATIONS, 8, generator=gen, device=x1.device) * n[:, None, None]).long()
    take = lambda y: torch.gather(y[:, None].expand(-1, RANSAC_ITERATIONS, -1, -1), 2, sample[..., None].expand(-1, -1, -1, 2))
    F = _eight_point(take(y1), take(y2), torch.ones_like(sample, dtype=torch.float))
    inliers = (_sampson(F, y1, y2) < thr[..., None]) & valid[:, None]
    best = inliers.sum(-1).argmax(1)
    inliers = inliers[torch.arange(len(x1)), best]
    for _ in range(2):
        F = _eight_point(y1, y2, inliers.float())
        inliers = (_sampson(F[:, None], y1, y2)[:, 0] < thr) & valid
    return inliers & (inliers.sum(1, keepdim=True) >= MIN_INLIERS)


# --- tracks -----------------------------------------------------------------------------------------------------


def build_tracks(nodes1: torch.Tensor, nodes2: torch.Tensor, num_keypoints: int, xy: torch.Tensor, unit: torch.Tensor) -> Tracks:
    """Tracks from verified matches between keypoint ids (image * num_keypoints + keypoint): the connected
    components, keeping one keypoint per image and track (the first) and tracks of two or more images."""
    nodes, inverse = torch.unique(torch.cat([nodes1, nodes2]), return_inverse=True)
    a, b = inverse.chunk(2)
    label = torch.arange(len(nodes), device=nodes.device)
    while True:  # label propagation with pointer jumping
        m = torch.minimum(label[a], label[b])
        new = label.scatter_reduce(0, a, m, "amin").scatter_reduce(0, b, m, "amin")
        new = new[new]
        if torch.equal(new, label):
            break
        label = new
    image = nodes // num_keypoints
    order = torch.argsort(label * (int(image.max()) + 1) + image, stable=True)
    label, image, nodes = label[order], image[order], nodes[order]
    first = torch.ones_like(label, dtype=torch.bool)
    first[1:] = (label[1:] != label[:-1]) | (image[1:] != image[:-1])
    label, image, nodes = label[first], image[first], nodes[first]
    size = torch.unique_consecutive(label, return_counts=True)[1]
    keep = torch.repeat_interleave(size >= 2, size)
    point = torch.unique_consecutive(label[keep], return_inverse=True)[1]
    return Tracks(point=point, image=image[keep], xy=xy.flatten(0, 1)[nodes[keep]], node=nodes[keep], unit=unit)


# --- triangulation ----------------------------------------------------------------------------------------------


def _ray(cams: Cameras, image: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """Unit viewing rays (M, 3) in the world frame of pixels ``xy`` (M, 2) in ``image`` (M,)."""
    calib = cams.calib[cams.group[image]]
    d = torch.cat([(xy.to(calib.dtype) - calib[:, 1:]) / calib[:, :1], torch.ones_like(calib[:, :1])], -1)
    return torch.nn.functional.normalize((cams.R[image].mT @ d[..., None])[..., 0], dim=-1)


def _scatter(index: torch.Tensor, values: torch.Tensor, size: int) -> torch.Tensor:
    return values.new_zeros(size, *values.shape[1:]).index_add_(0, index, values)


def triangulation_angle(X: torch.Tensor, cams: Cameras, tracks: Tracks, mask: torch.Tensor) -> torch.Tensor:
    """Per point, the largest angle (degrees) between two of its viewing directions among the observations in
    ``mask``: the largest to the direction farthest from their mean (0 without observations)."""
    v = torch.nn.functional.normalize(X[tracks.point] - cams.centers[tracks.image], dim=-1)
    mean = torch.nn.functional.normalize(_scatter(tracks.point, v * mask[:, None], len(X)), dim=-1)
    cos = torch.where(mask, (v * mean[tracks.point]).sum(-1), 2.0)
    far = X.new_full((len(X),), 2.0).scatter_reduce(0, tracks.point, cos, "amin")
    is_far = mask & (cos == far[tracks.point])
    far_v = torch.zeros_like(X).index_put_((tracks.point[is_far],), v[is_far])
    cos = torch.where(mask, (v * far_v[tracks.point]).sum(-1), 2.0)
    return torch.rad2deg(torch.acos(X.new_ones(len(X)).scatter_reduce(0, tracks.point, cos, "amin").clamp(-1, 1)))


def triangulate(cams: Cameras, tracks: Tracks, max_angle_error: float = MAX_ANGLE_ERROR) -> tuple[torch.Tensor, torch.Tensor]:
    """Points (P, 3) closest to their viewing rays (weighted by inverse squared distance) and the observations
    within ``max_angle_error`` degrees of them and in front of the camera, refit twice to the inliers."""
    d, C = _ray(cams, tracks.image, tracks.xy), cams.centers[tracks.image]
    A = torch.eye(3, dtype=d.dtype, device=d.device) - d[:, :, None] * d[:, None, :]
    w = torch.ones_like(d[:, 0])
    P = tracks.num_points
    for _ in range(3):
        X = torch.linalg.solve(_scatter(tracks.point, w[:, None, None] * A, P) + 1e-9 * torch.eye(3, dtype=d.dtype, device=d.device),
                               _scatter(tracks.point, w[:, None] * (A @ C[..., None])[..., 0], P))
        v = X[tracks.point] - C
        dist = v.norm(dim=-1)
        inlier = (v * d).sum(-1) > dist * math.cos(math.radians(max_angle_error))
        w = inlier / dist.square().clamp_min(1e-12)
    return X, inlier


# --- bundle adjustment ------------------------------------------------------------------------------------------


def _skew(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[..., 0])
    return torch.stack([z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0], -v[..., 1], v[..., 0], z], -1).reshape(*v.shape, 3)


def _so3_exp(w: torch.Tensor) -> torch.Tensor:
    theta = w.norm(dim=-1, keepdim=True)[..., None]
    K = _skew(w / theta[..., 0].clamp_min(1e-12))
    I = torch.eye(3, dtype=w.dtype, device=w.device)
    return I + torch.sin(theta) * K + (1 - torch.cos(theta)) * K @ K


def _project(cams: Cameras, X: torch.Tensor, tracks: Tracks):
    """Residuals (M, 2) in pixels, camera-frame points (M, 3), and the points rotated into the camera (M, 3)."""
    RX = (cams.R[tracks.image] * X[tracks.point][:, None, :]).sum(-1)  # elementwise: tiny GEMMs are slow on GPU
    p = RX + cams.t[tracks.image]
    calib = cams.calib[cams.group[tracks.image]]
    uv = calib[:, :1] * p[:, :2] / p[:, 2:] + calib[:, 1:]
    return uv - tracks.xy, p, RX


def reprojection_errors(cams: Cameras, X: torch.Tensor, tracks: Tracks) -> torch.Tensor:
    """In pixels at REFERENCE_SIZE, infinite behind the camera."""
    r, p, _ = _project(cams, X, tracks)
    return torch.where(p[:, 2] > 0, r.norm(dim=-1) / tracks.unit[tracks.image], torch.inf)


def _cost(cams: Cameras, X: torch.Tensor, tracks: Tracks, unit: torch.Tensor) -> torch.Tensor:
    """Soft-L1 cost; an observation behind its camera costs as much as one 100 px off."""
    r, p, _ = _project(cams, X, tracks)
    s = (r / (LOSS_SCALE * unit[:, None])).square().sum(-1)
    return torch.where(p[:, 2] > 0, 2 * (torch.sqrt(1 + s) - 1), 2 * (math.sqrt(1 + (100 / LOSS_SCALE) ** 2) - 1)).sum()


def _pairs(start_a: torch.Tensor, length_a: torch.Tensor, start_b: torch.Tensor, length_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """All pairs (a, b) of entries of the same point, for points with entries a at ``start_a`` .. ``start_a +
    length_a`` and b at ``start_b`` .. ``start_b + length_b``."""
    n = length_a * length_b
    point = torch.repeat_interleave(torch.arange(len(n), device=n.device), n)
    k = torch.arange(int(n.sum()), device=n.device) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
    return start_a[point] + k // length_b[point], start_b[point] + k % length_b[point]


def bundle_adjust(cams: Cameras, X: torch.Tensor, tracks: Tracks, refine_calib: str = "focal",
                  iterations: int = BA_ITERATIONS, tolerance: float = FINAL_TOLERANCE) -> tuple[Cameras, torch.Tensor]:
    """Levenberg-Marquardt on the soft-L1 reprojection error, in float64. The first camera's pose is fixed (the
    scale is kept by the damping). ``refine_calib``: "none", "focal" or "all" (focal length and principal point).
    Points are eliminated by the Schur complement; the reduced camera system is dense and solved by Cholesky. It is
    damped on the cameras only (the points by a fixed POINT_DAMPING), so that it is formed once per linearization.
    ``tracks`` must be sorted by point."""
    dt, dev = torch.float64, X.device
    cams = Cameras(cams.R.to(dt), cams.t.to(dt), cams.calib.to(dt), cams.group)
    X = X.to(dt)
    tracks = replace(tracks, xy=tracks.xy.to(dt), unit=tracks.unit.to(dt))
    N, G, P = len(cams.R), len(cams.calib), len(X)
    q = {"none": 0, "focal": 1, "all": 3}[refine_calib]
    nc = 6 * N + q * G
    group = cams.group[tracks.image]
    var = torch.cat([6 * tracks.image[:, None] + torch.arange(6, device=dev),
                     6 * N + q * group[:, None] + torch.arange(q, device=dev)], 1)  # (M, 6 + q)
    # the observations of a point by one camera group share its intrinsics: their blocks are summed per point and
    # group first, so that shared intrinsics take O(track length) instead of O(track length^2) work; without
    # shared cameras the intrinsics are part of each image's block
    shared = G < N
    pose, k = (var[:, :6], 6) if shared else (var, 6 + q)
    pg, pg_of = torch.unique(tracks.point * G + group, return_inverse=True)
    intr = 6 * N + q * (pg % G)[:, None] + torch.arange(q, device=dev)  # (PG, q)
    segments = lambda point: (lambda n: (torch.cumsum(n, 0) - n, n))(torch.bincount(point, minlength=P))
    obs_start, obs_len = segments(tracks.point)
    pg_start, pg_len = segments(pg // G)
    pairs = (obs_len * (obs_len + shared * pg_len + 1) + shared * pg_len.square()).cumsum(0) // PAIR_CHUNK  # about PAIR_CHUNK pairs per chunk
    chunks = torch.split(torch.arange(P, device=dev), torch.unique_consecutive(pairs, return_counts=True)[1].tolist())
    unit = tracks.unit[tracks.image]
    eye2 = torch.eye(2, dtype=dt, device=dev).expand(len(var), 2, 2)
    outer = lambda A, B: (A[:, :, None, :] * B[:, None, :, :]).sum(-1)  # A B^T per row, elementwise (tiny GEMMs are slow)
    mv = lambda A, v: (A * v[..., None, :]).sum(-1)

    def linearize(cams, X):
        r, p, RX = _project(cams, X, tracks)
        calib = cams.calib[group]
        z = p[:, 2:]
        xy = p[:, :2] / z
        Jp = calib[:, :1, None] / z[..., None] * torch.cat([eye2, -xy[..., None]], -1)
        Jc = torch.cat([-outer(Jp, _skew(RX).mT), Jp, xy[..., None], eye2][: 2 + (q > 0) + (q > 1)], -1)
        w = (z[:, 0] > 0) / torch.sqrt(1 + (r / (LOSS_SCALE * unit[:, None])).square().sum(-1))  # soft-L1 IRLS weights
        return r, w, Jc, outer(Jp, cams.R[tracks.image].mT)

    def step(cams, X, dc, dx):
        pose, intrinsics = dc[: 6 * N].reshape(N, 6), dc[6 * N:].reshape(G, q)
        calib = cams.calib.clone()
        calib[:, :q] += intrinsics
        return Cameras(_so3_exp(pose[:, :3]) @ cams.R, cams.t + pose[:, 3:], calib, cams.group), X + dx

    lam, cost = 1e-4, _cost(cams, X, tracks, unit)
    for _ in range(iterations):
        r, w, Jc, Jx = linearize(cams, X)
        wJc, wJx = w[:, None, None] * Jc, w[:, None, None] * Jx
        W = outer(wJc.mT, Jx.mT)  # (M, 6 + q, 3)
        V = _scatter(tracks.point, outer(wJx.mT, Jx.mT), P)
        Vinv = torch.linalg.inv(V + POINT_DAMPING * torch.diag_embed(V.diagonal(dim1=-2, dim2=-1).clamp_min(1e-9)))
        gx = _scatter(tracks.point, mv(Jx.mT, w[:, None] * r), P)
        Y = outer(W, Vinv[tracks.point].mT)  # W V^-1
        # the reduced camera system S = H - W V^-1 W^T, as U + U^T: pose-pose blocks of the pairs a <= b of
        # observations of a point (a == b halved), pose-intrinsics blocks, and halved intrinsics-intrinsics blocks
        U = torch.zeros(nc * nc, dtype=dt, device=dev)
        add = lambda rows, cols, blocks: U.index_add_(0, (rows[:, :, None] * nc + cols[:, None, :]).flatten(), blocks.flatten())
        Hc = outer(wJc.mT, Jc.mT)
        YI, WI = _scatter(pg_of, Y[:, 6:], len(pg)), _scatter(pg_of, W[:, 6:], len(pg))
        add(pose, pose, 0.5 * Hc[:, :k, :k])
        if shared and q:
            add(pose, intr[pg_of], Hc[:, :6, 6:])
            add(intr, intr, 0.5 * _scatter(pg_of, Hc[:, 6:, 6:], len(pg)))
        for chunk in chunks:
            a, b = _pairs(obs_start[chunk], obs_len[chunk], obs_start[chunk], obs_len[chunk])
            a, b = a[a <= b], b[a <= b]
            add(pose[a], pose[b], -outer(Y[a, :k], W[b, :k]) * torch.where(a == b, 0.5, 1.0)[:, None, None])
            if shared and q:
                a, b = _pairs(obs_start[chunk], obs_len[chunk], pg_start[chunk], pg_len[chunk])
                add(pose[a], intr[b], -outer(Y[a, :6], WI[b]))
                a, b = _pairs(pg_start[chunk], pg_len[chunk], pg_start[chunk], pg_len[chunk])
                add(intr[a], intr[b], -0.5 * outer(YI[a], WI[b]))
        U = U.view(nc, nc)
        S = U + U.T
        grad = mv(Y, gx[tracks.point]) - mv(wJc.mT, r)  # (M, 6 + q)
        rhs = _scatter(pose.flatten(), grad[:, :k].flatten(), nc)
        if shared and q:
            rhs.index_add_(0, intr.flatten(), _scatter(pg_of, grad[:, 6:], len(pg)).flatten())
        S[:6], S[:, :6], rhs[:6] = 0, 0, 0  # the first camera's pose is fixed
        S[range(6), range(6)] = 1
        damping = S.diagonal().clamp(1e-6, 1e32).clone()
        while True:
            L, info = torch.linalg.cholesky_ex(S + torch.diag(lam * damping))
            if info == 0:
                dc = torch.cholesky_solve(rhs[:, None], L)[:, 0]
                dx = -mv(Vinv, gx + _scatter(tracks.point, mv(W.mT, dc[var]), P))
                new_cams, new_X = step(cams, X, dc, dx)
                new_cost = _cost(new_cams, new_X, tracks, unit)
                if new_cost < cost:
                    converged = cost - new_cost < tolerance * cost
                    cams, X, cost, lam = new_cams, new_X, new_cost, max(lam / 10, 1e-10)
                    break
            lam *= 10
            if lam > 1e8:
                return cams, X
        if converged:
            break
    return cams, X


# --- refinement -------------------------------------------------------------------------------------------------


def _filter(cams: Cameras, X: torch.Tensor, tracks: Tracks, keep: torch.Tensor) -> torch.Tensor:
    """The observations in ``keep`` of points with two or more of them and a large enough triangulation angle."""
    for _ in range(2):
        good = (torch.bincount(tracks.point[keep], minlength=len(X)) >= 2) & (
            triangulation_angle(X, cams, tracks, keep) >= MIN_TRIANGULATION_ANGLE)
        keep = keep & good[tracks.point]
    return keep


def _points(X: torch.Tensor, tracks: Tracks, keep: torch.Tensor) -> tuple[torch.Tensor, Tracks]:
    return X[torch.unique(tracks.point[keep])], tracks.subset(keep)


def refine(cams: Cameras, matches: Matches, refine_calib: str = "focal", rounds: int = NUM_ROUNDS, log=print):
    """Rounds of triangulation at the current cameras, then bundle adjustment and outlier filtering: first of the
    matches as two-view tracks, then of tracks of the matches that agree with the cameras.
    Returns the refined cameras, the points (P, 3) and their observations."""
    for round_index in range(rounds):
        # coarse to fine, so that early rounds keep the observations that pull far-off cameras (or groups of
        # cameras) back, rather than leaving them held only by their own points
        max_error = max(MAX_REPROJECTION_ERROR, FIRST_REPROJECTION_ERROR / 2**round_index)
        if round_index == 0:
            tracks = matches.two_view_tracks()
        else:
            tracks = matches.tracks(matches.consistent(cams, max_error))
        X, inlier = triangulate(cams, tracks, max(MAX_ANGLE_ERROR, FIRST_ANGLE_ERROR / 2**round_index))
        X, obs = _points(X, tracks, _filter(cams, X, tracks, inlier))
        for _ in range(NUM_INNER):
            cams, X = bundle_adjust(cams, X, obs, refine_calib, tolerance=FINAL_TOLERANCE if round_index == rounds - 1 else BA_TOLERANCE)
            keep = _filter(cams, X, obs, reprojection_errors(cams, X, obs) < max_error)
            changed = 1 - keep.float().mean().item()
            X, obs = _points(X, obs, keep)
            if changed < MIN_CHANGE:
                break
        err = reprojection_errors(cams, X, obs) * obs.unit[obs.image]
        log(f"round {round_index + 1}/{rounds}: {len(X)} points, {len(obs.point)} observations, "
            f"{err.mean():.2f} px mean reprojection error")
    return cams, X, obs
