"""Gaussian placement scores on XYZ grids in metres."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp


def get_zero_map(resolution=(5, 5, 5)):
    return np.zeros((np.prod(resolution), 3))


def stability_weights(quat_range):
    """Half weight at a 0.01 span of quaternion w, including full weight at rest."""
    span = np.asarray(quat_range, dtype=float)
    if not np.isfinite(span).all() or (span < 0).any():
        raise ValueError("Expected finite nonnegative quaternion ranges")
    return 0.01 / (0.01 + span)


def probabilities(scores):
    """Normalize mass without overflowing on large but finite inputs."""
    scores = np.asarray(scores, dtype=float)
    if (
        not scores.size
        or not np.isfinite(scores).all()
        or (scores < 0).any()
        or not scores.max()
    ):
        raise ValueError("Expected finite nonnegative scores with positive total mass")
    scaled = scores / scores.max()
    return scaled / scaled.sum()


def _points(pcd):
    p = np.asarray(pcd, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
        raise ValueError("Expected a nonempty finite (N, 3) point cloud")
    return p


def log_density(pcd, points, bandwidth=0.1, weights=None):
    """Weighted Gaussian KDE. Floor principal kernel widths at 1 mm, without moving poses."""
    p, points = _points(pcd), _points(points)
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Bandwidth must be finite and positive")
    w = np.ones(len(p)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape not in ((len(p),), (len(p), 1)):
        raise ValueError("Expected one weight per pose")
    w = probabilities(w.ravel())
    p, w = p[w > 0], w[w > 0]
    center = w @ p
    x = p - center
    # SciPy's unbiased weighted covariance is undefined for one effective sample.
    dof = 1 - w @ w
    cov = (x.T * w) @ x / dof if dof > 1e-12 else np.zeros((3, 3))
    variance, axes = np.linalg.eigh(cov)
    sigma = np.maximum(bandwidth * np.sqrt(variance.clip(min=0)), 0.001)
    transform = axes / sigma
    kernels = x @ transform
    log_w = np.log(w) - np.log(sigma).sum() - 1.5 * np.log(2 * np.pi)
    result = np.empty(len(points))
    chunk = max(1, 500000 // len(p))
    for start in range(0, len(points), chunk):
        block = slice(start, start + chunk)
        d2 = cdist((points[block] - center) @ transform, kernels, "sqeuclidean")
        result[block] = logsumexp(log_w - 0.5 * d2, axis=1)
    return result


def _grid(pcd, nbins):
    if not isinstance(nbins, (int, np.integer)) or nbins < 2:
        raise ValueError("Expected at least two bins per axis")
    return np.linspace(pcd.min(axis=0), pcd.max(axis=0), nbins).T


def region_weights(points, recommended, excluded):
    """Apply rack and mug footprints in XY at the plate release height."""
    points = np.asarray(points)

    def inside(region, margin):
        xy = _points(region)[:, :2]
        return np.all(
            (points[..., :2] >= xy.min(axis=0) - margin)
            & (points[..., :2] <= xy.max(axis=0) + margin),
            axis=-1,
        )

    weights = np.ones(points.shape[:-1])
    if recommended is not None:
        weights[~inside(recommended, 0.02)] = 0.1
    if excluded is not None:
        weights[inside(excluded, 0.05)] = 0
    return weights


def combine_regions(physical, pcd, recommended, excluded):
    """Reconstruct the physical grid before applying region preferences."""
    axes = _grid(_points(pcd), len(physical))
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    return probabilities(physical * region_weights(grid, recommended, excluded))


def get_score_map(
    pcd, nbins=30, bandwidth=0.1, PLOT=False, weights=None, *, grid_pcd=None
):
    """Return peak-normalized scores and raw density on the same XYZ grid."""
    bounds = _points(pcd if grid_pcd is None else grid_pcd)
    axes = _grid(bounds, nbins)
    # A constant coordinate needs one evaluation, even for an N x N x N result.
    grid = np.meshgrid(*(a[:1] if a[0] == a[-1] else a for a in axes), indexing="ij")
    xyz = np.stack(grid, axis=-1).reshape(-1, 3)
    log_d = log_density(pcd, xyz, bandwidth, weights).reshape(grid[0].shape)
    shape = (nbins,) * 3
    score = np.broadcast_to(np.exp(log_d - log_d.max()), shape).copy()
    if PLOT:
        plot_score_map(score, bounds, nbins)
    return score, np.broadcast_to(np.exp(log_d), shape).copy()


def get_score_map_penalty(
    pcd, nbins=30, bandwidth=0.1, penalty=0.5, PLOT=False, *, grid_pcd=None
):
    """Signed additive term. A penalty of -1 subtracts peak-normalized density."""
    score, density = get_score_map(pcd, nbins, bandwidth, grid_pcd=grid_pcd)
    score *= -abs(penalty)
    if PLOT:
        plot_score_map(score, pcd if grid_pcd is None else grid_pcd, nbins)
    return score, density


def sample_pcd_from_score_map(score_map, pcd, di, nbins, num_samples=10):
    axes = _grid(_points(pcd), nbins)
    if np.shape(score_map) != (nbins,) * 3 or np.shape(di) != np.shape(score_map):
        raise ValueError("Score, density and grid shapes must match")
    mass = probabilities(score_map).ravel()
    indices = np.random.choice(len(mass), size=num_samples, p=mass)
    return np.column_stack(
        [axis[i] for axis, i in zip(axes, np.unravel_index(indices, di.shape))]
    )


def plot_score_map(score_map, pcd, nbins):
    import matplotlib.pyplot as plt

    p = _points(pcd)
    axes = _grid(p, nbins)
    flat = np.ptp(p, axis=0) < 1e-10
    if flat.sum() == 1:
        normal = int(np.argmax(flat))
        i, j = np.flatnonzero(~flat)
        fig, ax = plt.subplots()
        colors = ax.pcolormesh(
            axes[i],
            axes[j],
            score_map.mean(axis=normal).T,
            shading="nearest",
            cmap="viridis",
        )
        ax.scatter(p[:, i], p[:, j], facecolors="none", edgecolors="white", s=24)
        ax.set(xlabel="XYZ"[i] + " (m)", ylabel="XYZ"[j] + " (m)", aspect="equal")
    else:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        grid = np.meshgrid(*axes, indexing="ij")
        mask = np.abs(score_map) >= 0.01 * np.max(np.abs(score_map))
        colors = ax.scatter(
            *(a[mask] for a in grid), c=score_map[mask], cmap="viridis", alpha=0.35
        )
        ax.scatter(*p.T, c="r", s=10)
        ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    fig.colorbar(colors, ax=ax, label="Score")
    plt.show()


plot_score_map_w_pcd = plot_score_map
