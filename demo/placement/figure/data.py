"""Recompute the White Rack README example in the desktop viewer environment."""

import json
import sys
from pathlib import Path

import numpy as np

from utils.score_map import get_score_map, sample_pcd_from_score_map, stability_weights

from .. import arm
from ..parallel import rollout
from ..simulation import Placement
from ..viewer import DENSITY_RGBA, load_scene


def inside(x, y):
    # White Rack b29 footprint, rounded inward to the nearest millimetre.
    return 0.687 <= x <= 1.116 and 0.160 <= y <= 0.540


MAX_TILT_DEG = 20


def upright(quat):
    # Local Z is the plate normal. For an upright plate it lies in world XY.
    _, x, y, _ = quat
    return abs(1 - 2 * (x * x + y * y)) <= np.sin(np.deg2rad(MAX_TILT_DEG))


def sample_rack():
    name = "White rack"
    m, d, xyz, _ = load_scene(name)
    sim = Placement(name, m, d)
    clear = np.array([p for p in xyz if sim.clear(p)])
    results = rollout(sim, clear)

    keep = np.array(
        [ok and inside(*t[-1, :2]) and upright(t[-1, 3:]) for t, ok in results]
    )
    points = clear[keep]
    trials = [t for (t, _), valid in zip(results, keep) if valid]
    span = np.array([np.ptp(t[5:, 3]) for t in trials])
    weights = stability_weights(span)
    bins = 96
    assert np.ptp(points[:, 2]) == 0
    score, density = get_score_map(points, nbins=bins, weights=weights)
    # Fixed illustrative draw, chosen for a high-scoring reachable slot.
    np.random.seed(445)
    samples = sample_pcd_from_score_map(score, points, density, bins, num_samples=8)
    ij = np.rint(
        (samples[:, :2] - points[:, :2].min(0))
        / np.ptp(points[:, :2], axis=0)
        * (bins - 1)
    ).astype(int)
    values = score[ij[:, 0], ij[:, 1], 0]
    assert np.allclose(score, density / density.max())
    misses = [t for (t, _), valid in zip(results, keep) if not valid]
    return points, weights, trials, misses, score[:, :, 0], samples, values


def preview_tracks(trials, misses):
    # Keep the montage legible while showing both kinds of failure.
    picks = np.linspace(0, len(trials) - 1, 5).round().astype(int)
    tilted = [t for t in misses if inside(*t[-1, :2]) and not upright(t[-1, 3:])]
    outside = [t for t in misses if not inside(*t[-1, :2])]
    return [trials[i] for i in picks], tilted[-1:] + outside[:2]


def build(assets):
    points, weights, trials, misses, grid, samples, values = sample_rack()
    best = int(values.argmax())
    model = arm.model(0, assets)
    lift = json.loads((assets / "0.json").read_text())["lift"]
    motion, metrics = arm.rollout(
        0, model, samples[best] + arm.Z * lift, check_rack=True
    )
    assert inside(*motion[-1, 12:14]), "Plate outside rack"
    assert upright(motion[-1, 15:19]), "Plate tilted"
    assert metrics["lift"] > 0.07 and metrics["contactFrames"] >= 202, metrics
    assert metrics["released"] and not metrics["blocked"], metrics
    print(
        f"{len(points)}/{len(trials) + len(misses)} settled, executing sample {best + 1}: {values[best]:.4f}",
        metrics,
    )
    shown, failed = preview_tracks(trials, misses)
    return {
        "preview": [t.tolist() for t in shown + failed],
        "shownValid": len(shown),
        "count": len(trials) + len(misses),
        "best": best,
        "motion": motion.ravel().tolist(),
        "base": arm.setup(0)[0],
        "blackRackBase": arm.setup(1)[0],
        "blackRackJoints": np.fromfile(assets / "1-motion.bin", "<f4", count=12).tolist(),
        "rails": json.loads((assets / "0-arm.json").read_text())["rails"],
        "points": points.tolist(),
        "weights": weights.tolist(),
        "misses": [t.tolist() for t in misses],
        "tracks": [t.tolist() for t in trials],
        "grid": grid.tolist(),
        "palette": DENSITY_RGBA.tolist(),
        "samples": np.column_stack([samples, values]).tolist(),
    }


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(build(Path(sys.argv[2]))))
