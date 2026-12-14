"""Recompute the White Rack README example in the desktop viewer environment."""

import json
import sys
from pathlib import Path

import numpy as np

from utils.score_map import get_score_map, sample_pcd_from_score_map, stability_weights

from ..parallel import rollout
from ..simulation import Placement
from ..viewer import load_scene


def build():
    name = "White rack"
    m, d, xyz, _ = load_scene(name)
    sim = Placement(name, m, d)
    clear = np.array([p for p in xyz if sim.clear(p)])
    results = rollout(sim, clear)
    keep = np.array([ok for _, ok in results])
    points = clear[keep]
    trials = [t for t, ok in results if ok]
    span = np.array([np.ptp(t[5:, 3]) for t in trials])
    weights = stability_weights(span)
    bins = 96
    assert np.ptp(points[:, 2]) == 0
    score, density = get_score_map(points, nbins=bins, weights=weights)
    np.random.seed(8)
    samples = sample_pcd_from_score_map(score, points, density, bins, num_samples=8)
    ij = np.rint(
        (samples[:, :2] - points[:, :2].min(0))
        / np.ptp(points[:, :2], axis=0)
        * (bins - 1)
    ).astype(int)
    values = score[ij[:, 0], ij[:, 1], 0]
    assert np.allclose(score, density / density.max())
    print(len(clear), len(points), samples, values)
    return {
        "count": len(clear),
        "points": points.tolist(),
        "weights": weights.tolist(),
        "tracks": [t[:31].tolist() for t in trials],
        "grid": score[:, :, 0].tolist(),
        "samples": np.column_stack([samples, values]).tolist(),
    }


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(build()))
