"""Browser demo sites in local coordinates of the scene's annotated surfaces."""

import mujoco as mj
import numpy as np

# Body, world Z of the sample layer, XY offsets from the settled body (meters).
# Offsets are in table axes. Keep an approach lane clear of the existing props.
SITES = {
    "Books by genre": [
        ("shelf_row1", 0.755, [(0, y) for y in (0.06, 0.12, 0.18)]),
        ("shelf_row3", 1.255, [(0, y) for y in (-0.17, -0.11, -0.05, 0.07, 0.13)]),
    ],
    "Books and glass": [
        ("shelf_row1", 0.755, [(x, y) for x in (-0.03, 0.02) for y in (0.035, 0.095, 0.155)]),
        ("shelf_row2", 1.055, [(0, -0.18), (0, -0.125)]),
    ],
    "Category shelf": [
        ("shelf_row1", 0.83, [(-0.05, y) for y in (0.04, 0.11, 0.17)]),
        ("shelf_row2", 1.01, [(-0.05, y) for y in (-0.015, 0.04)]),
        ("shelf_row3", 1.19, [(-0.04, y) for y in (-0.18, 0.02, 0.14)]),
    ],
    "Category trays": [
        (
            "tray",
            0.83,
            [(-0.08, -0.06), (-0.08, 0), (-0.08, 0.06), (-0.02, 0.06), (-0.02, -0.06)],
        ),
        ("tray_gray", 0.83, [(-0.08, -0.034), (-0.04, 0)]),
        ("kitchen-bowl-red", 0.905, [(-0.02, -0.01)]),
    ],
    "Fruit": [
        (
            "tray_gray",
            0.8073,
            [(-0.09, 0.03), (-0.05, 0.03), (0.08, 0.03), (0.09, -0.02)],
        ),
        ("kitchen-bowl-blue", 0.8848, [(0, 0)]),
        ("kitchen-bowl-red", 0.8848, [(-0.04, 0.02), (0.04, 0.02), (0, 0)]),
    ],
    "Can and trays": [
        ("tray", 0.83, [(x, y) for x in (-0.05, 0.02) for y in (-0.08, 0, 0.08)]),
        ("tray_gray", 0.83, [(-0.01, 0.07), (-0.04, 0)]),
    ],
}


def focus(name, m, d, evaluate, layers):
    """Keep the upstream KDE but clip it to the same supports as the releases."""
    points, labels, maps, regions = [], [], [], {}
    for body, z, offsets in SITES[name]:
        b = m.body(body)
        g = int(b.geomadr[0])
        bowl = body.startswith("kitchen-bowl")
        center = d.xpos[b.id, :2] if bowl else d.geom_xpos[g, :2]
        if bowl:
            half = np.array([0.083, 0.083])
            height = d.xpos[b.id, 2] + 0.087
        else:
            assert m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX
            extents = abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g]
            half = extents[:2]
            height = max(0.741, d.geom_xpos[g, 2] + extents[2])
        regions[body] = {
            "center": center.tolist(),
            "half": half.tolist(),
            "round": bowl,
        }
        for offset in offsets:
            assert np.all(np.abs(offset) < half)
            points.append([*(center + offset), z])
            labels.append(body)
        (cx, cy, _), size, rgba, marks = min(layers, key=lambda l: abs(l[0][2] - z))
        h, w = rgba.shape[:2]
        x = cx + ((np.arange(w) + 0.5) / w - 0.5) * size[0] - center[0]
        y = cy + ((np.arange(h) + 0.5) / h - 0.5) * size[1] - center[1]
        mask = (np.abs(x) <= half[0]) & (np.abs(y[:, None]) <= half[1])
        if bowl:
            mask &= x**2 + y[:, None] ** 2 <= half[0] ** 2
        image = rgba.copy()
        image[~mask, 3] = 0
        maps.append(((cx, cy, height + 0.002), size, image, marks))
    points = np.array(points)
    raw = evaluate(points)
    order = np.argsort(-raw, kind="stable")
    return (
        points[order],
        np.exp(raw[order] - raw.max()),
        maps,
        {"receptacles": [labels[j] for j in order], "regions": regions},
    )
