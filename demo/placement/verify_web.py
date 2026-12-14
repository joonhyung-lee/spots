"""Check the exported demo, including both the dynamics and free-drop modes."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh

from .arm import MODEL
from .receptacles import SITES


def check_hand(folder):
    arm = mj.MjModel.from_xml_path(str(MODEL))
    scene = trimesh.load(folder / "ur5e.glb")
    for link in (11, 13, 14, 15, 16, 17, 18):
        geom = arm.body_geomadr[link]
        faces = arm.mesh_facenum[arm.geom_dataid[geom]]
        parts = scene.graph.transforms.children[f"link{link}"]
        assert any(
            len(scene.geometry[scene.graph[part][1]].faces) == faces
            for part in parts
            if part.startswith("part")
        ), arm.body(link).name


def inside(point, region):
    delta = np.abs(np.asarray(point[:2]) - region["center"]) / region["half"]
    return (np.linalg.norm(delta) if region["round"] else delta.max()) <= 1


def check_tray(model, index):
    # Body names in the exported MJCF retain the source body IDs.
    tray = {0: "b23", 1: "b23", 2: "b23", 9: "b25", 11: "b29"}.get(index)
    if not tray:
        return
    table = model.body("b20").geomadr[0]
    base = model.body(tray).geomadr[0]
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    surface = d.geom_xpos[table, 2] + model.geom_size[table, 2]
    for tolerance in (0, 0.0005):
        if tolerance:
            mj.mj_step(model, d, nstep=1200)
        bottom = d.geom_xpos[base, 2] - abs(d.geom_xmat[base, 6:]) @ model.geom_size[base]
        assert -tolerance <= bottom - surface < 0.0005, (index, bottom, surface)


def verify(folder):
    check_hand(folder)
    grasped = focused = 0
    contact_counts = []
    lifts = []
    for i in range(12):
        spec = json.loads((folder / f"{i}.json").read_text())
        traces = np.fromfile(folder / f"{i}-motion.bin", dtype="<f4").reshape(
            8, 601, 21
        )
        assert np.isfinite(traces).all()
        model = mj.MjModel.from_xml_path(str(folder / f"{i}.xml"))
        check_tray(model, i)
        for j, (track, target) in enumerate(zip(traces, spec["poses"], strict=True)):
            label = (spec["name"], j)
            # A single touch or an arm moving above an object is insufficient.
            both = track[176:400, 19:].min(axis=1) > 0.1
            lift = track[176, 14] - track[0, 14]
            assert lift > 0.07 and both.mean() >= 0.90, label
            assert (track[520:, 19:] == 0).all(), label
            if i == 0 and j < 2:
                # A bilateral grasp can still push the plate across the rack.
                # Check the two highest-ranked insertions after release.
                assert np.linalg.norm(track[-1, 12:14] - target[:2]) < 0.03, label
                assert track[400, 14] - track[400:, 14].min() < 0.02, label
                assert np.ptp(track[520:, 12:15], axis=0).max() < 0.002, label
                # Plate normal is local +Z. Upright plates have horizontal normals.
                normal_z = 1 - 2 * np.sum(track[-1, 16:18] ** 2)
                assert abs(normal_z) < np.sin(np.deg2rad(12)), label
            contact_counts.append(both.sum())
            lifts.append(lift)
            grasped += 1
            if spec["name"] not in SITES:
                continue
            region = spec["regions"][spec["receptacles"][j]]
            assert inside(target, region), label
            assert (
                np.linalg.norm(track[400, 12:15] - target - [0, 0, spec["lift"]]) < 0.03
            ), label
            d = mj.MjData(model)
            d.qpos[:3] = np.array(target) + [0, 0, spec["lift"]]
            mj.mj_step(model, d, nstep=1200)
            if spec["name"] == "Books by genre":
                mj.mj_forward(model, d)
                for glass in ("b39", "b40"):
                    body = d.body(glass)
                    assert body.xmat[8] > 0.99, (label, glass, "tilted")
                    assert abs(body.xpos[2] - 1.096) < 0.003, (label, glass, "off shelf")
            for pos in (track[-1, 12:15], d.qpos[:3]):
                assert inside(pos, region) and abs(pos[2] - target[2]) < 0.135, (
                    label,
                    pos,
                )
            focused += 1
    print(
        f"{grasped} grasps, min lift {min(lifts):.3f} m, min bilateral contact {min(contact_counts)}/224 samples"
    )
    print(f"{focused} placements inside the intended footprint in both modes")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
