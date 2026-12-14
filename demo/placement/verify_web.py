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
        for j, (track, target) in enumerate(zip(traces, spec["poses"], strict=True)):
            label = (spec["name"], j)
            # A single touch or an arm moving above an object is insufficient.
            both = track[176:400, 19:].min(axis=1) > 0.1
            lift = track[176, 14] - track[0, 14]
            assert lift > 0.07 and both.mean() >= 0.90, label
            assert (track[520:, 19:] == 0).all(), label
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
