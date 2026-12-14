"""Build the browser assets from the same settled presets as the desktop viewer."""

import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import trimesh
from mjviser.conversions import merge_geoms
from PIL import Image
from scipy.spatial import ConvexHull

from .parallel import releases
from .receptacles import SITES, focus
from .simulation import DROPS, Placement
from .viewer import density, load_scene, project


def numbers(v):
    return " ".join(f"{x:.10g}" for x in v)


def collision(m, asset, parent, g):
    geom = m.geom(g)
    kind = mj.mjtGeom(int(geom.type[0])).name.removeprefix("mjGEOM_").lower()
    props = {
        k: numbers(getattr(geom, k))
        for k in (
            "pos",
            "quat",
            "friction",
            "solref",
            "solimp",
            "contype",
            "conaffinity",
            "condim",
            "margin",
            "gap",
            "priority",
            "solmix",
        )
    }
    if kind == "mesh":
        # MuJoCo uses the convex hull of each collision component.
        idx = int(geom.dataid[0])
        label = f"m{idx}"
        if asset.find(f"./mesh[@name='{label}']") is None:
            start = m.mesh_vertadr[idx]
            vertices = m.mesh_vert[start : start + m.mesh_vertnum[idx]].astype(float)
            ET.SubElement(
                asset,
                "mesh",
                name=label,
                vertex=numbers(vertices[ConvexHull(vertices).vertices].ravel()),
            )
        props["mesh"] = label
    else:
        props["size"] = numbers(geom.size)
    ET.SubElement(parent, "geom", type=kind, **props)


def export(folder, index, name, *, live=False):
    m, d, xyz, span = load_scene(name)
    sim = Placement(name, m, d)
    layers, order, evaluate = density(xyz, span, "Revised")
    # The thin tray can tunnel through the table during scene settling.
    # Use the rotated box extent and seat the mug on the corrected tray.
    rack = name in ("White rack", "Black rack", "Small rack")
    if rack or name in ("Category trays", "Can and trays"):
        g = m.geom("tray_base").id
        mj.mj_forward(m, sim.base)
        extent = abs(sim.base.geom_xmat[g, 6:]) @ m.geom_size[g]
        bottom = sim.base.geom_xpos[g, 2] - extent
        tray = m.jnt_qposadr[m.body("tray").jntadr[0]]
        sim.base.qpos[tray + 2] += max(0, 0.74001 - bottom)
        if rack or name == "Category trays":
            mug = m.jnt_qposadr[m.body("mug_cup").jntadr[0]]
            if rack:
                # Keep the tray clear of the upright plate and its two rails.
                sim.base.qpos[[tray + 1, mug + 1]] -= 0.06
            sim.base.qpos[mug + 2] += 2 * extent + 0.0002
        mj.mj_forward(m, sim.base)
    metadata = {}
    if name == "Black rack":
        # Keep the original density field, but sample the interior slots only.
        center = sim.base.xpos[m.body("kitchen-drainer").id, :2]
        interior = np.all(abs(xyz[:, :2] - center) <= [0.105, 0.043], axis=1)
        sim.lift = -0.100
        ids = [j for j in order if interior[j] and sim.clear(xyz[j])][:8]
        assert len(ids) == 8
        pts, values = releases(sim, xyz, ids, 8, evaluate)
        planes = project(name, layers)
    elif name in SITES:
        sim.lift = {"Books by genre": 0.018, "Fruit": 0.04}.get(name, sim.lift)
        pts, values, planes, metadata = focus(name, m, sim.base, evaluate, layers)
        assert all(sim.clear(p) for p in pts), name
    else:
        pts, values = releases(sim, xyz, order, 8, evaluate)
        planes = project(name, layers)
    root = ET.Element("mujoco")
    ET.SubElement(
        root, "option", timestep=str(m.opt.timestep), gravity=numbers(m.opt.gravity)
    )
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    scene = trimesh.Scene()
    data = sim.base
    mj.mj_forward(m, data)
    # The arm does not manipulate the object during a free release.
    arm = {m.body("base").id}
    for i, parent in enumerate(m.body_parentid):
        if parent in arm:
            arm.add(i)
    # Omit unused side-table props from Viser only. Keep the physics model intact.
    side_props = {
        "Fruit": {"ycb-lemon", "ycb-orange"},
        "Can and trays": {"ycb-apple"},
    }.get(name, set())
    shapes = {}
    ids = [sim.body] + [i for i in range(1, m.nbody) if i != sim.body and i not in arm]
    for i in ids:
        body = m.body(i)
        target = i == sim.body
        if not target and (
            data.xpos[i, 2] < -0.1 or np.max(abs(data.xpos[i, :2])) > 1.4
        ):
            continue
        geoms = np.flatnonzero(m.geom_bodyid == i)
        visual = [int(g) for g in geoms if m.geom_rgba[g, 3] > 0]
        physical = [int(g) for g in geoms if m.geom_contype[g] or m.geom_conaffinity[g]]
        if not physical and not visual:
            continue
        pos = pts[0] + [0, 0, sim.lift] if target else data.xpos[i]
        quat = sim.quat if target else data.xquat[i]
        node = ET.SubElement(
            world, "body", name=f"b{i}", pos=numbers(pos), quat=numbers(quat)
        )
        if body.jntnum[0] and m.jnt_type[body.jntadr[0]] == mj.mjtJoint.mjJNT_FREE:
            ET.SubElement(node, "freejoint")
            ET.SubElement(
                node,
                "inertial",
                mass=numbers(body.mass),
                pos=numbers(body.ipos),
                quat=numbers(body.iquat),
                diaginertia=numbers(body.inertia),
            )
        for g in physical:
            collision(m, asset, node, g)
        if not visual or (live and not target and body.name in side_props):
            continue
        key = tuple(
            (
                int(m.geom_dataid[g]),
                int(m.geom_matid[g]),
                tuple(m.geom_size[g]),
                tuple(m.geom_pos[g]),
                tuple(m.geom_quat[g]),
                tuple(m.geom_rgba[g]),
            )
            for g in visual
        )
        if key not in shapes:
            mesh = merge_geoms(m, visual)
            if target and not live:
                hull = mesh.convex_hull
                outline = {
                    "vertices": hull.vertices.round(6).tolist(),
                    "edges": np.column_stack(
                        (hull.face_adjacency, hull.face_adjacency_edges)
                    ).tolist(),
                    "planes": np.column_stack(
                        (
                            hull.face_normals,
                            (hull.face_normals * hull.triangles_center).sum(axis=1),
                        )
                    )
                    .round(7)
                    .tolist(),
                }
            mat = getattr(mesh.visual, "material", None)
            if getattr(mat, "baseColorTexture", None) is not None:
                mat.baseColorTexture.thumbnail((512, 512))
            label = f"mesh{i}"
            scene.geometry[label] = mesh
            shapes[key] = label
        transform = np.eye(4)
        if not target:
            transform[:3, :3] = data.xmat[i].reshape(3, 3)
            transform[:3, 3] = pos
        scene.graph.update(
            frame_to="target" if target else f"b{i}",
            matrix=transform,
            geometry=shapes[key],
        )
    xml = ET.tostring(root, encoding="unicode")
    check = mj.MjModel.from_xml_string(xml)
    assert check.body(1).name == f"b{sim.body}" and check.jnt_qposadr[0] == 0
    (folder / f"{index}.xml").write_text(xml)
    if live:
        return sim, scene, planes, pts, values
    scene.export(str(folder / f"{index}.glb"))
    maps = []
    for j, (center, size, rgba, _) in enumerate(planes):
        Image.fromarray(rgba).save(folder / f"{index}-{j}.png")
        maps.append([list(center), size.tolist()])
    result = {
        **metadata,
        "outline": outline,
        "name": name,
        "poses": pts.tolist(),
        "scores": values.tolist(),
        "lift": sim.lift,
        "maps": maps,
        "lo": xyz.min(0).tolist(),
        "hi": xyz.max(0).tolist(),
    }
    (folder / f"{index}.json").write_text(json.dumps(result))
    print(
        index,
        name,
        check.ngeom,
        len(xml),
        (folder / f"{index}.glb").stat().st_size,
        flush=True,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(DROPS):
        if not sys.argv[2:] or str(i) in sys.argv[2:]:
            export(folder, i, name)
