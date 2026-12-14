"""Simulate controlled UR5e/RG2 grasps and export measured MuJoCo trajectories."""

import itertools
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import trimesh
from mjviser.conversions import merge_geoms

MODEL = Path(__file__).resolve().parents[2] / "asset/ur5e/ur5e_rg2_d435i.xml"
X, Y, Z = np.eye(3)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / norm(x)[..., None]


@np.errstate(invalid="ignore")
def ik(w, u, jaw, sign):
    """Wrist centre, approach and finger axes to elbow-up UR5e angles."""
    r = norm(w[:, :2])
    pan = np.arctan2(w[:, 1], w[:, 0]) - np.arcsin(0.134 / r)
    radial = np.column_stack([np.cos(pan), np.sin(pan), np.zeros_like(pan)])
    tangent = np.cross(Z, radial)
    z = sign * unit(np.cross(tangent, u))
    x = np.cross(tangent, z)
    p = w - 0.100 * z
    dx = (p * radial).sum(1)
    dz = -p[:, 2]
    elbow = np.arccos((dx**2 + dz**2 - 0.425**2 - 0.392**2) / (2 * 0.425 * 0.392))
    lift = np.arctan2(dz, dx) - np.arctan2(
        0.392 * np.sin(elbow), 0.425 + 0.392 * np.cos(elbow)
    )
    pitch = np.arctan2((z * radial).sum(1), z[:, 2]) - np.pi - lift - elbow
    bend = np.arctan2(-x @ u, tangent @ u)
    roll = np.arctan2(z @ jaw, -np.cross(u, z) @ jaw)
    angles = np.column_stack([pan, lift, elbow, pitch, bend, roll])
    return (angles + np.pi) % (2 * np.pi) - np.pi


def setup(i):
    # Base, pickup, tool direction, closing axis, grip centre offset, aperture angle
    if i < 3:
        u = unit([0, 0.42, -1] if i == 0 else [0.62, 0, -1])
        jaw = X if i == 0 else Y
        return (
            ([0.30, 0.13, 0.79] if i != 0 else [0.46, 0.13, 0.74]),
            [0.78, -0.15, 0.88],
            u,
            jaw,
            0.017 * jaw - (0.106 if i == 0 else 0.12) * u,
            0.19,
        )
    if i < 9:
        return (
            [0.04 if i == 8 else -0.06, 0.17 if i == 8 else 0.08, 0.79],
            [0.54, -0.32, 0.74],
            X,
            Y,
            ([-0.05, -0.003, 0.105] if i < 8 else [-0.007, 0, 0]),
            0.49,
        )
    return (
        [[0.245, 0.055, 0.79], [0.32, 0, 0.79], [0.21, 0.17, 0.79]][i - 9],
        [0.69, -0.23 if i == 11 else -0.05, 0.74],
        -Z if i == 10 else unit([0.78, 0, -1]),
        -Y,
        [0, 0, [0.02, 0.04, 0.083][i - 9]],
        [0.5, 0.73, 0.67][i - 9],
    )


def path(i, target):
    base, pick, u, jaw, offset, closed = setup(i)
    pick = np.array(pick)
    if i == 8:
        pick[1] = -0.445
    if i in (8, 9):
        pick[2] += 0.056

    if 3 <= i < 9:
        via = np.array([0.565, target[1], target[2]])
        up = pick + 0.13 * Z

    else:
        via = target + (0.04 if i >= 9 else 0.16 if i == 2 else 0.08) * Z
        up = pick + (0.29 if i == 2 else 0.19) * Z
    # Keep carry clearance. Small Rack needs a shorter descent to retain pad contact.
    if i < 3:
        target = target - (0.124 if i == 2 else 0.140) * Z
    waypoints = [(78, via)]
    if i in (7, 8) and target[0] > 1 and target[1] < 0.25:
        waypoints = [
            (64, np.array([0.565, 0.36, 0.89])),
            (84, np.array([0.98, 0.36, 0.89])),
        ]

    # Two timeline ticks per sample, release at 4.8 seconds.
    def curve(points):
        out = []
        for (a, v), (b, w) in itertools.pairwise(points):
            t = np.arange(2 * (b - a)) / (2 * (b - a))
            if np.ndim(v):
                t = t[:, None]
            out.extend(v + (w - v) * t * t * (3 - 2 * t))
        return np.array(out + [points[-1][1]])

    obj = curve(
        [(0, pick), (25, pick), (44, up), *waypoints, (100, target), (130, target)]
    )
    palm = curve(
        [
            (0, -0.08 * u),
            (16, 0 * Z),
            (100, 0 * Z),
            (108, 0 * Z),
            (
                130,
                -0.05 * u + 0.05 * Z
                if i >= 9
                else -(0.04 if i == 7 and target[0] < 0.5 else 0.09) * u,
            ),
        ]
    )
    grip = curve(
        [
            (0, 0.89),
            (16, 0.89),
            (25, closed),
            (100, closed),
            (108, closed + 0.11),
            (130, closed + 0.11),
        ]
    )
    w = (
        obj
        + offset
        + palm
        - base
        - 0.163 * Z
        - u * (0.08 + 0.1215 + 0.055 * np.cos(closed) + 0.022)
    )
    for sign in [1, -1] if 3 <= i < 9 else [-1, 1]:
        q = ik(w, u, jaw, sign)
        if abs(np.diff(q[:, 5])).max() > 3 or abs(q[:, 5]).max() > 3.1415:
            q = ik(w, u, -jaw, sign)
        if np.isfinite(q).all() and abs(np.diff(q, axis=0)).max() < 0.35:
            return np.column_stack([q, grip]), obj
    raise ValueError(
        (
            i,
            target.round(2),
            np.where(~np.isfinite(q).all(1))[0][::10],
            np.where(abs(np.diff(q, axis=0)) > 0.35)[1][:5],
        )
    )


def robot(m, folder):
    """Keep the MJCF joint hierarchy and simplify only the visual meshes."""
    scene = trimesh.Scene()
    for i in range(1, 19):
        if i in (8, 12):
            continue
        joint = m.body_jntadr[i]
        if joint >= 0:
            assert not m.jnt_pos[joint].any()
        parent = m.body_parentid[i]
        matrix = trimesh.transformations.quaternion_matrix(m.body_quat[i])
        if parent:
            matrix[:3, 3] = m.body_pos[i]
        node = f"link{i}"
        scene.graph.update(
            frame_to=node,
            frame_from=f"link{parent}" if parent else "world",
            matrix=matrix,
        )
        for g in np.flatnonzero((m.geom_bodyid == i) & (m.geom_group != 3)):
            mesh = merge_geoms(m, [int(g)])
            if i < 11 and len(mesh.faces) > 1200:
                mesh = mesh.simplify_quadric_decimation(face_count=1200)
            mat = m.geom_matid[g]
            rgb = m.mat_rgba[mat, :3] if mat >= 0 else m.geom_rgba[g, :3]
            mesh.visual = trimesh.visual.ColorVisuals(
                mesh, vertex_colors=np.r_[rgb, 1.0]
            )
            scene.add_geometry(mesh, parent_node_name=node, node_name=f"part{g}")
    scene.export(str(folder / "ur5e.glb"))


def collision_world(xml, base):
    # The web release XML puts the free target first, followed by the scene.
    root = ET.parse(MODEL).getroot()
    root.find("compiler").set("assetdir", str(MODEL.parent / "mesh"))
    root.find("worldbody/body").set("pos", " ".join(map(str, base)))
    # Match the flat rubber pads instead of colliding the convex hull of the
    # whole fingertip. The original STL remains intact for rendering.
    for side in [1, 2]:
        tip = root.find(f".//body[@name='rg2_gripper_finger{side}_finger_tip_link']")
        contact = tip.find("geom")
        contact.set("contype", "0")
        contact.set("conaffinity", "0")
        ET.SubElement(
            tip,
            "geom",
            name=f"pad{side}",
            type="box",
            pos=f"{-0.0105 if side == 1 else 0.0105} .0058 .022",
            size=".001 .010 .013",
            rgba=".08 .09 .1 1",
        )
    env = ET.parse(xml).getroot()
    # Two passive rails support the upright plate before grasp.
    if int(xml.stem) < 3:
        i = int(xml.stem)
        for side in [-1, 1]:
            pos = (
                np.array([0.78, -0.15, 0.74])
                + (X if i == 0 else Y) * (0.014 + 0.020 * side)
                + 0.084 * Z
            )
            ET.SubElement(
                root.find("worldbody"),
                "geom",
                name=f"rail{side}",
                type="box",
                size=".005 .07 .084" if i == 0 else ".07 .005 .084",
                pos=" ".join(map(str, pos)),
            )
    root.find("asset").extend(env.find("asset"))
    root.find("worldbody").extend(env.find("worldbody"))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


COUPLING = np.array([-1.1, -1, -1, 1.1, 1, 1])


def model(i, folder):
    m = collision_world(folder / f"{i}.xml", setup(i)[0])
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    m.opt.impratio = 50
    m.opt.iterations = 40
    m.eq_solref[:] = [0.004, 1]
    m.eq_solimp[:, :3] = [0.99, 0.999, 0.001]
    # Parallel fingertips follow the inner knuckles, not the longer outer links.
    m.eq_data[[1, 3], 1] = 1.1
    m.dof_damping[6:12] = 0.1
    m.dof_armature[6:12] = 0.002
    m.actuator_biasprm[6, 2] = -1
    pads = [m.geom("pad1").id, m.geom("pad2").id]
    m.geom_condim[pads] = 6
    m.geom_friction[pads] = [2, 0.03, 0.009]
    m.geom_priority[pads] = 5
    m.geom_solref[pads] = [0.004, 1]
    m.geom_solimp[pads, :3] = [0.98, 0.999, 0.001]
    return m


def rollout(i, m, target):
    d = mj.MjData(m)
    q, obj = path(i, target)
    # The only state assignment is the starting configuration. After this the
    # object is free, with no weld, external wrench, pose reset or scripted fall.
    d.qpos[:6] = q[0, :6]
    d.qpos[6:12] = COUPLING * q[0, 6]
    d.qpos[12:15] = obj[0]
    mj.mj_forward(m, d)
    assert m.opt.timestep == 0.002 and m.jnt_qposadr[12] == 12
    r = np.arange(3600) / 12
    ref = np.stack([np.interp(r, np.arange(len(q)), p) for p in q.T[:6]], axis=1)
    vel = np.gradient(ref, 0.002, axis=0)
    gains = m.actuator_gainprm[:6, 0]
    feed = ref + vel * m.dof_damping[:6] / gains
    damping = np.array([25, 25, 25, 6, 6, 6])
    closed = max(0, q[50, 6] - (0.25 if i < 8 else 0.165 if i == 10 else 0.10))
    opened = min(1.0, q[50, 6] + 0.35)
    grip = np.interp(r, [0, 32, 46, 200, 210], [0.89, 0.89, closed, closed, opened])
    # Six arm joints, six finger joints, target xyz + wxyz, pad forces (N).
    frames = np.zeros((601, 21), dtype="<f4")
    frames[0, :19] = d.qpos[:19]
    pads = [m.geom("pad1").id, m.geom("pad2").id]
    force = np.zeros(6)
    blocked = False
    for n in range(3600):
        d.ctrl[:6] = (
            feed[n] + (d.qfrc_bias[:6] + damping * (vel[n] - d.qvel[:6])) / gains
        )
        d.ctrl[6] = grip[n]
        mj.mj_step(m, d)
        if (n + 1) % 6:
            continue
        frame = frames[(n + 1) // 6]
        frame[:19] = d.qpos[:19]
        for k, c in enumerate(d.contact):
            a, b = m.geom_bodyid[c.geom]
            if (a == 19 or b == 19) and (c.geom1 in pads or c.geom2 in pads):
                mj.mj_contactForce(m, d, k, force)
                frame[19 + int(pads[1] in c.geom)] += force[0]
            if 0 < min(a, b) < 19 < max(a, b) and c.dist < -0.001:
                blocked = True
    assert abs(d.time - 7.2) < 1e-6 and np.isfinite(frames).all()
    bilateral = frames[:, 19:].min(axis=1) > 0.1
    lift = frames[:, 14] - frames[0, 14]
    carry = bilateral[176:400]
    metrics = {
        "lift": round(float(lift[176]), 4),
        "contactFrames": int(carry.sum()),
        "error": round(float(norm(frames[400, 12:15] - obj[200])), 4),
        "blocked": blocked,
        "released": bool(np.all(frames[520:, 19:] == 0)),
    }
    return frames, metrics


def export(folder, i):
    data = json.loads((folder / f"{i}.json").read_text())
    m = model(i, folder)
    base = setup(i)[0]
    rails = (
        [
            {"pos": m.geom(g).pos.tolist(), "size": m.geom(g).size.tolist()}
            for g in ["rail-1", "rail1"]
        ]
        if i < 3
        else []
    )
    results = [rollout(i, m, np.array(t) + Z * data["lift"]) for t in data["poses"]]
    frames, metrics = zip(*results, strict=True)
    np.stack(frames).tofile(folder / f"{i}-motion.bin")
    (folder / f"{i}-arm.json").write_text(
        json.dumps({"base": base, "rails": rails, "trials": metrics}, indent=2)
    )
    print(
        i,
        data["name"],
        min(x["lift"] for x in metrics),
        min(x["contactFrames"] for x in metrics),
        max(x["error"] for x in metrics),
        flush=True,
    )


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    folder = Path(sys.argv[1])
    robot(model(0, folder), folder)
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                partial(export, folder),
                map(int, sys.argv[2:]) if sys.argv[2:] else range(12),
            )
        )
