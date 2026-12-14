"""Bake a kinematic UR5e/RG2 pick and carry into each browser release."""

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
            ([0.30, 0.13, 0.79] if i == 1 else [0.46, 0.13, 0.74]),
            [0.78, -0.15, 0.88],
            u,
            jaw,
            0.016 * jaw - 0.121 * u,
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
        [[0.245, 0.055, 0.79], [0.345, -0.185, 0.79], [0.21, 0.17, 0.79]][i - 9],
        [0.69, -0.23 if i == 11 else -0.05, 0.74],
        unit([0.78, 0, -1]),
        -Y,
        [0, 0, [0.02, 0.042, 0.083][i - 9]],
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
    for i in range(1, m.nbody):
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
            if len(mesh.faces) > 1200:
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
    env = ET.parse(xml).getroot()
    root.find("asset").extend(env.find("asset"))
    root.find("worldbody").extend(env.find("worldbody"))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def validate(m, d, first_object, q, objects, u, jaw, offset):
    """Check interpolated playback frames. Mark blocked paths without changing scores."""
    blocked = False
    fingers = np.array([-1.1, -1, -1, 1.1, 1, 1])
    for frame in range(521):
        k, f = divmod(frame, 2)
        row = q[k] if not f else q[k] + (q[k + 1] - q[k]) * f / 2
        obj = (
            objects[k] if not f else objects[k] + (objects[k + 1] - objects[k]) * f / 2
        )
        d.qpos[:6] = row[:6]
        d.qpos[6:12] = row[6] * fingers
        assert np.all(
            (d.qpos[:12] >= m.jnt_range[:12, 0]) & (d.qpos[:12] <= m.jnt_range[:12, 1])
        )
        # After handoff the browser independently simulates the falling object.
        d.qpos[12:15] = obj if frame <= 400 else [-5, -5, 5]
        mj.mj_fwdPosition(m, d)
        for contact in d.contact:
            a, b = sorted(m.geom_bodyid[contact.geom])
            assert b >= first_object, (frame, a, b)
            if a <= first_object < b and contact.dist < -0.001:
                blocked = True
        if 100 <= frame <= 400:
            axes = d.xmat[11].reshape(3, 3)
            centre = (d.xpos[15] + d.xpos[18]) * 0.5 + axes[:, 2] * 0.022
            assert norm(centre - obj - offset) < 0.005
            assert norm(axes[:, 2] - u) < 0.002 and abs(axes[:, 0] @ jaw) > 0.9999
    return blocked


def export(folder):
    m = mj.MjModel.from_xml_path(str(MODEL))
    first_object = m.nbody
    robot(m, folder)
    for i in range(12):
        data = json.loads((folder / f"{i}.json").read_text())
        base, _, u, jaw, offset, _ = setup(i)
        m = collision_world(folder / f"{i}.xml", base)
        d = mj.MjData(m)
        blocked = []
        tracks = []
        for pose in data["poses"]:
            target = np.array(pose) + Z * data["lift"]
            q, obj = path(i, target)
            np.testing.assert_allclose(obj[200], target)
            blocked.append(validate(m, d, first_object, q, obj, u, jaw, offset))
            tracks.append(np.column_stack([q, obj]).round(6).tolist())
        np.testing.assert_allclose(
            np.ptp(np.array(tracks)[:, :51], axis=0), 0, atol=1e-5
        )
        (folder / f"{i}-arm.json").write_text(
            json.dumps(
                {"base": base, "tracks": tracks, "blocked": blocked},
                separators=(",", ":"),
            )
        )
        print(i, data["name"], len(tracks), sum(blocked), "blocked", flush=True)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
