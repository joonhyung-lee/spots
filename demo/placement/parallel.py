"""Independent MuJoCo rollouts with camera-dependent silhouette strokes."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from mjviser.conversions import merge_geoms
from scipy.spatial.transform import Rotation


def releases(sim, xyz, order, count, evaluate):
    points = [xyz[i] for i in order if sim.clear(xyz[i])]
    if not points:
        # The small bookcase has no clear raw releases. Search two narrow
        # strips beside the existing books and evaluate KDE at the actual XY.
        for i in order:
            for dy in (0.012, 0.048):
                for dx in (0, 0.03, -0.03, 0.06, -0.06, 0.09):
                    pt = xyz[i] + [dx, dy, 0]
                    if sim.clear(pt) and all(
                        np.linalg.norm(pt - q) > 0.025 for q in points
                    ):
                        points.append(pt)
        if not points:
            raise ValueError("No collision-free trial positions")
    points = np.asarray(points)
    scores = evaluate(points)
    ids = np.argsort(-scores, kind="stable")[
        np.linspace(0, len(points) - 1, min(count, len(points))).round().astype(int)
    ]
    return points[ids], np.exp(scores[ids] - scores.max())


def rollout(sim, points):
    def one(point):
        poses = []

        def record(d):
            poses.append(np.r_[d.xpos[sim.body], d.xquat[sim.body]])

        _, ok = sim.drop(point, record, pace=False)
        return np.asarray(poses), ok

    with ThreadPoolExecutor(max_workers=min(8, len(points))) as pool:
        return list(pool.map(one, points))


def stroke(value):
    return tuple(
        np.rint([151, 213, 206] + value * np.array([-148, -160, -138]))
        .astype(int)
        .tolist()
    )


class Overlay:
    def __init__(self, server, model, ids):
        self.server = server
        mesh = merge_geoms(model, ids)
        hull = mesh.convex_hull
        self.normals = hull.face_normals
        self.offsets = (self.normals * hull.triangles_center).sum(axis=1)
        self.adj = hull.face_adjacency
        self.edges = hull.vertices[hull.face_adjacency_edges]
        # Keep the full visual mesh and UVs. Only the stroke uses the hull.
        self.mesh = mesh
        self.material = mesh.visual.material
        self.material.baseColorTexture.thumbnail((1024, 1024))
        self.material.alphaMode = "BLEND"
        self.fill = None
        self.lines = {}
        self.frame = None

    def clear(self):
        self.frame = None
        if self.fill is not None:
            self.fill.remove()
            self.fill = None
        for lines in self.lines.values():
            for line in lines:
                line.remove()
        self.lines.clear()

    def build(self, values, opacity):
        self.clear()
        self.values = values
        self.opacity = opacity

    def set_opacity(self, opacity):
        self.opacity = opacity
        if self.frame is None:
            return
        if self.fill is not None:
            self.fill.remove()
            self.fill = None
        if not opacity:
            return
        self.material.baseColorFactor = np.array(
            [255, 255, 255, round(255 * opacity)], dtype=np.uint8
        )
        self.fill = self.server.scene.add_batched_meshes_trimesh(
            "/trials",
            self.mesh,
            batched_positions=self.frame[:, :3].copy(),
            batched_wxyzs=self.frame[:, 3:].copy(),
            lod="off",
            cast_shadow=False,
            receive_shadow=False,
        )

    def outline(self, client):
        if self.frame is None:
            return
        lines = self.lines.setdefault(client.client_id, [])
        for i, (pose, rot) in enumerate(zip(self.frame, self.rotations)):
            eye = (client.camera.position - pose[:3]) @ rot
            front = self.normals @ eye > self.offsets
            segments = self.edges[front[self.adj[:, 0]] != front[self.adj[:, 1]]]
            pts = (segments @ rot.T + pose[:3]).astype(np.float32)
            if i >= len(lines):
                lines.append(
                    client.scene.add_line_segments(
                        f"/rim/{i}",
                        pts,
                        stroke(self.values[i]),
                        thickness=1.9,
                        thickness_units="screen",
                    )
                )
            else:
                lines[i].points = pts

    def draw(self, frame):
        self.frame = frame
        self.rotations = Rotation.from_quat(frame[:, [4, 5, 6, 3]]).as_matrix()
        with self.server.atomic():
            if self.fill is None and self.opacity:
                self.set_opacity(self.opacity)
            elif self.fill is not None:
                self.fill.batched_positions = frame[:, :3].copy()
                self.fill.batched_wxyzs = frame[:, 3:].copy()
            for client in self.server.get_clients().values():
                self.outline(client)

    def play(self, trials, dt, animate):
        end = max(len(path) for path, _ in trials) - 1
        start = time.monotonic()
        for k in range(0 if animate else end, end + 1):
            if animate:
                time.sleep(max(0, start + (k + min(12, k) * 2) * dt - time.monotonic()))
            self.draw(np.stack([path[min(k, len(path) - 1)] for path, _ in trials]))
