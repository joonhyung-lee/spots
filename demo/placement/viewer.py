"""Run from the repository root with python -m demo.placement.viewer."""

import argparse
import json
import threading
from pathlib import Path

import mujoco
import numpy as np
import viser
from mjviser import ViserMujocoScene
from PIL import Image, ImageDraw
from scipy.stats import gaussian_kde

from utils.score_map import log_density, stability_weights

from .parallel import Overlay, releases, rollout
from .simulation import Placement

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "demo/scene"
POSES = json.loads((HERE / "poses.json").read_text())
WHITE = "White rack"
BOOKS = ("Bookshelf", "Small bookshelf", "Dense bookshelf")
SCENES = {
    WHITE: ("scene_kitchen_dish_rack_white", HERE / "feasible_pcd.npy"),
    "Black rack": (
        "scene_kitchen_dish_rack_black",
        DATA
        / "realworld_v2/data_kitchen/black/feasible_pcd_20230914_c48_g4_worker48.npy",
    ),
    "Small rack": (
        "scene_kitchen_dish_rack_small",
        DATA
        / "kitchen_with_dish/data/20230909/small/feasible_pcd_20230908_c48_g4_worker48_2.npy",
    ),
    "Bookshelf": (
        "scene_office_bookshelf",
        DATA
        / "office_bookshelf/data/origin/feasible_pcd_20230908_c48_g4_worker48_2.npy",
    ),
    "Dense bookshelf": (
        "scene_office_bookshelf",
        DATA
        / "office_bookshelf/data/dense/feasible_pcd_20230908_c48_g4_worker48_2.npy",
    ),
    "Small bookshelf": (
        "scene_office_bookshelf_small",
        DATA
        / "office_bookshelf/data/small/feasible_pcd_20230908_c48_g4_worker48_2.npy",
    ),
    "Books by genre": (
        "visualize_figure_bookshelf_genre",
        DATA
        / "office_bookshelf/data/genre/feasible_pcd_20230914_c48_g4_worker48_2.npy",
    ),
    "Books and glass": (
        "visualize_figure_bookshelf_glass_book",
        DATA
        / "realworld_v2/data_bookshelf/modified/feasible_pcd_20230914_c48_g4_worker48.npy",
    ),
    "Category shelf": (
        "scene_realworld_w_shelf_category",
        DATA / "realworld_v2/data_shelf/feasible_pcd_20230915_c24_g4_worker24_3.npy",
    ),
    "Category trays": (
        "visualize_realworld_wo_shelf_pringles",
        DATA / "realworld_v2/data_tray/feasible_pcd_20230915_c48_g4_worker48.npy",
    ),
    "Fruit": (
        "scene_realworld_wo_shelf_fruit",
        DATA
        / "realworld/data/without_shelf/fruit/feasible_pcd_20230911_c48_g4_worker48_2.npy",
    ),
    "Can and trays": (
        "visualize_realworld_wo_shelf_coke",
        DATA / "realworld_v2/data_tray/feasible_pcd_20230915_c48_g4_worker48.npy",
    ),
}
for asset in sorted((ROOT / "asset").glob("*.xml")):
    if asset.stem not in POSES:
        SCENES["XML / " + asset.stem] = (asset.stem, None)


def load_scene(name):
    key, path = SCENES[name]
    model = mujoco.MjModel.from_xml_path(str(ROOT / "asset" / (key + ".xml")))
    data = mujoco.MjData(model)
    if name == "Dense bookshelf":
        key = "dense"
    if key in POSES:
        for body, pose in POSES[key]["body"].items():
            model.body(body).pos[:] = pose[:3]
            model.body(body).quat[:] = pose[3:]
        data.qpos[:] = POSES[key]["qpos"]
    mujoco.mj_forward(model, data)
    for marker in ("tcp_link", "camera_center"):
        model.geom_rgba[
            model.geom_bodyid
            == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, marker),
            3,
        ] = 0
    # Only change viewer materials. Never alter the simulation XML.
    model.geom_rgba[model.geom_group == 3, 3] = 0
    if name in BOOKS:
        # The arm blocks the open side of the bookcase. Keep it in a separate visual group.
        robot = {model.body("base").id}
        for i, parent in enumerate(model.body_parentid):
            if parent in robot:
                robot.add(i)
        model.geom_group[
            np.isin(model.geom_bodyid, list(robot)) & (model.geom_group < 3)
        ] = 5
    for i in range(model.nmat):
        mat = model.mat(i)
        if "table" in (mat.name or ""):
            mat.texid[:] = -1
            mat.rgba[:] = (0.80, 0.83, 0.84, 1)
    for i, pos in enumerate(data.xpos):
        # The generic Ray preset leaves glasses on a third tier absent from this XML.
        unsupported = name == "Small bookshelf" and model.body(i).name.startswith(
            "obj_wine_"
        )
        if (
            unsupported
            or np.abs(pos[:2]).max() > 1.4
            or model.body(i).name == "left_object_table"
        ):
            ids = model.geom_bodyid == i
            model.geom_contype[ids] = 0
            model.geom_conaffinity[ids] = 0
            model.geom_rgba[model.geom_bodyid == i, 3] = 0
        elif "table" in model.body(i).name:
            model.geom_rgba[model.geom_bodyid == i, :3] = (0.80, 0.83, 0.84)
    if path is None:
        return model, data, None, None
    xyz = np.load(path)
    ranges = path.with_name(path.name.replace("feasible_pcd", "quat_range"))
    span = (
        np.load(ranges).ravel()
        if ranges.exists() and name != "Dense bookshelf"
        else None
    )
    return model, data, xyz, span


DENSITY_LEVELS = (0, 0.25, 0.5, 0.75, 1)
DENSITY_RGBA = np.array(
    [
        [255, 255, 255, 0],
        [188, 218, 255, 90],
        [99, 164, 246, 175],
        [31, 99, 208, 228],
        [5, 35, 120, 255],
    ]
)
DENSITY_ALPHA = DENSITY_RGBA[:, 3]


def density_rgba(values):
    return (
        np.stack(
            [np.interp(values, DENSITY_LEVELS, channel) for channel in DENSITY_RGBA.T],
            axis=-1,
        )
        .round()
        .astype(np.uint8)
    )


def density_bar(gui):
    stops = ", ".join("#" + bytes(row.astype(np.uint8)).hex() for row in DENSITY_RGBA)
    return gui.add_html(
        '<div style="display:flex;align-items:center;gap:8px;font-size:12px">0'
        f'<div style="flex:1;height:9px;border-radius:5px;background:linear-gradient(90deg,{stops});'
        'border:1px solid #d8e2ef"></div>1</div>',
        visible=False,
    )


def density(xyz, span, method):
    if method == "Revised":
        weights = stability_weights(span) if span is not None else None

        def evaluate(points):
            return log_density(xyz, points, weights=weights)
    else:
        noisy = xyz.copy()
        noisy[:, 2] += np.random.default_rng(int(method[-1])).normal(0, 1e-4, len(xyz))
        kde = gaussian_kde(noisy.T, weights=span, bw_method=0.1)

        def evaluate(points):
            return kde.logpdf(points.T)

    order = np.argsort(-evaluate(xyz))
    lo = xyz[:, :2].min(0) - 0.045
    hi = xyz[:, :2].max(0) + 0.045
    size = hi - lo
    width, height = np.maximum(
        80, np.rint(size * min(950, 520 / size.max())).astype(int)
    )
    # Viser images use local +X right, +Y down. Sample texel centers.
    x, y = np.meshgrid(
        *[
            a + (np.arange(n) + 0.5) * d / n
            for a, d, n in zip(lo, size, [width, height])
        ]
    )
    levels = np.unique(xyz[:, 2].round(6))
    grids = []
    for z in levels:
        pts = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])
        grids.append(evaluate(pts).reshape(x.shape))
    peak = np.max(grids)
    layers = []
    for z, grid in zip(levels, grids):
        value = np.exp(grid - peak)
        rgba = density_rgba(value)
        markers = Image.new("RGBA", (width, height))
        draw = ImageDraw.Draw(markers)
        for rank, i in reversed(list(enumerate(order))):
            if round(xyz[i, 2], 6) != z:
                continue
            u, v = (xyz[i, :2] - lo) / size * (width, height) - 0.5
            radius = (
                (10 if rank == 0 else 6 if rank < 10 else 3) * width / size[0] / 900
            )
            box = (u - radius, v - radius, u + radius, v + radius)
            draw.ellipse(
                box,
                fill=("#da452c" if rank == 0 else "#163345"),
                outline="white",
                width=2 if rank < 10 else 1,
            )
            if rank == 0:
                draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill="white")
        layers.append(((*((lo + hi) / 2), z), size, rgba, markers))
    return layers, order, evaluate


def surface(name, z):
    # Project recorded XY onto the table or closest board below the release.
    if name == "Category shelf":
        levels = (0.74, 0.81, 0.99, 1.17)
    elif name == "Small bookshelf" or name == "Books and glass":
        levels = (0.74, 0.755, 1.055)
    elif "book" in name.lower():
        levels = (0.74, 0.755, 1.005, 1.255)
    elif name == "Small rack":
        levels = (0.75,)
    else:
        return 0.743  # Cover shallow tray bottoms above the 0.740 m table.
    return max(level for level in levels if level <= z + 0.0001) + 0.001


def choices(name, sim, xyz, order):
    points = {}
    for rank, i in enumerate(order, 1):
        # All six recorded releases intersect the settled small bookcase layout.
        point = xyz[i] + [0, 0.012 if name == "Small bookshelf" else 0, 0]
        if sim.clear(point):
            points[str(rank)] = point
        if len(points) == 10:
            break
    if not points:
        raise ValueError(f"No clear release for {name}")
    return points


def project(name, layers):
    planes = {}
    for center, size, rgba, marks in layers:
        z = surface(name, center[2])
        if z in planes:
            _, _, other, extra = planes[z]
            rgba = np.where(other[:, :, 3:] > rgba[:, :, 3:], other, rgba)
            marks = Image.alpha_composite(extra, marks)
        planes[z] = ((*center[:2], z), size, rgba, marks)
    return list(planes.values())


class Viewer:
    def __init__(self, port):
        self.server = viser.ViserServer(host="127.0.0.1", port=port, label="SPOTS")
        self.lock = threading.RLock()
        gui = self.server.gui
        gui.configure_theme(
            control_layout="floating",
            control_width="small",
            show_logo=False,
            show_share_button=False,
            brand_color=(0, 128, 130),
        )
        self.server.scene.world_axes.visible = False
        self.scene = gui.add_dropdown("Scene", tuple(SCENES))
        self.method = gui.add_dropdown(
            "Density", ("Revised", *(f"Seed {i}" for i in range(5)))
        )
        self.opacity = gui.add_slider("Map %", min=0, max=100, step=5, initial_value=45)
        self.legend = density_bar(gui)
        self.markers = gui.add_checkbox("Candidates", initial_value=False)
        self.mode = gui.add_dropdown("View", ("Parallel", "Single"))
        self.count = gui.add_slider("Trials", min=2, max=10, step=1, initial_value=8)
        self.fill = gui.add_slider("Fill %", min=0, max=100, step=5, initial_value=35)
        self.fill.on_update(lambda _: self.update_fill())
        self.overlay = None
        self.mode.on_update(lambda _: self.place())
        self.count.on_update(lambda _: self.place())
        self.rank = gui.add_dropdown("Rank", ("1",))
        self.play = gui.add_button("Simulate")
        self.rank.on_update(
            lambda _: self.place() if self.mode.value == "Single" else None
        )
        self.play.on_click(lambda _: self.place(True))
        self.views = gui.add_button_group("Camera", ("Focus", "Top", "Wide"))
        self.robot = gui.add_checkbox("Robot", initial_value=False, visible=False)
        self.info = gui.add_markdown("")
        self.load()
        self.scene.on_update(lambda _: self.load())
        self.method.on_update(lambda _: self.compute())
        self.opacity.on_update(lambda _: self.draw())
        self.markers.on_update(lambda _: self.draw())
        self.robot.on_update(lambda _: self.show_robot())

        self.views.on_click(lambda e: self.camera(e.client, e.target.value))
        self.server.on_client_connect(self.connect)
        self.server.on_client_disconnect(self.disconnect)

    def connect(self, client):
        self.camera(client, "Focus")

        def update(_):
            with self.lock:
                if self.overlay:
                    self.overlay.outline(client)

        client.camera.on_update(update)
        update(None)

    def disconnect(self, client):
        with self.lock:
            if self.overlay:
                self.overlay.lines.pop(client.client_id, None)

    def load(self):
        with self.lock:
            name = self.scene.value
            model, data, self.xyz, self.span = load_scene(name)
            self.current = name
            if self.overlay:
                self.overlay.clear()
            self.overlay = None
            self.sim = Placement(name, model, data) if self.xyz is not None else None
            self.server.scene.reset()
            if self.sim:
                ids = np.flatnonzero(
                    (model.geom_bodyid == self.sim.body) & (model.geom_rgba[:, 3] > 0)
                )
                self.overlay = Overlay(self.server, model, ids.tolist())
                model.geom_group[ids] = 4
            self.render = ViserMujocoScene(self.server, model, num_envs=1)
            self.server.scene.configure_environment_map(
                "warehouse", environment_intensity=0.67
            )
            self.render.camera_tracking_enabled = False
            self.render.site_groups_visible = [False] * 6
            self.robot.visible = name in BOOKS
            if name in BOOKS:
                self.render.geom_groups_visible[5] = self.robot.value
            self.render._sync_visibilities()
            self.method.visible = name == WHITE
            self.fill.visible = self.mode.visible = self.count.visible = (
                self.play.visible
            ) = self.rank.visible = self.xyz is not None
            if self.sim is None:
                self.render.update_from_mjdata(data)
            self.opacity.visible = self.markers.visible = self.xyz is not None
            self.compute()
            for client in self.server.get_clients().values():
                self.camera(client, "Focus")
            print("Loaded", name, flush=True)

    def show_robot(self):
        with self.lock:
            if self.current in BOOKS:
                self.render.geom_groups_visible[5] = self.robot.value
                self.render._sync_visibilities()
                self.render.refresh_visualization()

    def update_fill(self):
        with self.lock:
            if self.overlay:
                self.overlay.set_opacity(self.fill.value / 100)

    def place(self, animate=False):
        with self.lock:
            if self.sim is None or not self.rank.options:
                return
            parallel = self.mode.value == "Parallel"
            self.rank.visible = not parallel
            self.fill.visible = self.count.visible = parallel
            self.render.geom_groups_visible[4] = not parallel
            self.render._sync_visibilities()
            if parallel:
                self.play.disabled = True
                try:
                    self.info.content = "Simulating…"
                    self.render.update_from_mjdata(self.sim.base)
                    pts, values = releases(
                        self.sim,
                        self.xyz,
                        self.order,
                        int(self.count.value),
                        self.evaluate,
                    )
                    trials = rollout(self.sim, pts)
                    self.overlay.build(values, self.fill.value / 100)
                    self.overlay.play(
                        trials, self.sim.steps * self.sim.model.opt.timestep, animate
                    )
                    n = sum(ok for _, ok in trials)
                    self.info.content = (
                        f"**{n}/{len(pts)} settled** · Darker = denser"
                        + (
                            " · local offsets"
                            if self.current == "Small bookshelf"
                            else ""
                        )
                    )
                    print("Parallel", self.current, n, len(pts), animate, flush=True)
                finally:
                    self.play.disabled = False
                return
            self.overlay.clear()
            rank = int(self.rank.value)
            point = self.points[str(rank)]
            self.play.disabled = True
            try:
                if animate:
                    self.info.content = "Simulating…"
                display = self.render.update_from_mjdata
                data, ok = self.sim.drop(point, display if animate else None)
                display(data)
                state = "Settled" if ok else "Unsettled"
                self.info.content = (
                    f"**{state}** · {data.time - self.sim.base.time:.2f} s"
                    + (" · y +12 mm" if self.current == "Small bookshelf" else "")
                )
                print(state, self.current, rank, animate, flush=True)
            finally:
                self.play.disabled = False

    def camera(self, client, view):
        with self.lock:
            fov = 41
            if self.xyz is None and view == "Top":
                center, offset = np.array([0.65, 0, 0.8]), np.array([0, -0.0001, 2.4])
            elif view == "Wide" or self.xyz is None:
                center, offset = np.array([0.6, 0.0, 0.82]), np.array([1.25, -1.8, 1.5])
            else:
                center = (self.xyz.max(0) + self.xyz.min(0)) / 2
                width = max(0.55, np.ptp(self.xyz, axis=0).max() + 0.20)
                if "rack" in self.current and view != "Top":
                    center[2] = 0.92 if self.current != "Small rack" else 0.86
                    width *= 1.09
                if view == "Top":
                    offset = np.array([0, -0.0001, width * 1.42])
                elif "book" in self.current.lower() or "shelf" in self.current.lower():
                    offset = width * np.array([-1.45, -0.48, 0.67])
                    if self.current == "Books by genre":
                        center[2] = 1.08
                        offset *= 1.2
                    if self.current in BOOKS:
                        center = np.array(
                            [
                                0.8,
                                0.3,
                                0.98 if self.current == "Small bookshelf" else 1.09,
                            ]
                        )
                        offset = np.array([-0.93, -0.22, 0.51])
                        fov = 46
                elif self.current == "Small rack":
                    offset = width * np.array([0.65, -0.13, 1.52])
                elif self.current == "Black rack":
                    offset = width * np.array([0.75, 0.55, 1.26])
                else:
                    offset = width * np.array([0.49, -0.83, 1.15])
                    if self.current == WHITE:
                        offset = width * np.array([0.48, -0.66, 1.29])
            aspect = client.camera.aspect
            client.camera.fov = 2 * np.arctan(
                np.tan(np.deg2rad(fov) / 2) / max(0.5, min(aspect, 1.0))
            )

            client.camera.up_direction = (0, 1, 0) if view == "Top" else (0, 0, 1)
            client.camera.position = center + offset
            client.camera.look_at = center

    def compute(self):
        with self.lock:
            if self.xyz is None:
                self.info.content = "XML preview · No paired samples"
                self.legend.visible = False
                self.layers = []
                return
            white = self.current == WHITE
            self.layers, order, self.evaluate = density(
                self.xyz, self.span, self.method.value if white else "Revised"
            )
            self.order = order
            self.layers = project(self.current, self.layers)
            self.points = choices(self.current, self.sim, self.xyz, order)
            self.rank.options = tuple(self.points)
            self.rank.value = next(iter(self.points))
            self.place()
            self.draw()

    def draw(self):
        with self.lock:
            self.legend.visible = bool(self.layers) and self.opacity.value > 0
            for i, (center, size, rgba, markers) in enumerate(self.layers):
                pixels = rgba.copy()
                pixels[:, :, 3] = pixels[:, :, 3] * (self.opacity.value / 100)
                texture = Image.fromarray(pixels)
                if self.markers.value:
                    texture = Image.alpha_composite(texture, markers)

                self.server.scene.add_image(
                    f"/density/{i}",
                    np.asarray(texture),
                    *size,
                    position=center,
                    cast_shadow=False,
                    receive_shadow=False,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8791)
    Viewer(parser.parse_args().port)
    threading.Event().wait()
