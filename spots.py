"""Run a SPOTS placement task locally with MuJoCo and Viser."""

import argparse
import tempfile
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
import viser
from PIL import Image
from mjviser.conversions import merge_geoms

from demo.placement import arm
from demo.placement.export_web import export
from demo.placement.figure.data import preview_tracks, sample_rack
from demo.placement.simulation import DROPS
from demo.placement.viewer import (
    DENSITY_ALPHA,
    DENSITY_LEVELS,
    density_bar,
    density_rgba,
)

TASKS = {name.lower().replace(" ", "-"): name for name in DROPS}


def surface(scene, index, plane):
    center, size, rgba, _ = plane
    # Invert the viewer's opacity ramp after receptacle masking.
    h, w = rgba.shape[:2]
    y, x = np.mgrid[:h:3, :w:3]
    z = np.interp(rgba[y, x, 3], DENSITY_ALPHA, DENSITY_LEVELS)
    return height_mesh(scene, index, center, size, z)


def height_mesh(scene, index, center, size, z):
    h, w = z.shape
    y, x = np.mgrid[:h, :w]
    vertices = np.column_stack(
        (
            (x / (w - 1) - 0.5).ravel() * size[0],
            (y / (h - 1) - 0.5).ravel() * size[1],
            0.135 * z.ravel(),
        )
    )
    ids = np.arange(z.size).reshape(z.shape)[:-1, :-1].ravel()
    n = z.shape[1]
    faces = np.vstack([ids[:, None] + tri for tri in ([0, 1, n], [1, n + 1, n])])
    faces = faces[z.ravel()[faces].max(axis=1) > 0.01]
    ramp = density_rgba(np.linspace(0, 1, 256))
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.tile(ramp, (2, 1, 1))),
        alphaMode="BLEND",
        doubleSided=True,
        metallicFactor=0,
        roughnessFactor=1,
    )
    uv = np.column_stack(((z.ravel() * 255 + 0.5) / 256, np.full(z.size, 0.5)))
    mesh = trimesh.Trimesh(
        vertices,
        faces,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=material),
    )
    return scene.add_mesh_trimesh(
        f"/density/{index}",
        mesh,
        position=center,
        visible=False,
        cast_shadow=False,
        receive_shadow=False,
    )


def run(task, port, browser):
    name = TASKS[task]
    i = list(DROPS).index(name)
    print(f"Preparing {name}…", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        sim, visuals, planes, points, scores = export(Path(folder), i, name, live=True)
        model = arm.model(i, Path(folder))
    if i == 0:
        sites, _, trials, misses, grid, points, scores = sample_rack()
        shown, failed = preview_tracks(trials, misses)
        drops = [track[0, :3] - sim.lift * arm.Z for track in shown + failed]
    else:
        drops = points
    best = int(scores.argmax())
    goal = points[best] + sim.lift * arm.Z
    initial = arm.initial_state(model, *arm.path(i, goal))
    server = viser.ViserServer(host="127.0.0.1", port=port, label="SPOTS")
    scene = server.scene
    scene.world_axes.visible = False
    server.gui.configure_theme(
        control_width="small",
        show_share_button=False,
        show_logo=False,
        brand_color=(49, 113, 218),
    )
    status = server.gui.add_markdown(name)
    legend = density_bar(server.gui)
    replay = server.gui.add_button("Run again", disabled=True)
    target_id = model.body(f"b{sim.body}").id
    bodies = {}
    for node in visuals.graph.nodes_geometry:
        _, key = visuals.graph[node]
        body = target_id if node == "target" else model.body(node).id
        bodies[body] = scene.add_mesh_trimesh(
            "/" + node, visuals.geometry[key], visible=False
        )
    for b in range(1, target_id):
        if model.body(b).name in ("tcp_link", "camera_center"):
            continue
        ids = np.flatnonzero((model.geom_bodyid == b) & (model.geom_group != 3))
        if len(ids):
            bodies[b] = scene.add_mesh_trimesh(
                f"/arm/{b}", merge_geoms(model, ids.tolist()), visible=False
            )
    for g in range(model.ngeom):
        if model.geom(g).name.startswith("rail"):
            scene.add_box(
                f"/rail/{g}",
                dimensions=2 * model.geom_size[g],
                position=model.geom_pos[g],
                color=(162, 177, 186),
            )
    target = visuals.geometry[visuals.graph["target"][1]]
    samples = [
        scene.add_mesh_simple(
            f"/samples/{k}",
            target.vertices,
            target.faces,
            color=(49, 113, 218) if k == best else (102, 166, 174),
            opacity=0.72 if k == best else 0.34,
            visible=False,
        )
        for k in range(len(points))
    ]
    if i == 0:
        center = (sites.min(0) + sites.max(0)) / 2
        center[2] = 0.84
        surfaces = [height_mesh(scene, 0, center, np.ptp(sites[:, :2], axis=0), grid.T)]
    else:
        surfaces = [surface(scene, k, plane) for k, plane in enumerate(planes)]
    markers = [
        scene.add_icosphere(
            f"/sites/{k}",
            radius=0.012 if k == best else 0.008,
            color=(17, 72, 188) if k == best else (86, 164, 200),
            position=p + sim.lift * arm.Z,
            visible=False,
        )
        for k, p in enumerate(points)
    ]
    center = points.mean(axis=0)
    start = threading.Event()

    @server.on_client_connect
    def connect(client):
        client.camera.position = center + (
            [-1.04, -1.37, 0.62] if 3 <= i <= 8 else [0.54, -0.91, 0.92]
        )
        client.camera.fov = 0.94 if i < 3 else 0.79 if i <= 8 else 1.03
        client.camera.look_at = center + (
            [-0.29, -0.07, 0.02]
            if 3 <= i <= 8
            else [-0.16, -0.10, 0.115 if i >= 9 else 0.055]
        )
        start.set()

    @replay.on_click
    def again(_):
        start.set()

    url = f"http://127.0.0.1:{server.get_port()}"
    print(url, flush=True)
    if browser:
        webbrowser.open(url)

    def stage(text):
        status.content = f"**{name}**  \n{text}"
        print(text, flush=True)

    def advance(state, steps):
        mj.mj_step(sim.model, state, nstep=steps)
        mj.mj_forward(sim.model, state)

    # Sample the first third of a second more densely to show the fall and contact.
    ticks = np.rint(
        np.r_[np.linspace(0, 10, 61), np.linspace(11, 60, 50)] * sim.steps
    ).astype(int)

    while True:
        start.wait()
        replay.disabled = True
        states = [sim.release(p) for p in drops]
        with server.atomic():
            for b, handle in bodies.items():
                handle.position = initial.xpos[b].copy()
                handle.wxyz = initial.xquat[b].copy()
                handle.visible = True
        if i == 0:
            stage(f"Parallel placements  \n{len(trials)} in rack, {len(misses)} failed")
            for k, handle in enumerate(samples):
                handle.color = (57, 108, 203) if k < len(shown) else (217, 96, 53)
                handle.opacity = 0.36 if k < len(shown) else 0.73
        else:
            stage(f"Parallel placements ({len(states)})")
        with ThreadPoolExecutor(max_workers=len(states)) as pool:
            for frame, tick in enumerate(ticks):
                with server.atomic():
                    for d, handle in zip(states, samples, strict=True):
                        handle.position = d.xpos[sim.body].copy()
                        handle.wxyz = d.xquat[sim.body].copy()
                        handle.visible = True
                if frame == 0:
                    server.flush()
                    time.sleep(2.0)
                    begin = time.monotonic()
                if frame + 1 < len(ticks):
                    steps = int(ticks[frame + 1] - tick)
                    list(pool.map(advance, states, [steps] * len(states)))
                    time.sleep(max(0, begin + (frame + 1) / 30 - time.monotonic()))
        time.sleep(0.5)
        for handle in samples:
            handle.visible = False
        stage("Placement density")
        legend.visible = True
        for mesh in surfaces:
            mesh.visible = True
        time.sleep(3.0)
        legend.visible = False
        for handle in surfaces:
            handle.visible = False
        stage(f"{len(points)} candidates (best {scores[best]:.2f})")
        for k, (marker, sample, p) in enumerate(zip(markers, samples, points)):
            sample.color = (49, 113, 218) if k == best else (102, 166, 174)
            sample.opacity = 0.72 if k == best else 0.34
            marker.visible = True
            sample.position = p + sim.lift * arm.Z
            sample.wxyz = sim.quat
            sample.visible = True
        time.sleep(2.6)
        for handle in markers + samples:
            handle.visible = False
        stage(f"UR5e execution  \nCandidate {best + 1} ({scores[best]:.2f})")
        begin = time.monotonic()

        def display(d):
            nonlocal begin
            if d.time == 0:
                begin = time.monotonic()
            time.sleep(max(0, begin + d.time - time.monotonic()))
            with server.atomic():
                for b, handle in bodies.items():
                    handle.position = d.xpos[b].copy()
                    handle.wxyz = d.xquat[b].copy()
                    handle.visible = True

        _, metrics = arm.rollout(
            i,
            model,
            goal,
            on_frame=display,
            check_rack=i == 0,
        )
        stage("Finished")
        print(metrics, flush=True)
        start.clear()
        replay.disabled = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    run(args.task, args.port, not args.no_browser)
