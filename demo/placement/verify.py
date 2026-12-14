"""Offline smoke check for the scene registry and placement textures."""

import numpy as np
import viser
from mjlab.viewer.viser import MjlabViserScene

from .parallel import Overlay, releases, rollout, stroke
from .simulation import DROPS, Placement
from .viewer import HERE, ROOT, SCENES, WHITE, choices, density, load_scene, project


def check_visual(server, model, body):
    ids = np.flatnonzero((model.geom_bodyid == body) & (model.geom_rgba[:, 3] > 0))
    assert np.all(model.geom_group[ids] == 2) and not model.geom_contype[ids].any()
    overlay = Overlay(server, model, ids.tolist())
    assert len(overlay.mesh.faces) == sum(model.mesh_facenum[model.geom_dataid[ids]])
    assert len(overlay.mesh.visual.uv) == len(overlay.mesh.vertices)
    assert overlay.material.baseColorTexture is not None
    overlay.build(np.array([1.0, 0.5]), 0.35)
    overlay.draw(
        np.array(
            [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]
        )
    )
    assert overlay.material.alphaMode == "BLEND"
    assert overlay.material.baseColorFactor[3] == round(0.35 * 255)
    assert len(overlay.fill.batched_positions) == 2
    overlay.set_opacity(0)
    assert overlay.fill is None
    overlay.clear()


def check():
    assert {k for k, _ in SCENES.values()} == {
        f.stem for f in (ROOT / "asset").glob("*.xml")
    }
    server = viser.ViserServer(host="127.0.0.1", port=8795, verbose=False)
    try:
        for name in SCENES:
            server.scene.reset()
            m, d, p, span = load_scene(name)
            scene = MjlabViserScene(server, m, num_envs=1)
            scene.camera_tracking_enabled = False
            scene.update_from_mjdata(d)
            np.testing.assert_array_equal(scene._scene_offset, 0)
            assert np.isfinite(d.xpos).all()
            if p is None:
                print(name, "geometry only", flush=True)
                continue
            layers, order, evaluate = density(p, span, "Revised")
            assert len(layers) == len(np.unique(p[:, 2].round(6)))
            for center, size, pixels, marks in layers:
                assert pixels.shape[2] == 4 and pixels[:, :, 3].max() > 0
                indices = np.where(p[:, 2].round(6) == center[2])[0]
                uv = ((p[indices, :2] - center[:2]) / size + 0.5) * marks.size
                for i, (x, y) in zip(indices, uv):
                    assert marks.getpixel((int(x), int(y)))[3], (name, i)
            if name == WHITE:
                np.testing.assert_allclose(d.body("dish_rack").xpos, [0.9, 0.35, 0.82])
                outcomes = np.load(HERE / "heldout.npy")
                assert order[0] == 17 and outcomes[:, order[:10]].sum() == 54
                for seed, (first, wins) in enumerate(
                    [(25, 54), (20, 53), (15, 54), (34, 48), (34, 42)]
                ):
                    _, ids, _ = density(p, span, f"Seed {seed}")
                    assert ids[0] == first and outcomes[:, ids[:10]].sum() == wins
            assert name in DROPS
            rear = [i for i in range(m.nbody) if m.body(i).name == "left_object_table"]
            assert not m.geom_rgba[np.isin(m.geom_bodyid, rear), 3].any()
            sim = Placement(name, m, d)
            check_visual(server, m, sim.body)
            points = choices(name, sim, p, order)
            pt = next(iter(points.values()))
            assert sim.clear(pt)
            end, ok = sim.drop(pt)
            assert ok and np.isfinite(end.qpos).all(), name
            assert np.linalg.norm(end.qvel[sim.v : sim.v + 3]) < 0.01
            assert np.linalg.norm(end.qvel[sim.v + 3 : sim.v + 6]) < 0.1
            assert np.any(m.geom_bodyid[end.contact.geom] == sim.body)
            assert np.any(m.geom_rgba[m.geom_bodyid == sim.body, 3] > 0)
            np.testing.assert_allclose(sim.drop(pt)[0].qpos, end.qpos, atol=1e-8)
            baseline = sim.base.qpos.copy()
            pts, values = releases(sim, p, order, 8, evaluate)
            assert 2 <= len(pts) <= 8 and all(sim.clear(pt) for pt in pts)
            assert len(np.unique(pts, axis=0)) == len(pts)
            logs = evaluate(pts)
            np.testing.assert_allclose(values, np.exp(logs - logs.max()))
            assert np.all(np.diff(np.array([stroke(v) for v in values]), axis=0) >= 0)
            trials = rollout(sim, pts)
            np.testing.assert_array_equal(baseline, sim.base.qpos)
            for candidate, (path, settled) in zip(pts, trials, strict=True):
                assert len(path) > 1 and np.isfinite(path).all()
                np.testing.assert_allclose(path[0, :3], candidate + [0, 0, sim.lift])
                np.testing.assert_allclose(
                    np.linalg.norm(path[:, 3:], axis=1), 1, atol=1e-6
                )
                assert np.linalg.norm(path[-1, :3] - path[0, :3]) > 1e-5
            ref, success = sim.drop(pts[0])
            assert success == trials[0][1]
            np.testing.assert_allclose(
                trials[0][0][-1],
                np.r_[ref.xpos[sim.body], ref.xquat[sim.body]],
                atol=1e-8,
            )
            print("Trials", name, len(pts), sum(ok for _, ok in trials), flush=True)
            planes = project(name, layers)
            assert len(planes) == len({c[2] for c, *_ in planes})
            assert all(c[2] <= p[:, 2].max() + 0.002 for c, *_ in planes)
            print(name, len(p), len(layers), flush=True)
    finally:
        server.stop()


if __name__ == "__main__":
    check()
