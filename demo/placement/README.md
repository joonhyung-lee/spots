# SPOTS placement viewer

## Browser demo

[Open the placement lab](https://joonhyung-lee.github.io/spots/#interactive-demo).
Choose a scene and press **Play**. **Objects** shows 1, 4 or 8 independent
proposals together. Click a score to isolate a proposal, then use **Grip view**
to follow the fingers. The two readings in newtons are the summed normal
forces between the object and each pad. The group count includes grasps with
both readings above 0.1 N at the displayed instant.

**Paths** traces the midpoint of the two gripper pads from grasp to release.
The five markers show grasp, lift, mid-carry, approach and release.
Each color identifies a proposal. Hover over a score to highlight its path
or click to isolate it. Grip view and free drops hide the paths.
The three rack scenes keep their carry height and lower the robot's release
target by 15 mm on the final descent.

**Ego view** follows the wrist camera of the highest-density proposal until
you select another score. The quaternion shows the same object's orientation
in world coordinates (w, x, y, z). The inset clips the first 6 cm to keep the
camera housing out of view.

With **UR5e** enabled, the browser replays 7.2 seconds of MuJoCo dynamics
recorded by `arm.py`. The exporter runs 3,600 calls to `mj_step` at 2 ms per
proposal. Inverse kinematics supplies actuator references. After initialization,
the object moves through contact and gravity, including after the gripper opens.
Each binary row contains 12 simulated joint positions, the object's XYZ and
WXYZ pose, and two pad forces, sampled every 12 ms as little-endian float32.
The background shows the shared initial arrangement of the other props.

The demo uses virtual base and pickup positions, passive rails for upright
plates and a parallel-finger RG2 model with flat friction pads. The seven RG2
visual meshes retain their original triangles. The contact parameters, linkage
and controller are simulation settings. Forces have not been calibrated against
physical hardware. A † marks an arm contact with a scene prop deeper than
1 mm at a sampled step. Grip contact alone does not establish placement success.

Turn **UR5e** off for the independent 2.4-second free drops computed in
MuJoCo WebAssembly workers. The gallery GIFs show this mode.

**Heatmap** shows relative release density. **Opacity** adjusts the object fill.
The scores use the original KDE evaluated at the proposed releases, normalized
to the maximum displayed set of eight. They do not measure grasp success.
For Books by Genre, Books and Glass, Category Shelf, Category Trays, Fruit and Can and Trays,
`receptacles.py` specifies example sites relative to the settled shelves, trays
and bowls. The same footprints clip the heatmaps. The export checks for an
initially clear release. The verifier checks final object origins against the
footprints in both modes, without requiring the entire mesh to fit.

To rebuild the Pages assets, use the Python environment below with Node.js
and npm. Supply a separate output directory.

```sh
python -m pip install fast-simplification
sh demo/placement/web/build.sh /tmp/spots-site
python -m demo.placement.verify_web /tmp/spots-site/demo/data
python -m http.server --directory /tmp/spots-site --bind 127.0.0.1 8080
```

Open http://127.0.0.1:8080/demo/. The build bundles Three.js locally
and copies the MuJoCo runtime, assets and licenses.

To test all 12 scenes and refresh the README previews, install Playwright
for Python, Chrome and FFmpeg. Run this from the repository root with the
test server running.

```sh
python demo/placement/web/gallery.py http://127.0.0.1:8080/demo/
```

## Placement scoring

The notebooks now share `utils/score_map.py`. The KDE uses a 1 mm minimum
bandwidth along each principal axis so coplanar candidates need no random
height jitter. Each Ray candidate starts with an empty orientation history.
In the kitchen examples, region preferences use a shared world grid. The
penalty helper now returns a negative density term for addition to a score.
Run `python -m unittest discover -s tests` to check scoring and sampling.

## Desktop gallery

Open [index.html](index.html) for the local gallery. Compare the highest clear single release with the independent parallel trials.
The Density tab shows the same single scene with the overlay off and on. The white
rack also compares five original jitter seeds with the revised ranking.

## Desktop simulation

Run from the repository root in a separate environment from the Ray demo.
Tested on macOS with Python 3.12, mjlab 1.6.0, mjviser 0.0.14, viser 1.1.1,
MuJoCo 3.11.0, SciPy and Pillow.

```sh
python -m demo.placement.viewer --port 8791
python -m demo.placement.verify  # optional, in a second shell
```

Open http://127.0.0.1:8791. Choose a scene and press **Simulate** to compute and
play fresh MuJoCo trajectories together. The initial view shows the final
poses. **Parallel** runs up to eight CPU workers with separate MuJoCo data
and a shared read-only model. Each release interacts with the original props.
The translucent objects are alternatives and cannot collide with each other.
They share one view of the pre-settled props, so trial-specific movements
of surrounding objects are visible only in **Single** mode.

- **Trials** requests 2–10 distinct positions, evenly spaced by density rank
  among clear releases. The default is eight. If fewer positions are available,
  the counter shows the number actually run.
- **Fill %** sets the opacity of the original visual mesh (35% by default).
  Set it to 0% for outlines alone or 100% for opaque surfaces.
  Each camera traces the silhouette of the target's convex hull. Darker teal
  means higher KDE at release relative to the highest clear release. Tied
  density values share a color. Only the contour uses a convex hull. All trials
  share one full-resolution visual mesh per target with its original UVs and
  a texture capped at 1024 px on the longest side. Collision geometry stays
  hidden and the physics model is unchanged.
- **Map %** and **Candidates** control the recorded distribution underneath.
- **Single** shows one original textured target with the rest of its world.
  Select **Rank** to change the release.

All paths start together and hold their last frame once finished. Failed
trials remain in the count, even if the object falls outside the camera view.
Playback slows the first 0.4 seconds to show contact. Drag to orbit and
scroll to zoom. Tabs share scene controls and have independent cameras.
Robot reveals the arm in the three bookcase views where it blocks the shelf.
The additional XML entries are geometry previews without placement data.

## Physics and interpretation

The 12 tasks use the initial poses in poses.json. These come from the Ray
presets (seed 0, first actor) and dense, fruit and can notebooks. They do
not reproduce every historical worker's random clutter. The viewer removes
the rear side table, parked objects and glasses above the absent third tier
of the small bookshelf from rendering and collisions in memory.

Props settle for two seconds (20 for the rolling glasses in Books by genre). The
target is released as a free body with zero velocity. See simulation.py
for target, orientation and height, including the apple for Fruit and
pr_cokeCan for Can and trays. The arm holds its initial command. There is
no grasping or motion planning. Settled requires active contact above the
floor, speed below 1 cm/s and angular speed below 0.1 rad/s for ten consecutive
samples at about 30 Hz. Each run lasts between one and roughly five simulated
seconds. An object can settle in an unintended location or orientation.

Rank lists up to ten releases that clear the settled layout. With the tested
versions, Books by genre starts at rank 3 and Books and glass at rank 2.
All six raw Small bookshelf candidates intersect props or a board.
Single uses a +12 mm Y offset. Parallel searches for clear releases beside
the books at +12 or +48 mm Y with local X offsets and evaluates density at
the adjusted coordinates. The recorded distribution stays unchanged. In the
white rack comparison, original seed 0 starts at rank 2.

## Density

The overlays show the recorded candidate XY coordinates projected onto the
table or shelf boards. Color shows relative density at the original sampled
heights. Layers sharing a support use the highest density per pixel.
Red marks the highest density rank, even if blocked. Navy marks the next
nine. The simulated object can move away from the release coordinates.

The white rack uses 39 fixed8 poses. heldout.npy preserves six historical
replays per pose for ranking regression tests. Other scenes use the clouds
in viewer.py and inverse span weights when available. Dense bookshelf uses
uniform weights. Can and trays shares the tray cloud from the Coke notebook.
