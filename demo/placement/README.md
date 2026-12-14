# SPOTS placement viewer

## Browser demo

[Open the placement lab](https://joonhyung-lee.github.io/spots/#interactive-demo).
**Objects** selects 1, 4 or 8 independent placements of the same object.
Changing the scene or count runs MuJoCo and shows the final frame.
**Play** shows the UR5e approaching, grasping, carrying and releasing each
candidate in parallel. Turn **UR5e** off to replay only the free release. Pause, drag the timeline or change playback speed
to inspect contact. **Map** toggles the density overlay.
Click a score to isolate one arm and its placement. Click it again to show all placements.
The colorbar and labels show release density relative to the highest clear
release in each scene. The score stays with the object as it falls. It does
not estimate the probability of a stable landing. Hover for more precision.
**Opacity** sets the maximum opacity. Low scores retain at least 30% of that level.
The camera supports orbit, pan and zoom.

The browser runs MuJoCo 3.11.0 in WebAssembly workers for 2.4 simulated
seconds. It downloads the scene and candidate data, then computes the trajectories locally. The README GIFs sample these runs more densely near release.
The last frame is a snapshot, not a stability verdict.

The first 4.8 s use precomputed UR5e inverse kinematics with the repository's
RG2 finger linkage. Each scene uses a staged pickup and a fixed virtual base.
The gripper carries the object at a prescribed transform. At release the
browser starts free-body dynamics from rest while the arm opens and retracts.
The robot overlay is kinematic. It does not exert forces on the scene.

A † marks a path where the arm or carried object penetrates another scene
body by more than 1 mm in the sampled collision model. The exporter checks
every 12 ms through retraction, excluding the released object after handoff.
These paths stay visible for comparison. The check does not verify grip
forces, actuator limits or safe hardware operation.

The web export starts from settled props at rest and uses compact convex
collision components. Each world can move its props. The
viewer draws one shared background and overlays the target trajectories.
Outcomes can differ from the desktop simulation. This demo does not run the
language model, plan grasps, or reproduce the real-robot experiments.

To rebuild the Pages assets, use the Python environment below with Node.js
and npm. Supply a separate output directory.

```sh
python -m pip install fast-simplification
sh demo/placement/web/build.sh /tmp/spots-site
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
