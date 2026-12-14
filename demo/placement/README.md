# SPOTS placement viewer

Run any of the [12 tasks](../../README.md#quick-starts) from the repository root.

```sh
uv sync
uv run spots.py white-rack
```

Viser starts the simulation when you connect. Select **Run again** to repeat or press **Ctrl+C** to stop. For a headless server, add `--no-browser --port 8791`.

## White Rack scoring example

[![White Rack scoring example — parallel placements, weighted KDE, receptacle selection and UR5e execution](https://joonhyung-lee.github.io/spots/assets/placement/SPOTS-teaser.gif)](https://joonhyung-lee.github.io/spots/assets/placement/SPOTS-teaser.gif)

Of 39 recorded poses, four start in collision. MuJoCo simulates the remaining 35. Two plates land outside the rack and six tilt more than 20° from upright. The 27 accepted poses define the weighted density.

Seed 445 gives eight candidates. The UR5e attempts candidate 7, which has the highest relative density (0.79). The score measures density relative to the peak, not the probability of success. The local example uses a fixed receptacle and makes no language model calls.

## Compare placements

```sh
uv run python -m demo.placement.viewer
```

Choose a scene and press **Simulate**. **Parallel** overlays independent rollouts. **Single** shows how the surrounding objects move. The [browser demo](https://joonhyung-lee.github.io/spots/#interactive-demo) replays recorded UR5e trajectories.

## Rebuild the demo and figures

Run from the repository root with Node.js, npm, Chrome and FFmpeg installed. Use a separate output directory for the web assets.

```sh
uv run --with fast-simplification sh demo/placement/web/build.sh /tmp/spots-site
uv run python -m demo.placement.verify_web /tmp/spots-site/demo/data
uv run sh demo/placement/figure/build.sh /tmp/spots-site
uv run sh demo/placement/figure/build.sh /tmp/spots-site --teaser
```

The last two commands regenerate the GIFs and JPG in [renders](renders/).
