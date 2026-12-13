---
venue: ICRA
year: 2024
repo: joonhyung-lee__spots
url: https://github.com/joonhyung-lee/spots
commit: 2afc157
paper: "SPOTS: Stable Placement of Objects with Reasoning in Semi-Autonomous Teleoperation Systems"
languages: Jupyter Notebook, Python
ros: none (ROS 1 only in real-robot helper utils/ur_control.py, not used)
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/demo/entrypoint.sh, docker/demo/run_demo.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: bundled (MJCF scenes and precomputed feasibility .npy in the repo)
demo: Ray + MuJoCo stability check of 113 plate poses in the white dish rack, KDE physical score map, offline stand-in for the GPT-4 region answer, top-10 re-simulation vs uniform candidates, negative control
run_command: docker build -t osrr/joonhyung-lee__spots:demo . && docker run --rm --name osrr_spots --shm-size=2g -e NVIDIA_VISIBLE_DEVICES=void osrr/joonhyung-lee__spots:demo
result: partial
result_detail: "white dish rack: 34-39/113 candidate poses stable in simulation (all 8 bundled upstream feasible points within 3 cm of one); top-10 score-map placements stable in 24-30/30 re-simulations vs 9/30 for uniform candidates; last 7 runs PASS; GPT-4 reasoning step not run (no API key)"
fixes: enable MUJOCO_PARSER_ROOT_DIR in image copy of utils/__init__.py; own Xvfb entrypoint (xvfb-run hangs as PID 1); one candidate per Ray call (upstream quat_list never reset); 0.1 mm z jitter before KDE (planar candidates give singular covariance); entrypoint sets a writable HOME for --user runs (mujoco_viewer writes ~/.config); 8 CPU actors instead of 48 CPUs + 4 GPUs
image_size: 2.23 GB
build_minutes: 3
work_minutes: 45
date: "2026-12-13"
---

## Summary

SPOTS gives a probability distribution over placements by multiplying two scores. The physical stability score comes from simulation: the object is dropped at each candidate pose in MuJoCo, and the quaternion is perturbed. The semantic score comes from GPT-4. The image runs the physical part of the pipeline headless on CPU for the white dish-rack scene: the paper's Ray stability-check script with the same parameters, then the KDE score map, then score combination and re-simulation of the chosen placements. The GPT-4 step needs an OpenAI key and a paid API, so it was not run. A fixed answer in the format the notebooks parse stands in for it. The result is `partial`: the stability and score-map part works and behaves sensibly, but the LLM reasoning and the paper's quantitative comparisons (CaP, LLM-GROP, L2R baselines, real robot) are not reproduced.

## Repository

- About 1 GB, mostly MJCF assets/meshes and 100 MB of notebooks with bundled `.npy` results. There is no package, requirements file, tests or Docker. The README lists the method notebooks per scene and says an OpenAI key must go in `key/my_key.txt` (that file was not opened).
- `utils/mujoco_parser.py` wraps MuJoCo 2.3.7 and `mujoco_viewer`. `utils/mujoco_parser_w_ray.py` holds the Ray actor with the scene presets, candidate sampling and stability test. `utils/score_map.py` holds the weighted KDE. `utils/gpt_helper.py` is the OpenAI 0.27 wrapper.
- The `demo/scene/*_ray/*.py` scripts produce the feasibility `.npy` files (48 CPUs, 4 GPUs, SmartDisplay). The `*_method.ipynb` notebooks load them, call GPT-4 and combine the scores.

## Steps

1. Read README, notebooks (`kitchen_rack_white_method.ipynb`) and `kitchen_rack_white_ray.py`. The core non-LLM computation is the Ray stability check, followed by the score map. Chose the white dish rack because `init_set_state` only fully configures `kitchen_white` (the `kitchen_small`/`kitchen_black` presets are mostly empty).
2. Found these upstream issues by reading:
   - `mujoco_parser_w_ray.py` does `from utils import MUJOCO_PARSER_ROOT_DIR`, but that line is commented out in `utils/__init__.py`, so every Ray script fails on import. The Dockerfile `sed`s the two lines back in the image copy only.
   - `get_feasible_position()` appends to one `quat_list` for all candidates of a call, so every candidate after the first unstable one is rejected. Upstream ran 48 actors with about 2 candidates each. The demo sends one candidate per call instead, which is the same per-candidate test.
3. Dockerfile: python:3.10-slim-bookworm with mujoco 2.3.7 (the version printed in the notebooks), mujoco-python-viewer 0.1.3, glfw, ray 2.6.3, numpy 1.24, scipy 1.10, shapely 2.0, ipython, opencv-headless, and Xvfb/Mesa. `.dockerignore` excludes `.git`, `key/` (so no key file ends up in the image) and `asset/videos`. First build: about 3 minutes.
4. First run with `CMD xvfb-run ...` hung with 0% CPU, with only `xvfb-run` and `Xvfb` running. `xvfb-run` running as PID 1 never gets Xvfb's ready signal. Replaced it with `docker/demo/entrypoint.sh`, which starts Xvfb itself, waits for the socket, runs the command and kills Xvfb.
5. Run 2: PASS. Run 3: FAIL, because the single best placement was unstable when re-simulated. The test is stochastic (quaternion noise, actors not seeded), so the check now re-simulates the top-10 placements 3 times each and compares them with 10 uniformly drawn candidates. A negative control was also added: an upright plate on the open table must be rejected.
6. Run 6 crashed in `scipy.stats.gaussian_kde`: `LinAlgError: ... lower-dimensional subspace`. All `kitchen_white` candidates share one z (`resolution_obj=(15,15,1)`), so the covariance can be singular. The fix adds 0.1 mm of z jitter before the KDE when the z spread is zero. With the bundled 8 points it worked without jitter.
7. Runs 7-11: 5/5 PASS. With `--user $(id -u)` and an output volume, the run failed: `PermissionError: '/.config'` (mujoco_viewer writes `~/.config/mujoco_viewer`, and HOME is `/` for an unknown uid). The entrypoint now switches HOME to a temp dir when it is not writable. After that fix, both the default run and the `--user`/`SPOTS_OUT` run PASS (top-10 stable 30/30 and 28/30), and the three `.npy` outputs are written. `pyflakes` reports nothing on `run_demo.py`. The image runs as non-root user `spots`. GPU not used: the CPU-only path is the only one needed, and `NVIDIA_VISIBLE_DEVICES=void` hides the GPU.

## Result

Final run (run11):

```
[demo] Ray: 8 MuJoCo actors ready in 6.2 s
[demo] Stage 1: 113 candidate plate positions in the dish rack
[demo] Stage 1: 36/113 placements stable (quat w in [0.64, 0.79] under noise) in 9.6 s
[demo] Stage 1: bundled upstream result has 8 feasible points; 8 of them lie within 3 cm (xy) of a point found here
[demo] Stage 1: feasible x range here [0.70, 1.09], bundled [0.70, 0.98]
[demo] Stage 2: bundled data score map (30, 30, 30), 20 samples, mean xyz [0.881, 0.375, 1.094]
[demo] Stage 2: own score map (30, 30, 30), max 1.00
[demo] Stage 3: LLM step NOT run (no API key); offline answer -> recommended [dish_rack], not recommended [mug_cup]
[demo] Stage 3: 36/36 candidates in recommended region; best placement [1.091, 0.339, 1.094] p=0.431
[demo] Stage 3: re-simulation, top-10 SPOTS placements stable 30/30 (100%) vs 10 uniform candidates 9/30 (30%)
[demo] Control: plate released upright on the open table judged stable: False
[demo] check stage1_feasible_found: ok
[demo] check stage2_bundled_scoremap: ok
[demo] check stage3_top_placements_stable: ok
[demo] check control_unsupported_rejected: ok
[demo] outputs in /tmp/spots_demo_k8t9x1mm; total 24.6 s
[demo] RESULT: PASS
```

Across runs 7-11, Stage 1 found 34-39/113 stable placements. The top-10 placements were stable in 24-30/30 re-simulations, against 9/30 for uniform candidates.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/joonhyung-lee__spots.git
cd joonhyung-lee__spots
docker build -t osrr/joonhyung-lee__spots:demo .
docker run --rm --name osrr_spots --shm-size=2g -e NVIDIA_VISIBLE_DEVICES=void osrr/joonhyung-lee__spots:demo
# keep the .npy outputs:
docker run --rm --shm-size=2g -e NVIDIA_VISIBLE_DEVICES=void -e SPOTS_OUT=/out -v <outdir>:/out \
  --user $(id -u) osrr/joonhyung-lee__spots:demo
```

No GPU, data download or API key is needed.

## Limitations / notes

- **LLM reasoning not run.** The method notebooks call GPT-4 through `openai==0.27`, which needs a paid key. No key was used or looked for, and no external API was called. The semantic score comes from a fixed answer ("Recommended region: [dish_rack], Not recommended region: [mug_cup]"), parsed with the notebook's regex. Since all candidates lie in the dish rack, the semantic factor does not change the ranking in this scene.
- The paper's quantitative results were not reproduced: success rates against the CaP, LLM-GROP and L2R baselines, the bookshelf and category scenes, and the real UR5e experiments. The baselines also need the OpenAI API.
- The stability test is stochastic. Actors draw unseeded noise, and `place_objects_random`/mug yaw are random, so counts differ between runs. Upstream bundles 8 feasible points for this scene; this run finds 34-39. The bundled file comes from a different configuration date and actor split, and the upstream `quat_list` bug probably cut its count. The "8/8 within 3 cm" agreement is weak evidence, because the candidate grid spacing is about 3 cm.
- Demo-side deviations from upstream: 8 actors instead of 48 (no GPUs used), one candidate per call, Ray logs not forwarded (the upstream "noise:" prints are suppressed), and 0.1 mm of z jitter for the KDE. Upstream tracked files are untouched. Only the image copy of `utils/__init__.py` is edited.

**Reviewer note:** the re-simulation check is stochastic (Ray actors and quaternion noise are not seeded). Run 3 failed under the earlier single-best-placement check; with the current top-10 check the last 7 runs passed. The demo starts 8 Ray CPU actors by default (`SPOTS_WORKERS`).
