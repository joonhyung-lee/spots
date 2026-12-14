"""Headless SPOTS demo: physical stability check + score map + offline reasoning.

Stage 1 mirrors demo/scene/kitchen_with_dish_ray/kitchen_rack_white_ray.py
(the paper's simulation-driven stability verification): candidate plate
poses are sampled inside the white dish rack, every candidate is dropped in
MuJoCo with orientation noise, and it is kept as "feasible" when the plate's
quaternion w stays inside the upstream bounds.  It runs with a few Ray
actors on CPU instead of 48 CPUs + 4 GPUs.

Stage 2 builds the physical score map (weighted KDE from utils/score_map.py)
from the Stage 1 result and from the feasibility data bundled upstream.

Stage 3 replaces the GPT-4 call with a fixed, offline answer in the format
the notebooks parse ("Recommended region: [..], Not recommended region:
[..]"); no API key is read and no external service is called.  The semantic
score is combined with the physical one and the best placement is simulated
again to check it is stable.
"""
import os
import re
import sys
import tempfile
import time

import numpy as np
import ray

REPO = os.environ.get("SPOTS_ROOT", "/opt/spots")
sys.path.insert(0, REPO)

from utils.mujoco_parser import MuJoCoParserClass  # noqa: E402
from utils.mujoco_parser_w_ray import MuJoCoParserClassRay  # noqa: E402
from utils.score_map import get_score_map, sample_pcd_from_score_map  # noqa: E402
from utils.util import fill_object, get_geom_region_type3, get_geom_region_type4  # noqa: E402

XML = os.path.join(REPO, "asset", "scene_kitchen_dish_rack_white.xml")
BUNDLED = os.path.join(REPO, "demo", "scene", "kitchen_with_dish", "data", "20230909", "white")
SCENE = "kitchen_white"
TARGET = "kitchen-plate"
INIT_UR_Q = np.deg2rad([-90, -130, 120, 100, 45, -90])
# Same arguments as kitchen_rack_white_ray.py
SAMPLE_KW = dict(offset=[0, 0, 0.12], scene=SCENE, threshold=0.03,
                 resolution_table=(9, 9, 9), resolution_shelf=(6, 6, 6),
                 resolution_obj=(15, 15, 1), x_range=[0.40, 1.15], z_range=[0.7, 1.3])
CHECK_KW = dict(scene=SCENE, var_threshold=150, VERBOSE=False, quat_bounds=[0.64, 0.79],
                perturb_tick=500, noise_scale=0.0015, target_obj_name=TARGET,
                offset=np.array([0, 0, 0.01]), init_q=INIT_UR_Q, nstep=100, end_tick=3000)
# Offline stand-in for the GPT-4 answer (format parsed by the notebooks).
OFFLINE_LLM_ANSWER = ("I recommend the region [dish_rack] to place the plate. "
                      "Summary: Recommended region: [dish_rack], Not recommended region: [mug_cup]")


def log(msg):
    print(f"[demo] {msg}", flush=True)


def check_positions(envs, positions):
    """Run the upstream feasibility check, one candidate per actor call.

    Upstream get_feasible_position() keeps appending to one quat_list for all
    candidates of a call, so a call with many candidates rejects everything
    after the first unstable one; upstream used 48 actors (about one candidate
    each).  Sending one candidate per call gives the same per-candidate test.
    """
    pending = []
    for i, p in enumerate(positions):
        env = envs[i % len(envs)]
        env.get_feasible_position.remote(np.array([p]), **CHECK_KW)
        pending.append((p, env.get_feasible_place_positions.remote()))
    feasible, quat_ranges = [], []
    for p, ref in pending:
        pts, qr_list = ray.get(ref)
        if len(pts) > 0:
            feasible.append(p)
            quat_ranges.append(qr_list[-1])
    return np.array(feasible).reshape(-1, 3), np.array(quat_ranges).reshape(-1, 1)


def unflatten(pcd, rng):
    """All candidates share one z (resolution_obj has 1 z level), which can make
    the 3-D KDE covariance singular; add 0.1 mm of z jitter in that case."""
    if np.ptp(pcd[:, 2]) < 1e-6:
        pcd = pcd + np.c_[np.zeros((len(pcd), 2)), rng.normal(0, 1e-4, len(pcd))]
    return pcd


def score_at(points, pcd, weights, bandwidth=0.1):
    from scipy import stats
    kde = stats.gaussian_kde(pcd.T, bw_method=bandwidth, weights=weights.squeeze())
    d = kde(points.T)
    return d / d.max()


def in_box(points, box_pts, margin=0.0):
    lo, hi = box_pts.min(axis=0) - margin, box_pts.max(axis=0) + margin
    return np.all((points[:, :2] >= lo[:2]) & (points[:, :2] <= hi[:2]), axis=1)


def main():
    seed = int(os.environ.get("SPOTS_SEED", "0"))
    n_workers = int(os.environ.get("SPOTS_WORKERS", "8"))
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    out_dir = os.environ.get("SPOTS_OUT") or tempfile.mkdtemp(prefix="spots_demo_")
    os.makedirs(os.path.join(out_dir, "data"), exist_ok=True)
    os.chdir(out_dir)  # upstream writes ./data/filtered_pcd.npy
    checks = {}

    t0 = time.time()
    ray.init(num_cpus=n_workers, num_gpus=0, include_dashboard=False,
             object_store_memory=200 * 1024 * 1024, log_to_driver=False,
             ignore_reinit_error=True)
    envs = [MuJoCoParserClassRay.remote(name=f"UR5e in Ray idx[{i}]", rel_xml_path=XML,
                                        VERBOSE=False, USE_MUJOCO_VIEWER=False,
                                        MODE="offscreen", env_id=i) for i in range(n_workers)]
    idxs_forward = ray.get(envs[0].get_idxs.remote())[0]
    ray.get([e.init_set_state.remote(scene=SCENE) for e in envs])
    ray.get([e.forward.remote(q=INIT_UR_Q, joint_idxs=idxs_forward) for e in envs])
    log(f"Ray: {n_workers} MuJoCo actors ready in {time.time() - t0:.1f} s")

    # ---- Stage 1: candidate sampling + simulated stability check ----------
    positions = ray.get(envs[0].get_sampled_position.remote(**SAMPLE_KW))
    log(f"Stage 1: {len(positions)} candidate plate positions in the dish rack")
    t1 = time.time()
    feasible, quat_range = check_positions(envs, positions)
    log(f"Stage 1: {len(feasible)}/{len(positions)} placements stable "
        f"(quat w in [0.64, 0.79] under noise) in {time.time() - t1:.1f} s")
    np.save(os.path.join(out_dir, "data", "feasible_pcd.npy"), feasible)
    np.save(os.path.join(out_dir, "data", "quat_range.npy"), quat_range)
    checks["stage1_feasible_found"] = len(feasible) >= 2

    bundled = np.load(os.path.join(BUNDLED, "feasible_pcd_20230908_c48_g4_worker48_2.npy"))
    bundled_q = np.load(os.path.join(BUNDLED, "quat_range_20230908_c48_g4_worker48_2.npy"))
    if len(feasible):
        dist = np.linalg.norm(bundled[:, None, :2] - feasible[None, :, :2], axis=2).min(axis=1)
        near = int((dist < 0.03).sum())
        log(f"Stage 1: bundled upstream result has {len(bundled)} feasible points; "
            f"{near} of them lie within 3 cm (xy) of a point found here")
        log(f"Stage 1: feasible x range here [{feasible[:, 0].min():.2f}, {feasible[:, 0].max():.2f}], "
            f"bundled [{bundled[:, 0].min():.2f}, {bundled[:, 0].max():.2f}]")

    # ---- Stage 2: physical score map (weighted KDE) ------------------------
    score_b, di_b = get_score_map(bundled, nbins=30, bandwidth=0.1, PLOT=False, weights=bundled_q)
    samples_b = sample_pcd_from_score_map(score_b, bundled, di_b, nbins=30, num_samples=20)
    log(f"Stage 2: bundled data score map {score_b.shape}, 20 samples, "
        f"mean xyz {np.round(samples_b.mean(axis=0), 3).tolist()}")
    checks["stage2_bundled_scoremap"] = bool(np.isfinite(score_b).all() and score_b.max() == 1.0)
    if len(feasible) >= 4:
        score_n, _ = get_score_map(unflatten(feasible, rng), nbins=30, bandwidth=0.1, PLOT=False,
                                   weights=np.maximum(quat_range, 1e-6))
        log(f"Stage 2: own score map {score_n.shape}, max {score_n.max():.2f}")
        cand, cand_q = feasible, quat_range
    else:
        log("Stage 2: too few own feasible points for a KDE; using the bundled ones")
        cand, cand_q = bundled, bundled_q
    phys = score_at(cand, unflatten(cand, rng), np.maximum(cand_q, 1e-6))

    # ---- Stage 3: reasoning (offline stand-in for GPT-4) -------------------
    text = OFFLINE_LLM_ANSWER.lower()
    rec = re.search(r"recommended region: \[(.*?)\]", text).group(1)
    not_rec = re.search(r"not recommended region: \[(.*?)\]", text).group(1)
    log(f"Stage 3: LLM step NOT run (no API key); offline answer -> recommended [{rec}], "
        f"not recommended [{not_rec}]")
    # Plain (non-Ray) parser with the same object poses as init_set_state()
    probe = MuJoCoParserClass(name="probe", rel_xml_path=XML, VERBOSE=False, MODE="window")
    probe.model.joint(probe.model.body("dish_rack").jntadr[0]).qpos0[:3] = [0.9, 0.35, 0.82]
    probe.model.joint(probe.model.body("mug_cup").jntadr[0]).qpos0[:3] = [0.9, -0.3, 0.85]
    probe.reset()
    rec_box = fill_object(get_geom_region_type4(probe, rec), (5, 5, 5))
    bad_box = fill_object(get_geom_region_type3(probe, not_rec), (5, 5, 5))
    sem = np.where(in_box(cand, rec_box, 0.02), 1.0, 0.1)
    sem = np.where(in_box(cand, bad_box, 0.05), 0.0, sem)
    combined = phys * sem
    prob = combined / combined.sum()
    best = cand[int(np.argmax(prob))]
    log(f"Stage 3: {int((sem == 1.0).sum())}/{len(cand)} candidates in recommended region; "
        f"best placement {np.round(best, 3).tolist()} p={prob.max():.3f}")

    # ---- Re-simulate the chosen placements ---------------------------------
    # The check is stochastic (orientation noise, unseeded actors), so the
    # top-k placements are re-simulated several times and compared with k
    # candidates drawn uniformly from all sampled positions.
    k, reps = 10, 3
    top = cand[np.argsort(-prob)[:k]]
    rand = positions[np.random.choice(len(positions), size=k, replace=False)]
    top_ok = len(check_positions(envs, [p for p in top for _ in range(reps)])[0])
    rand_ok = len(check_positions(envs, [p for p in rand for _ in range(reps)])[0])
    top_rate, rand_rate = top_ok / (k * reps), rand_ok / (k * reps)
    log(f"Stage 3: re-simulation, top-{k} SPOTS placements stable {top_ok}/{k * reps} "
        f"({top_rate:.0%}) vs {k} uniform candidates {rand_ok}/{k * reps} ({rand_rate:.0%})")
    checks["stage3_top_placements_stable"] = top_rate >= 0.5 and top_rate > rand_rate

    # Negative control: a vertical plate dropped on the open table (outside
    # the rack) must fall over and be rejected by the same test.
    bad, _ = check_positions(envs[:1], [np.array([0.60, 0.0, 0.95])])
    log(f"Control: plate released upright on the open table judged stable: {len(bad) == 1}")
    checks["control_unsupported_rejected"] = len(bad) == 0

    ray.shutdown()
    for k, v in checks.items():
        log(f"check {k}: {'ok' if v else 'FAILED'}")
    log(f"outputs in {out_dir}; total {time.time() - t0:.1f} s")
    passed = all(checks.values())
    log(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
