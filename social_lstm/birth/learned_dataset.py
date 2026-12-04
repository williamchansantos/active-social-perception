"""Step 1 of the learned undetected-pedestrian model: record training episodes.

The learned model corrects the tracker's undetected intensity D from what the robot
has observed. To train it we need episodes in which the robot's observations and the
true pedestrian positions are both known. This script records them with the lab's own
recorder (`calibrate_ppp.record_one`), so the setup is identical to the lab's
calibration episodes:

    prior        fitted on the first quarter of each recording
    episodes     robot runs (Risk-Aware Gaze planner, 60 deg / 4 m camera) that start
                 in the second quarter
    per step     robot state, detections, true positions of all pedestrians, plan

Nothing here touches the second half of a recording, where the test episodes are.
The lab's 160 calibration episodes (seed 101, results/ppp_calibration/logs.pkl) are
kept as the validation set; this script records new ones with another seed for
training. Features are not stored: they are rebuilt by replaying a tracker over the
log, so the inputs can be changed later without recording again.

    python3 -m social_lstm.birth.learned_dataset record --per-scene 400   # ~15 min
    python3 -m social_lstm.birth.learned_dataset count

Assumption to keep in mind: the second quarter of a recording is short, so episodes
overlap in time and are not independent samples of the crowd.
"""
from __future__ import annotations

import argparse
import os
import pickle
from multiprocessing import Pool
from typing import List

import numpy as np

os.environ.setdefault("LOO_PREFIX", "loorot")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import calibrate_ppp as cal  # noqa: E402

OUT = "plots/birth/learned"
TRAIN_SEED = 201  # the lab's calibration episodes use 101, the test episodes 61
WINDOW = 6.0  # m; pedestrians within this distance of the robot are counted as targets


def record(per_scene: int, workers: int, seed: int = TRAIN_SEED) -> None:
    """Record `per_scene` training episodes per scene and save them to OUT/train_logs.pkl."""
    os.makedirs(OUT, exist_ok=True)
    jobs = [(ep, "train", seed) for sc in cal.SCENE_NAMES for ep in cal.train_episodes(sc, per_scene, seed=seed)]
    recs: List[dict] = []
    with Pool(workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(cal.record_one, jobs)):
            recs.append(rec)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    recs.sort(key=lambda r: (r["scene"], len(r["log"])))
    with open(f"{OUT}/train_logs.pkl", "wb") as f:
        pickle.dump(recs, f)
    print(f"saved {len(recs)} episodes to {OUT}/train_logs.pkl")


def load(split: str) -> List[dict]:
    """Episodes of a split: 'train' (ours, seed 201), 'val' (lab calibration, seed 101), 'test' (seed 61)."""
    if split == "train":
        with open(f"{OUT}/train_logs.pkl", "rb") as f:
            return pickle.load(f)
    with open(f"{cal.OUT}/logs.pkl", "rb") as f:
        return pickle.load(f)["train" if split == "val" else "test"]


def count_one(rec: dict) -> np.ndarray:
    """[steps, untracked pedestrians within WINDOW of the robot, tracked ones] for one episode."""
    from robot_nav.camera import CameraConfig
    from robot_nav.pmb import PMBConfig, PMBTracker

    prior = cal.prior_for(rec["scene"], rec["split"])
    tr = PMBTracker(prior, CameraConfig(fov_deg=cal.FOV, max_range=cal.RANGE),
                    PMBConfig(prune_pos_std=1.0, rate_prior_strength=1.0))
    out = np.zeros(3)
    for s in rec["log"]:
        tr.step(s["det"], s["x_est"])
        near = [pid for pid, q in s["peds"].items() if np.linalg.norm(q - s["x"][:2]) <= WINDOW]
        out += [1, sum(pid not in tr.tracks for pid in near), sum(pid in tr.tracks for pid in near)]
    return out


def count(workers: int) -> None:
    """Print how many training examples each split holds."""
    print(f"{'split':6s} {'scene':8s} {'episodes':>9s} {'steps':>7s} {'untracked within 6 m':>21s} {'per step':>9s} {'tracked':>8s}")
    for split in ("train", "val", "test"):
        try:
            recs = load(split)
        except FileNotFoundError:
            print(f"{split:6s} not recorded yet")
            continue
        with Pool(workers) as pool:
            c = np.array(pool.map(count_one, recs))
        for sc in list(cal.SCENE_NAMES) + ["all"]:
            m = np.array([sc in ("all", r["scene"]) for r in recs])
            n = c[m].sum(0)
            print(f"{split:6s} {sc:8s} {m.sum():9d} {n[0]:7.0f} {n[1]:21.0f} {n[1] / n[0]:9.2f} {n[2]:8.0f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("record", "count"))
    ap.add_argument("--per-scene", type=int, default=400, help="training episodes per scene")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    if args.command == "record":
        record(args.per_scene, args.workers)
    else:
        count(args.workers)


if __name__ == "__main__":
    main()
