"""Who are the pedestrians the undetected-pedestrian model fails to predict?

Replays the lab's tracker on the recorded seed-61 test episodes
(results/ppp_calibration/logs.pkl, see `evaluate_multiplier.py`) and answers two questions.

1. How much of the under-prediction is the crowd-density shift? The same replay is
   repeated with two privileged priors (as in `nav_upper_bound.py`):
       scaled        lab prior x true density ratio          (fixes the level)
       second-half   prior fitted on the episodes' own half  (fixes level and pattern)
   and the collision-disk probabilities are compared with the observed frequencies,
   overall and per predicted-risk bin.

2. For the lab prior, every "missed" event (an untracked pedestrian inside the 0.6 m
   collision disk at the planned position k steps ahead) is classified by the state
   of that pedestrian at the time the forecast was made:
       entered later        not yet in the scene when the forecast was made
       dropped track        detected earlier, track pruned since
       in view, undetected  had been inside the camera view without being detected
       cleared area         never in view, but standing where the camera had already
                            reduced the intensity to less than half the prior
       rare place           never in view, where the prior occupancy is below 20 % of
                            the scene mean
       expected place       never in view, where the prior does expect people

    python3 -m social_lstm.birth.diagnose_missed
"""
from __future__ import annotations

import argparse
import os
import pickle
from collections import Counter
from multiprocessing import Pool
from typing import Dict

import numpy as np

os.environ.setdefault("LOO_PREFIX", "loorot")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import calibrate_ppp as cal  # noqa: E402

PRIORS = ("lab", "scaled", "second-half")
CATS = ("entered later", "dropped track", "in view, undetected", "cleared area", "rare place", "expected place")
BINS = [0, 0.01, 0.02, 0.05, 0.1, 1.0001]
_LOGS: Dict[str, list] = {}
_PRIORS: dict = {}


def get_prior(sc: str, kind: str):
    from evaluate_nav import SCENES, scene_frames
    from robot_nav.pmb import fit_scene_prior
    from social_lstm.birth.nav_upper_bound import density_ratio

    if (sc, kind) not in _PRIORS:
        path = SCENES[sc]["path"]
        first, step, last, split = scene_frames(sc)
        if kind == "second-half":
            p = fit_scene_prior(path, frame_range=(split, last + step))
        else:
            p = fit_scene_prior(path, frame_range=(first, split))
            if kind == "scaled":
                r = density_ratio(path, first, split, last)
                p.occupancy, p.birth = p.occupancy * r, p.birth * r
        _PRIORS[(sc, kind)] = p
    return _PRIORS[(sc, kind)]


def replay(ri: int):
    """One test episode: forecast records per prior, and the classified missed events (lab prior)."""
    from robot_nav.camera import CameraConfig
    from robot_nav.pmb import PMBConfig, PMBTracker, channel_mixing, ppp_predict

    rec = _LOGS["test"][ri]
    log, fut = rec["log"], rec["future"]
    out, events, now_split = {}, [], np.zeros(3)
    for kind in PRIORS:
        prior = get_prior(rec["scene"], kind)
        tr = PMBTracker(prior, CameraConfig(fov_deg=cal.FOV, max_range=cal.RANGE), PMBConfig(prune_pos_std=1.0))
        g, centers, mix = prior.grid, prior.grid.centers, channel_mixing(0.02)
        occ = prior.occupancy.sum(0)
        rare = 0.2 * occ[prior.walkable].mean()
        cell = lambda q: (int((q[0] - g.x0) / g.res), int((q[1] - g.y0) / g.res))
        inside = lambda c: 0 <= c[0] < g.nx and 0 <= c[1] < g.ny
        ever_tracked, was_in_view, fc = set(), set(), []
        for t, s in enumerate(log):
            tr.step(s["det"], s["x_est"])
            tracked = set(tr.tracks)
            ever_tracked |= tracked
            for pid, q in s["peds"].items():
                c = cell(q)
                if inside(c) and tr.last_pD[c] > 0:
                    was_in_view.add(pid)
            Dsum = tr.D.sum(0)
            if kind == "lab":  # untracked pedestrians near the robot outside the view: never detected vs dropped
                near_out = (np.linalg.norm(centers - s["x"][:2], axis=-1) <= cal.NEAR) & ~(tr.last_pD > 0)
                for pid, q in s["peds"].items():
                    c = cell(q)
                    if pid not in tracked and inside(c) and near_out[c]:
                        now_split[1 if pid in ever_tracked else 0] += 1
                now_split[2] += tr.rate_mean * Dsum[near_out].sum()
            D = tr.D.copy()
            for k in range(1, cal.H + 1):
                D = ppp_predict(D, prior, mix)
                c_r = s["X"][:, k]
                M = float(D.sum(0)[np.linalg.norm(centers - c_r, axis=-1) <= cal.R_DISK].sum())
                p = 1 - (tr.rate_b / (tr.rate_b + M)) ** tr.rate_a
                peds_k = log[t + k]["peds"] if t + k < len(log) else fut[t + k - len(log)]
                hit = [pid for pid, q in peds_k.items() if pid not in tracked and np.linalg.norm(q - c_r) <= cal.R_DISK]
                fc.append((k, p, len(hit)))
                if kind != "lab":
                    continue
                for pid in hit:
                    if pid in ever_tracked:
                        cat = "dropped track"
                    elif pid not in s["peds"]:
                        cat = "entered later"
                    elif pid in was_in_view:
                        cat = "in view, undetected"
                    else:
                        c = cell(s["peds"][pid])
                        if not inside(c) or occ[c] < rare:
                            cat = "rare place"
                        elif Dsum[c] < 0.5 * occ[c]:
                            cat = "cleared area"
                        else:
                            cat = "expected place"
                    events.append((p, k, cat))
        out[kind] = np.array(fc)
    return out, events, now_split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default="plots/birth/diagnose_missed")
    args = ap.parse_args()
    with open(f"{cal.OUT}/logs.pkl", "rb") as f:
        _LOGS.update(pickle.load(f))
    os.makedirs(args.out, exist_ok=True)
    n = len(_LOGS["test"])
    with Pool(args.workers) as pool:
        res = pool.map(replay, range(n), chunksize=4)
    fc = {k: np.concatenate([r[0][k] for r in res]) for k in PRIORS}
    events = [e for r in res for e in r[1]]
    now = np.sum([r[2] for r in res], axis=0)

    L = [f"{n} seed-61 test episodes, lab tracker replayed\n",
         "1. Collision-disk probability: predicted vs observed, by prior"]
    L.append(f"   {'predicted risk':>14s} " + " ".join(f"{k + ': pred':>18s} {'obs':>7s} {'obs/pred':>8s}" for k in PRIORS))
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        row = f"   {f'{lo:.0%} to {min(hi, 1):.0%}':>14s} "
        for k in PRIORS:
            p, y = fc[k][:, 1], (fc[k][:, 2] > 0).astype(float)
            m = (p >= lo) & (p < hi)
            row += f"{p[m].mean():18.4f} {y[m].mean():7.4f} {y[m].mean() / p[m].mean():8.2f} "
        L.append(row)
    row = f"   {'all':>14s} "
    for k in PRIORS:
        p, y = fc[k][:, 1], (fc[k][:, 2] > 0).astype(float)
        row += f"{p.mean():18.4f} {y.mean():7.4f} {y.mean() / p.mean():8.2f} "
    L.append(row)
    L.append("   Brier score: " + ", ".join(f"{k} {np.mean((fc[k][:, 1] - (fc[k][:, 2] > 0)) ** 2):.5f}" for k in PRIORS))

    L.append("\n2. Missed events with the lab prior, by what the pedestrian was doing when the forecast was made")
    L.append(f"   {'category':<22s} {'all events':>10s} {'share':>6s}   {'risk < 5 %':>10s} {'share':>6s}   {'risk >= 5 %':>11s} {'share':>6s}   {'1-3 steps ahead':>15s} {'share':>6s}")
    allc = Counter(c for _, _, c in events)
    lowc = Counter(c for p, _, c in events if p < 0.05)
    highc = Counter(c for p, _, c in events if p >= 0.05)
    soon = Counter(c for _, k, c in events if k <= 3)
    tot = [sum(x.values()) for x in (allc, lowc, highc, soon)]
    for c in CATS:
        L.append(f"   {c:<22s} {allc[c]:10d} {allc[c] / tot[0]:6.0%}   {lowc[c]:10d} {lowc[c] / tot[1]:6.0%}   "
                 f"{highc[c]:11d} {highc[c] / tot[2]:6.0%}   {soon[c]:15d} {soon[c] / tot[3]:6.0%}")
    L.append(f"   {'total':<22s} {tot[0]:10d} {'':6s}   {tot[1]:10d} {'':6s}   {tot[2]:11d} {'':6s}   {tot[3]:15d}")
    L.append(f"\n3. Untracked pedestrians within 4 m outside the view (per-step counts summed): never detected "
             f"{int(now[0])}, dropped tracks {int(now[1])} ({now[1] / (now[0] + now[1]):.0%}); tracker expected {now[2]:.0f} "
             f"({now[2] / (now[0] + now[1]):.2f} of the truth)")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
