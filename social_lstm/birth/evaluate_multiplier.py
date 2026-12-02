"""Select and test crowd-multiplier variants on the lab's recorded episodes.

Uses the lab's own calibration protocol (`calibrate_ppp.py`, `weak_prior_experiment.py`),
so the numbers are comparable with the status report:

  record once      LOO_PREFIX=loorot python3 calibrate_ppp.py record
                   -> results/ppp_calibration/logs.pkl (detections, poses, plans, truth)
  calibration      episodes in the 2nd quarter of each recording (seed 101), replayed under
                   A. no shift:         prior fitted on the 1st quarter
                   B. controlled shift: prior fitted on the 1st quarter with half the
                                        pedestrians removed (it expects ~half the density)
  selection rule   lowest summed negative-binomial NLL over A and B (untracked count near
                   the robot outside the view + collision disks 1..8 steps ahead). Fixed
                   before running; the same rule as the lab's weak-prior experiment.
  test             the seed-61 episodes (2nd half, prior from the 1st half; a real density
                   shift). Nothing is selected on them: the lab's tracker, the lab's
                   weak-prior setting and the selected setting of each family are scored once.

Replaying means the recorded robot path and detections are fed to a fresh tracker, so
only the tracker's beliefs change between variants.

Families (see `spatial_multiplier.py`):
    global    one multiplier for the scene (the lab's), prior strength varied
    channel   global x one factor per direction channel
    kernel    global x a factor that varies over space with sharing distance ell

    python3 -m social_lstm.birth.evaluate_multiplier
"""
from __future__ import annotations

import argparse
import itertools
import os
import pickle
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("LOO_PREFIX", "loorot")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import calibrate_ppp as cal  # noqa: E402  (lab code; needs the repo root as working directory)

Config = Tuple[str, Optional[float], float, float]  # mode, global strength (None = fitted), ell, local strength

GLOBAL_STRENGTHS = [None, 3.0, 1.0, 0.5]
LOCAL_GLOBAL_STRENGTHS = [None, 1.0]
LOCAL_STRENGTHS = [1.0, 3.0, 10.0]
ELLS = [1.0, 2.0, 4.0]
LAB: Config = ("global", None, 0.0, 0.0)
LAB_WEAK: Config = ("global", 1.0, 0.0, 0.0)  # chosen in results/ppp_calibration/weak_prior_summary.txt

_LOGS: Dict[str, list] = {}


def configs() -> List[Config]:
    out: List[Config] = [("global", s, 0.0, 0.0) for s in GLOBAL_STRENGTHS]
    out += [("channel", s, 0.0, ls) for s, ls in itertools.product(LOCAL_GLOBAL_STRENGTHS, LOCAL_STRENGTHS)]
    out += [("kernel", s, ell, ls) for s, ell, ls in itertools.product(LOCAL_GLOBAL_STRENGTHS, ELLS, LOCAL_STRENGTHS)]
    return out


def name(cfg: Config) -> str:
    mode, gs, ell, ls = cfg
    g = "fitted" if gs is None else f"{gs:g}"
    if mode == "global":
        return f"global   strength {g:>6s}"
    if mode == "channel":
        return f"channel  strength {g:>6s}, local {ls:g}"
    return f"kernel   strength {g:>6s}, local {ls:g}, ell {ell:g} m"


def replay_one(rec: dict, prior, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """Replay one recorded episode with the given multiplier variant. Output in the lab's
    format: now = (base mass near the robot outside the view, true count, a, b) per step;
    fc = (k, base mass in the collision disk, a, b, true count) per step and horizon. The
    base masses already include the local factor."""
    from robot_nav.camera import CameraConfig
    from robot_nav.pmb import PMBConfig, channel_mixing, ppp_predict
    from social_lstm.birth.spatial_multiplier import SpatialRateTracker

    mode, gs, ell, ls = cfg
    tr = SpatialRateTracker(prior, CameraConfig(fov_deg=cal.FOV, max_range=cal.RANGE),
                            PMBConfig(prune_pos_std=1.0, rate_prior_strength=gs), mode=mode, ell=ell or 1.0,
                            local_strength=ls or 1.0)
    g, centers, mix = prior.grid, prior.grid.centers, channel_mixing(0.02)
    log, fut = rec["log"], rec["future"]
    now, fc = [], []
    for t, s in enumerate(log):
        tr.step(s["det"], s["x_est"])
        tracked = set(tr.tracks)
        D = tr.scaled_D()
        near_out = (np.linalg.norm(centers - s["x"][:2], axis=-1) <= cal.NEAR) & ~(tr.last_pD > 0)
        cnt = 0
        for pid, q in s["peds"].items():
            if pid not in tracked:
                ix, iy = int((q[0] - g.x0) / g.res), int((q[1] - g.y0) / g.res)
                cnt += 0 <= ix < g.nx and 0 <= iy < g.ny and bool(near_out[ix, iy])
        now.append((float(D.sum(0)[near_out].sum()), cnt, tr.rate_a, tr.rate_b))
        for k in range(1, cal.H + 1):  # the locally scaled intensity moves with its flow
            D = ppp_predict(D, prior, mix)
            c = s["X"][:, k]
            M = float(D.sum(0)[np.linalg.norm(centers - c, axis=-1) <= cal.R_DISK].sum())
            peds_k = log[t + k]["peds"] if t + k < len(log) else fut[t + k - len(log)]
            n = sum(1 for pid, q in peds_k.items() if pid not in tracked and np.linalg.norm(q - c) <= cal.R_DISK)
            fc.append((k, M, tr.rate_a, tr.rate_b, n))
    return np.array(now), np.array(fc)


def _job(job) -> Tuple[int, str, int, np.ndarray, np.ndarray]:
    ci, cfg, cond, ri = job
    rec = _LOGS["test" if cond == "test" else "train"][ri]
    if cond == "B":
        from weak_prior_experiment import thinned_prior
        prior = thinned_prior(rec)
    else:
        prior = cal._prior(rec)
    now, fc = replay_one(rec, prior, cfg)
    return ci, cond, ri, now, fc


def nll_sums(now: np.ndarray, fc: np.ndarray) -> np.ndarray:
    """[sum NLL now, steps, sum NLL forecast, forecasts] for one episode."""
    a = -sum(cal.nb_logpmf(n, M, a_, b_) for M, n, a_, b_ in now)
    b = -sum(cal.nb_logpmf(n, M, a_, b_) for _, M, a_, b_, n in fc)
    return np.array([a, len(now), b, len(fc)])


def summary(res: Dict[int, Tuple[np.ndarray, np.ndarray]]) -> dict:
    now = np.concatenate([v[0] for v in res.values()])
    fc = np.concatenate([v[1] for v in res.values()])
    lam = now[:, 2] / now[:, 3]
    p = 1 - (fc[:, 3] / (fc[:, 3] + fc[:, 1])) ** fc[:, 2]
    y = (fc[:, 4] > 0).astype(float)
    nll_now, nll_fc = cal.score(now, fc)
    return dict(nll=nll_now + nll_fc, ratio_now=float(np.mean(lam * now[:, 0]) / now[:, 1].mean()),
                ratio_fc=float(p.mean() / y.mean()), brier=float(np.mean((p - y) ** 2)), now=now, fc=fc)


def paired_nll(resA, resB, n_boot: int = 2000) -> Tuple[float, float, float]:
    """Summed-NLL difference A - B (per-step means, as in the selection rule) with a 95 %
    interval from resampling episodes."""
    keys = sorted(set(resA) & set(resB))
    SA, SB = (np.array([nll_sums(*r[k]) for k in keys]) for r in (resA, resB))

    def stat(i):
        a, b = SA[i].sum(0), SB[i].sum(0)
        return (a[0] / a[1] + a[2] / a[3]) - (b[0] / b[1] + b[2] / b[3])

    rng = np.random.default_rng(0)
    boot = [stat(rng.integers(0, len(keys), len(keys))) for _ in range(n_boot)]
    return float(stat(np.arange(len(keys)))), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def run(jobs: list, workers: int) -> Dict[Tuple[int, str], Dict[int, tuple]]:
    out: Dict[Tuple[int, str], Dict[int, tuple]] = {}
    with Pool(workers) as pool:
        for i, (ci, cond, ri, now, fc) in enumerate(pool.imap_unordered(_job, jobs, chunksize=4)):
            out.setdefault((ci, cond), {})[ri] = (now, fc)
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(jobs)} replays", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", default="plots/birth/multiplier")
    args = p.parse_args()
    with open(f"{cal.OUT}/logs.pkl", "rb") as f:
        _LOGS.update(pickle.load(f))  # loaded before the pool forks, so workers share it
    os.makedirs(args.out, exist_ok=True)
    cfgs = configs()
    n_train, n_test = len(_LOGS["train"]), len(_LOGS["test"])

    # ---- selection on the calibration episodes ---------------------------------------
    res = run([(ci, cfg, cond, ri) for ci, cfg in enumerate(cfgs) for cond in "AB" for ri in range(n_train)],
              args.workers)
    out = [f"Selection on {n_train} calibration episodes (A: no shift, B: prior expects half the density)",
           f"{'setting':44s} {'A: NLL':>8s} {'now':>5s} {'disk':>5s} {'B: NLL':>8s} {'now':>5s} {'disk':>5s} {'A+B NLL':>8s}"]
    total = {}
    for ci, cfg in enumerate(cfgs):
        A, B = summary(res[(ci, "A")]), summary(res[(ci, "B")])
        total[ci] = A["nll"] + B["nll"]
        out.append(f"{name(cfg):44s} {A['nll']:8.4f} {A['ratio_now']:5.2f} {A['ratio_fc']:5.2f} {B['nll']:8.4f} "
                   f"{B['ratio_now']:5.2f} {B['ratio_fc']:5.2f} {total[ci]:8.4f}")
    best = {m: min((ci for ci, c in enumerate(cfgs) if c[0] == m), key=total.get) for m in ("global", "channel", "kernel")}
    out.append("(now, disk: expected / true ratio near the robot outside the view, and predicted / observed in the collision disk)")
    for m, ci in best.items():
        out.append(f"-> selected {m}: {name(cfgs[ci])}  (A+B NLL {total[ci]:.4f})")

    # ---- test, once ------------------------------------------------------------------
    test_cfgs = {"lab tracker (as in the paper)": LAB, "lab weak prior (strength 1)": LAB_WEAK}
    test_cfgs.update({f"selected {m}": cfgs[ci] for m, ci in best.items()})
    uniq = list(dict.fromkeys(test_cfgs.values()))
    tres = run([(ui, cfg, "test", ri) for ui, cfg in enumerate(uniq) for ri in range(n_test)], args.workers)
    out.append(f"\nTest: {n_test} seed-61 episodes (real density shift; nothing selected on them)")
    base = tres[(uniq.index(LAB), "test")]
    for label, cfg in test_cfgs.items():
        r = tres[(uniq.index(cfg), "test")]
        s = summary(r)
        out.append(cal.report(f"{label}: {name(cfg)}", s["now"], s["fc"]))
        if cfg != LAB:
            d, lo, hi = paired_nll(r, base)
            out.append(f"  summed NLL vs lab tracker: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  (negative = better; 95 % over episodes)")
    txt = "\n".join(out)
    print(txt)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(f"\nSaved {args.out}/summary.txt")


if __name__ == "__main__":
    main()
