"""Upper bound: how much would navigation improve if the undetected-pedestrian prior
had no crowd-density shift?

The lab's protocol fits the scene prior on the first half of each recording and runs
the episodes in the second half, which is 1.1 to 2.3 times denser. This script runs
the lab's navigation evaluation (`evaluate_nav.py`, final setup, Risk-Aware Gaze
planner `supermpc-active`, seed 61) with the prior replaced by privileged versions:

    lab          the lab's prior (first half). Reference; should match results/final61.
    weak         the lab's prior with the weak multiplier prior (rate_prior_strength = 1),
                 the best realistic setting found so far. Not privileged.
    scaled       ORACLE: the lab's prior with occupancy and births multiplied by the true
                 density ratio (second half / first half). Fixes the level only.
    second-half  ORACLE: the prior fitted on the second half itself, i.e. on the very
                 frames the episodes replay. Fixes the level and the spatial pattern.

    oracle-handover  ORACLE: the lab's prior, but a dropped track whose pedestrian is
                 still in the scene is returned to the undetected intensity at the true
                 position, in the true direction channel, with weight 1; nothing is
                 returned for a pedestrian who really left (see `diagnose_handover.py`).
                 Bounds what a better Bernoulli-to-Poisson handover could give.
    weak+oracle-handover  ORACLE: the two above together, i.e. what a better handover
                 could add on top of the weak multiplier prior.

The oracles use information a deployed robot would not have. They are not
methods; they bound what a better prior could give with the same camera and planner.
No lab file is modified: `robot_nav.pmb.fit_scene_prior` is wrapped before the worker
processes start.

    python3 -m social_lstm.birth.nav_upper_bound --prior lab          # ~10-15 min each
    python3 -m social_lstm.birth.nav_upper_bound --analyze
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

os.environ.setdefault("LOO_PREFIX", "loorot")
os.environ.setdefault("OMP_NUM_THREADS", "1")

PRIORS = ("lab", "weak", "scaled", "second-half", "oracle-handover", "weak+oracle-handover")
OUT = "plots/birth/nav_upper_bound"


def density_ratio(path: str, first: float, split: float, last: float) -> float:
    """Pedestrians per annotated frame, second half / first half."""
    f = np.loadtxt(path)[:, 0]
    step = np.median(np.diff(np.unique(f)))
    a = np.sum(f < split) / ((split - first) / step)
    b = np.sum(f >= split) / ((last - split) / step + 1)
    return float(b / a)


def install_prior(kind: str) -> None:
    """Wrap robot_nav.pmb.fit_scene_prior so the lab's code builds the requested prior."""
    import robot_nav.pmb as pmb
    from evaluate_nav import SCENES, scene_frames

    orig = pmb.fit_scene_prior
    by_path = {s["path"]: name for name, s in SCENES.items()}

    def fit(path, frame_range=None, **kw):
        if kind in ("lab", "weak", "oracle-handover", "weak+oracle-handover") or frame_range is None:
            return orig(path, frame_range=frame_range, **kw)
        first, step, last, split = scene_frames(by_path[path])
        if kind == "second-half":
            return orig(path, frame_range=(split, last + step), **kw)
        prior = orig(path, frame_range=frame_range, **kw)  # "scaled"
        r = density_ratio(path, first, split, last)
        prior.occupancy, prior.birth = prior.occupancy * r, prior.birth * r
        return prior

    pmb.fit_scene_prior = fit


def install_oracle_handover() -> None:
    """Give the tracker a privileged handover without modifying the lab's files.

    `run_nav.observe` is wrapped to remember the true pedestrian positions it is called
    with (it is called right before every tracker step), and `PMBTracker._recycle` is
    replaced by a version that uses them."""
    import run_nav
    from robot_nav.pmb import PMBTracker, channel_of

    truth = {"cur": {}, "prev": {}, "frac": 1.0}
    orig_observe, orig_init, orig_step = run_nav.observe, PMBTracker.__init__, PMBTracker.step

    def observe(x_true, x_est, pose_cov, peds, cfg, rng):
        truth["prev"], truth["cur"] = truth["cur"], {k: np.array(v, dtype=float) for k, v in peds.items()}
        return orig_observe(x_true, x_est, pose_cov, peds, cfg, rng)

    def init(self, *a, **kw):  # new episode: forget the previous one's pedestrians
        truth["cur"], truth["prev"] = {}, {}
        orig_init(self, *a, **kw)

    def step(self, detections, x_est, frac: float = 1.0, record: bool = True):
        truth["frac"] = frac
        return orig_step(self, detections, x_est, frac=frac, record=record)

    def recycle(self, tr) -> None:
        pid = next(p for p, v in self.tracks.items() if v is tr)
        q = truth["cur"].get(pid)
        if q is None:  # really gone: nothing to hand back
            return
        g = self.grid
        c = (int((q[0] - g.x0) / g.res), int((q[1] - g.y0) / g.res))
        if not (0 <= c[0] < g.nx and 0 <= c[1] < g.ny):
            return
        prev = truth["prev"].get(pid)
        vel = (q - prev) / truth["frac"] if prev is not None else tr.x[2:]  # m per frame
        self.D[int(channel_of(vel))][c] += 1.0 / self.rate_mean

    run_nav.observe, PMBTracker.__init__, PMBTracker.step, PMBTracker._recycle = observe, init, step, recycle


def run(kind: str, episodes: int, workers: int) -> None:
    import evaluate_nav as ev

    os.makedirs(OUT, exist_ok=True)
    pmb_set = ["prune_pos_std=1.0"] + (["rate_prior_strength=1.0"] if kind.startswith("weak") else [])
    sys.argv = ["evaluate_nav.py", "--protocol", "clean", "--episodes", str(episodes), "--workers", str(workers),
                "--fov", "60", "--range", "4", "--delta-unseen", "0.02", "--scenes", "zara01", "zara02", "eth", "hotel",
                "--seed", "61", "--pmb-set", *pmb_set, "--set", "unseen_joint=False", "--stop-on-collision",
                "--planners", "supermpc-active", "--out", f"{OUT}/{kind}.csv"]  # the lab's final command
    args = ev.parse_args()
    install_prior(kind)
    if kind.endswith("oracle-handover"):
        install_oracle_handover()
    ev.run_all(args)


def load(path: str) -> dict:
    with open(path, newline="") as f:
        return {(r["scene"], int(r["episode"])): r for r in csv.DictReader(f) if r["planner"] == "supermpc-active"}


def analyze() -> None:
    from scipy.stats import binomtest

    runs = {k: load(f"{OUT}/{k}.csv") for k in PRIORS if os.path.exists(f"{OUT}/{k}.csv")}
    ref_path = "results/final61/main_stop.csv"
    lines = []
    if "lab" in runs and os.path.exists(ref_path):
        ref = load(ref_path)
        keys = sorted(set(ref) & set(runs["lab"]))
        same = np.mean([ref[k]["success_nospawn"] == runs["lab"][k]["success_nospawn"] for k in keys])
        lines.append(f"check: our 'lab' run vs the lab's results/final61/main_stop.csv on {len(keys)} episodes: "
                     f"same outcome in {same:.1%}; success {np.mean([int(runs['lab'][k]['success_nospawn']) for k in keys]):.3f} "
                     f"vs {np.mean([int(ref[k]['success_nospawn']) for k in keys]):.3f}\n")
    keys = sorted(set.intersection(*(set(r) for r in runs.values())))
    lines.append(f"{len(keys)} paired episodes, planner supermpc-active (Risk-Aware Gaze), seed 61")
    lines.append(f"{'prior':<20s} {'success':>8s} {'coll. undetected':>17s} {'coll. detected':>15s} {'timeout':>8s}   vs lab (won:lost, exact McNemar p)")
    for kind, r in runs.items():
        s = np.array([int(r[k]["success_nospawn"]) for k in keys])
        fc = [r[k]["first_coll"] for k in keys]
        und, det = fc.count("untracked"), fc.count("tracked")
        line = f"{kind:<20s} {s.mean():8.3f} {und:10d} {und / len(keys):6.3f} {det:8d} {det / len(keys):6.3f} {len(keys) - s.sum() - und - det:8d}"
        if kind != "lab" and "lab" in runs:
            b = np.array([int(runs["lab"][k]["success_nospawn"]) for k in keys])
            won, lost = int(np.sum((s == 1) & (b == 0))), int(np.sum((s == 0) & (b == 1)))
            p = binomtest(won, won + lost, 0.5).pvalue if won + lost else 1.0
            line += f"   {won}:{lost}  p = {p:.4f}  ({(s.mean() - b.mean()) * 100:+.1f} points)"
        lines.append(line)
    for sc in ("zara01", "zara02", "eth", "hotel"):
        ks = [k for k in keys if k[0] == sc]
        lines.append(f"  {sc:<8s} " + "  ".join(f"{kind} {np.mean([int(r[k]['success_nospawn']) for k in ks]):.3f}" for kind, r in runs.items()))
    lines.append("\nsuccess = reached the goal without a collision with a non-spawn pedestrian (the lab's primary metric)."
                 "\nscaled, second-half and oracle-handover are oracles (privileged information), not methods.")
    txt = "\n".join(lines)
    print(txt)
    with open(f"{OUT}/summary.txt", "w") as f:
        f.write(txt + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prior", choices=PRIORS)
    p.add_argument("--episodes", type=int, default=450, help="episodes per scene (lab's final runs: 450)")
    p.add_argument("--workers", type=int, default=13)
    p.add_argument("--analyze", action="store_true")
    args = p.parse_args()
    if args.prior:
        run(args.prior, args.episodes, args.workers)
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
