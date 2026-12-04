"""What happens when the tracker drops a track? (the "handover" from Bernoulli to Poisson)

The lab tracker (`robot_nav/pmb.py`) deletes a track in two cases and returns its
existence probability r to the undetected intensity D as a Gaussian blob (`_recycle`):

    low r     r fell below `r_prune` (0.05): the filter believes the pedestrian left
    diffuse   the position standard deviation grew above `prune_pos_std` (1.0 m in the
              lab's evaluation): the filter no longer knows where the pedestrian is

This script replays the lab tracker on the recorded seed-61 test episodes
(results/ppp_calibration/logs.pkl, see `evaluate_multiplier.py`), intercepts every
drop and compares it with the ground truth:

1. Was the pedestrian really gone, or still in the scene (a "wrong drop")?
2. For wrong drops: how much weight r was handed back, how far the true position was
   from the track's estimate, and whether the track or the pedestrian was inside the
   camera view at that moment.
3. After a wrong drop: how much undetected mass (multiplier x D) the model keeps
   within 0.6 m and 1.5 m of the pedestrian's true position, 0 to 10 frames later.
   A perfect handover would keep about one pedestrian's worth of mass nearby.

4. Ceiling: the same replay with a privileged ("oracle") handover that puts a wrongly
   dropped pedestrian back at the true position, in the true direction channel, with
   weight 1, and returns nothing for a pedestrian who really left. No real handover
   can do better, so the change in the collision-disk forecast is an upper bound on
   what improving the handover can gain.

Nothing is changed in the tracker; this is a measurement only.

    python3 -m social_lstm.birth.diagnose_handover
"""
from __future__ import annotations

import argparse
import os
import pickle
from multiprocessing import Pool
from typing import Dict, List

import numpy as np

os.environ.setdefault("LOO_PREFIX", "loorot")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import calibrate_ppp as cal  # noqa: E402

LAGS = (0, 1, 2, 5, 10)  # frames after the drop at which the nearby mass is measured
RADII = (0.6, 1.5)  # m
_LOGS: Dict[str, list] = {}


def replay(ri: int) -> List[dict]:
    """Replay one test episode with the lab tracker; return one record per dropped track."""
    from robot_nav.camera import CameraConfig
    from robot_nav.pmb import PMBConfig, PMBTracker
    from social_lstm.birth.diagnose_missed import get_prior

    rec = _LOGS["test"][ri]
    log = rec["log"]
    prior = get_prior(rec["scene"], "lab")
    cfg = PMBConfig(prune_pos_std=1.0)
    tr = PMBTracker(prior, CameraConfig(fov_deg=cal.FOV, max_range=cal.RANGE), cfg)
    g, centers = prior.grid, prior.grid.centers

    def cell(q):
        return int((q[0] - g.x0) / g.res), int((q[1] - g.y0) / g.res)

    def inside(c):
        return 0 <= c[0] < g.nx and 0 <= c[1] < g.ny

    dropped_now: list = []
    original = tr._recycle

    def hook(track):
        pid = next(p for p, v in tr.tracks.items() if v is track)
        std = float(np.sqrt(np.trace(track.P[:2, :2]) / 2))
        dropped_now.append(dict(pid=pid, r=float(track.r), std=std, unseen=int(track.unseen),
                                mean=track.x[:2].copy(), reason="low r" if track.r < cfg.r_prune else "diffuse"))
        original(track)

    tr._recycle = hook
    events, open_events = [], []
    for t, s in enumerate(log):
        dropped_now.clear()
        tr.step(s["det"], s["x_est"])
        dens = tr.undetected_density()
        for e in dropped_now:
            e = dict(e, t=t, scene=rec["scene"], present=e["pid"] in s["peds"], mass={}, redetected=False)
            if e["present"]:
                q = s["peds"][e["pid"]]
                e["err"] = float(np.linalg.norm(q - e["mean"]))
                c, cm = cell(q), cell(e["mean"])
                e["truth_in_view"] = bool(inside(c) and tr.last_pD[c] > 0)
                e["mean_in_view"] = bool(inside(cm) and tr.last_pD[cm] > 0)
                open_events.append(e)
            events.append(e)
        for e in list(open_events):
            pid, lag = e["pid"], t - e["t"]
            if pid in tr.tracks:  # found again: the handover is over
                e["redetected"] = True
                open_events.remove(e)
            elif pid not in s["peds"] or lag > max(LAGS):
                open_events.remove(e)
            elif lag in LAGS:
                d = np.linalg.norm(centers - s["peds"][pid], axis=-1)
                e["mass"][lag] = tuple(float(dens[d <= rad].sum()) for rad in RADII)
    for e in events:
        e.pop("mean")
    return events


def forecast(job) -> np.ndarray:
    """Collision-disk forecasts of one test episode: rows (k, predicted probability, hit).

    job = (episode index, oracle). With oracle=True a dropped pedestrian who is still in
    the scene is returned to the intensity at the true position with weight 1."""
    from robot_nav.camera import CameraConfig
    from robot_nav.pmb import PMBConfig, PMBTracker, channel_mixing, channel_of, ppp_predict
    from social_lstm.birth.diagnose_missed import get_prior

    ri, oracle = job
    rec = _LOGS["test"][ri]
    log, fut = rec["log"], rec["future"]
    prior = get_prior(rec["scene"], "lab")
    tr = PMBTracker(prior, CameraConfig(fov_deg=cal.FOV, max_range=cal.RANGE), PMBConfig(prune_pos_std=1.0))
    g, centers, mix = prior.grid, prior.grid.centers, channel_mixing(0.02)
    cur = {"t": 0}

    def oracle_recycle(track):
        t = cur["t"]
        pid = next(p for p, v in tr.tracks.items() if v is track)
        q = log[t]["peds"].get(pid)
        if q is None:  # really gone: nothing to hand back
            return
        c = (int((q[0] - g.x0) / g.res), int((q[1] - g.y0) / g.res))
        if not (0 <= c[0] < g.nx and 0 <= c[1] < g.ny):
            return
        prev = log[t - 1]["peds"].get(pid) if t > 0 else None
        vel = q - prev if prev is not None else track.x[2:]
        tr.D[int(channel_of(vel))][c] += 1.0 / tr.rate_mean

    if oracle:
        tr._recycle = oracle_recycle
    rows = []
    for t, s in enumerate(log):
        cur["t"] = t
        tr.step(s["det"], s["x_est"])
        tracked = set(tr.tracks)
        D = tr.D.copy()
        for k in range(1, cal.H + 1):
            D = ppp_predict(D, prior, mix)
            c_r = s["X"][:, k]
            M = float(D.sum(0)[np.linalg.norm(centers - c_r, axis=-1) <= cal.R_DISK].sum())
            p = 1 - (tr.rate_b / (tr.rate_b + M)) ** tr.rate_a
            peds_k = log[t + k]["peds"] if t + k < len(log) else fut[t + k - len(log)]
            hit = any(pid not in tracked and np.linalg.norm(q - c_r) <= cal.R_DISK for pid, q in peds_k.items())
            rows.append((k, p, float(hit)))
    return np.array(rows)


def logloss(a: np.ndarray) -> np.ndarray:
    """Per-forecast Bernoulli negative log-likelihood of rows (k, p, hit)."""
    p = np.clip(a[:, 1], 1e-9, 1 - 1e-9)
    return -(a[:, 2] * np.log(p) + (1 - a[:, 2]) * np.log(1 - p))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default="plots/birth/diagnose_handover")
    args = ap.parse_args()

    with open(f"{cal.OUT}/logs.pkl", "rb") as f:
        _LOGS.update(pickle.load(f))
    n = len(_LOGS["test"])
    with Pool(args.workers) as pool:
        events = [e for ev in pool.map(replay, range(n)) for e in ev]

    lines = [f"{n} test episodes, {len(events)} dropped tracks", ""]
    lines.append(f"{'reason':10s} {'drops':>6s} {'still present':>14s} {'median r':>9s} {'median frames unseen':>21s}")
    for reason in ("low r", "diffuse"):
        ev = [e for e in events if e["reason"] == reason]
        if not ev:
            continue
        wrong = [e for e in ev if e["present"]]
        lines.append(f"{reason:10s} {len(ev):6d} {len(wrong):6d} ({len(wrong) / len(ev):4.0%}) "
                     f"{np.median([e['r'] for e in ev]):9.3f} {np.median([e['unseen'] for e in ev]):21.0f}")

    lines += ["", "Wrong drops (pedestrian still in the scene), by reason:"]
    for reason in ("low r", "diffuse"):
        wrong = [e for e in events if e["reason"] == reason and e["present"]]
        if not wrong:
            continue
        lines += ["", f"  {reason}: {len(wrong)} wrong drops",
                  f"    weight handed back (r):          median {np.median([e['r'] for e in wrong]):.3f}, "
                  f"mean {np.mean([e['r'] for e in wrong]):.3f}",
                  f"    true position vs track estimate: median {np.median([e['err'] for e in wrong]):.2f} m",
                  f"    track's position std at drop:    median {np.median([e['std'] for e in wrong]):.2f} m",
                  f"    track estimate inside the view:  {np.mean([e['mean_in_view'] for e in wrong]):.0%}",
                  f"    pedestrian inside the view:      {np.mean([e['truth_in_view'] for e in wrong]):.0%}",
                  f"    detected again within 10 frames: {np.mean([e['redetected'] for e in wrong]):.0%}",
                  "    model mass near the true position (expected pedestrians):",
                  f"      {'frames after drop':>18s} {'within 0.6 m':>13s} {'within 1.5 m':>13s} {'cases':>6s}"]
        for lag in LAGS:
            m = np.array([e["mass"][lag] for e in wrong if lag in e["mass"]])
            if len(m):
                lines.append(f"      {lag:18d} {m[:, 0].mean():13.3f} {m[:, 1].mean():13.3f} {len(m):6d}")

    with Pool(args.workers) as pool:
        lab = pool.map(forecast, [(i, False) for i in range(n)])
        ora = pool.map(forecast, [(i, True) for i in range(n)])
    lines += ["", "Ceiling: collision-disk forecast with the lab handover vs the oracle handover",
              f"  {'steps ahead':12s} {'observed':>9s} {'lab pred':>9s} {'oracle pred':>12s} "
              f"{'lab pred/obs':>13s} {'oracle pred/obs':>16s}"]
    for name, lo, hi in (("1-3", 1, 3), ("4-8", 4, 8), ("all", 1, 8)):
        a = np.concatenate([x[(x[:, 0] >= lo) & (x[:, 0] <= hi)] for x in lab])
        b = np.concatenate([x[(x[:, 0] >= lo) & (x[:, 0] <= hi)] for x in ora])
        obs = a[:, 2].mean()
        lines.append(f"  {name:12s} {obs:9.4f} {a[:, 1].mean():9.4f} {b[:, 1].mean():12.4f} "
                     f"{a[:, 1].mean() / obs:13.2f} {b[:, 1].mean() / obs:16.2f}")
    per_ep = np.array([[logloss(x).sum(), logloss(y).sum(), len(x)] for x, y in zip(lab, ora)])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, (2000, n))
    boot = (per_ep[idx, 1].sum(1) - per_ep[idx, 0].sum(1)) / per_ep[idx, 2].sum(1)
    diff = (per_ep[:, 1].sum() - per_ep[:, 0].sum()) / per_ep[:, 2].sum()
    lines.append(f"  log loss per forecast: lab {per_ep[:, 0].sum() / per_ep[:, 2].sum():.4f}, "
                 f"oracle {per_ep[:, 1].sum() / per_ep[:, 2].sum():.4f}, difference {diff:+.4f} "
                 f"[{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}] (negative = oracle better)")

    text = "\n".join(lines)
    print(text)
    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/summary.txt", "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
