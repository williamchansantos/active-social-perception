"""Figures for the undetected-pedestrian experiments (the tables in README.md, drawn).

    fig1_belief_by_variant.png     expected / true untracked pedestrians near the robot, by tracker variant
    fig2_calibration_by_risk.png   observed / predicted collision-disk frequency by predicted-risk bin and prior
    fig3_missed_pedestrians.png    who the unpredicted pedestrians are
    fig4_navigation_upper_bound.png navigation success with the fitted prior and the two oracle priors

Figures 1-3 use the numbers printed by `check_tracker_accuracy.py`, `evaluate_multiplier.py`
and `diagnose_missed.py` (240 seed-61 test episodes); the constants below are copied from
their summary files under plots/birth/. Figure 4 is computed from the per-episode files
written by `nav_upper_bound.py`.

    python3 -m social_lstm.birth.make_summary_figures
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, NEUTRAL = "#2a78d6", "#eb6834", "#1baf7a", "#b8b7b2"

# ---- copied from the summary files ---------------------------------------------------
# expected / true untracked pedestrians within 4 m of the robot, outside the view
BELIEF = [  # (label, ratio, group)
    ("Lab tracker", 0.66, "ref"),
    ("KDE birth map", 0.65, "ours"),
    ("Weak multiplier prior (lab's option)", 0.73, "ref"),
    ("Weak prior + factor per direction", 0.74, "ours"),
    ("Weak prior + factor over space", 0.74, "ours"),
]
# observed frequency / predicted probability of an untracked pedestrian in the collision disk
RISK_BINS = ["0-1 %", "1-2 %", "2-5 %", "5-10 %", "above 10 %"]
CALIB = {"Fitted on first half (lab)": [3.60, 1.96, 1.64, 1.16, 0.93],
         "Oracle: scaled to true density": [2.72, 1.86, 1.27, 1.03, 0.83],
         "Oracle: fitted on test half": [0.82, 1.34, 1.29, 1.33, 0.98]}
# share of missed events by the pedestrian's state when the forecast was made (%)
MISSED = [  # (label, all horizons, 1-3 steps ahead)
    ("Never in view,\nwhere the prior expects people", 46, 25),
    ("Detected earlier,\ntrack dropped", 17, 28),
    ("Never in view, in an area\nthe camera had cleared", 16, 29),
    ("Entered the scene\nafter the forecast", 11, 3),
    ("Had been in view,\nnot detected", 8, 14),
    ("Never in view,\nrarely-used place", 1, 0),
]
NAV = [("lab", "Fitted on first half (lab)", "real"), ("weak", "Fitted, weak multiplier prior", "real"),
       ("scaled", "Oracle: scaled to true density", "oracle"), ("second-half", "Oracle: fitted on test half", "oracle")]


def style(ax, grid_axis="x"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0, labelsize=10)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def titled(fig, title, subtitle):
    fig.patch.set_facecolor(SURFACE)
    fig.text(0.02, 0.965, title, fontsize=13.5, fontweight="bold", color=TEXT, va="top")
    fig.text(0.02, 0.905, subtitle, fontsize=10, color=TEXT2, va="top")


def fig1(out):
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    titled(fig, "Neither a better birth map nor a local multiplier moves the belief",
           "Expected / true number of untracked pedestrians within 4 m of the robot, outside the view. 240 test episodes.")
    labels, vals, groups = zip(*BELIEF)
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, height=0.5, color=[NEUTRAL if g == "ref" else BLUE for g in groups], edgecolor=SURFACE, linewidth=2)
    ax.axvline(1.0, color=TEXT2, linewidth=1)
    ax.text(1.012, len(vals) - 0.55, "unbiased", ha="left", va="center", fontsize=9, color=TEXT2)
    for yi, v in zip(y, vals):
        ax.text(v + 0.012, yi, f"{v:.2f}", va="center", fontsize=10, color=TEXT)
    ax.set_yticks(y, labels, color=TEXT)
    ax.set_xlim(0, 1.13)
    ax.set_ylim(-0.6, len(vals) - 0.3)
    ax.set_xlabel("expected / true", color=TEXT2, fontsize=10)
    style(ax)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=NEUTRAL), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
              labels=["lab's settings", "our variants"], loc="lower left", bbox_to_anchor=(0.0, -0.36), ncol=2, frameon=False,
              fontsize=9.5, labelcolor=TEXT2)
    fig.subplots_adjust(left=0.36, right=0.97, top=0.80, bottom=0.24)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def fig2(out):
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    titled(fig, "Calibrated at high predicted risk, too low at low predicted risk",
           "Observed frequency / predicted probability of an untracked pedestrian in the collision disk, 1-8 steps ahead.")
    x = np.arange(len(RISK_BINS))
    w = 0.25
    for i, ((name, vals), col) in enumerate(zip(CALIB.items(), (BLUE, ORANGE, AQUA))):
        xs = x + (i - 1) * w
        ax.bar(xs, vals, width=w, color=col, edgecolor=SURFACE, linewidth=2, label=name)
        if i in (0, 2):  # label the lab prior and the best oracle; the middle series reads off the axis
            for xi, v in zip(xs, vals):
                ax.text(xi, v + 0.06, f"{v:.1f}", ha="center", fontsize=9, color=TEXT)
    ax.axhline(1.0, color=TEXT2, linewidth=1)
    ax.text(len(RISK_BINS) - 0.52, 1.04, "calibrated", ha="left", va="bottom", fontsize=9, color=TEXT2)
    ax.set_xlim(-0.6, len(RISK_BINS) - 0.05)
    ax.set_xticks(x, RISK_BINS, color=TEXT)
    ax.set_xlabel("probability the tracker predicted", color=TEXT2, fontsize=10)
    ax.set_ylabel("observed / predicted", color=TEXT2, fontsize=10)
    ax.set_ylim(0, 4.1)
    style(ax, "y")
    ax.legend(loc="upper right", frameon=False, fontsize=9.5, labelcolor=TEXT2, title="scene prior", title_fontsize=9.5)
    ax.get_legend().get_title().set_color(TEXT2)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.82, bottom=0.13)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def fig3(out):
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    titled(fig, "Near-term misses: mostly dropped tracks and cleared areas",
           "Untracked pedestrians that turned up in a planned collision disk, by their state when the forecast was made (lab prior).")
    labels, allh, near = zip(*MISSED)
    y = np.arange(len(labels))[::-1].astype(float)
    h = 0.34
    ax.barh(y + h / 2, allh, height=h, color=BLUE, edgecolor=SURFACE, linewidth=2, label="all horizons (1-8 steps)")
    ax.barh(y - h / 2, near, height=h, color=ORANGE, edgecolor=SURFACE, linewidth=2, label="1-3 steps ahead")
    for yi, a, n in zip(y, allh, near):
        ax.text(a + 0.7, yi + h / 2, f"{a} %", va="center", fontsize=9.5, color=TEXT)
        ax.text(n + 0.7, yi - h / 2, f"{n} %", va="center", fontsize=9.5, color=TEXT)
    ax.set_yticks(y, labels, color=TEXT)
    ax.set_xlim(0, 54)
    ax.set_xlabel("share of missed events (%)", color=TEXT2, fontsize=10)
    style(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=TEXT2)
    fig.subplots_adjust(left=0.33, right=0.97, top=0.84, bottom=0.11)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - half, c + half


def fig4(out, nav_dir):
    runs = {}
    for key, _, _ in NAV:
        with open(os.path.join(nav_dir, f"{key}.csv"), newline="") as f:
            runs[key] = {(r["scene"], int(r["episode"])): r for r in csv.DictReader(f)}
    keys = sorted(set.intersection(*(set(r) for r in runs.values())))
    base = np.array([int(runs["lab"][k]["success_nospawn"]) for k in keys])
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    titled(fig, "Crowd level alone: no navigation gain. Crowd pattern: about 4 points",
           f"Success rate with 95 % interval, Risk-Aware Gaze planner, {len(keys)} paired episodes. Only the scene prior differs.")
    y = np.arange(len(NAV))[::-1]
    for yi, (key, label, kind) in zip(y, NAV):
        s = np.array([int(runs[key][k]["success_nospawn"]) for k in keys])
        lo, hi = wilson(int(s.sum()), len(s))
        col = BLUE if kind == "real" else ORANGE
        ax.plot([lo, hi], [yi, yi], color=col, linewidth=2, solid_capstyle="round")
        ax.plot(s.mean(), yi, "o", color=col, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
        und = sum(runs[key][k]["first_coll"] == "untracked" for k in keys)
        note = f"{s.mean():.3f}"
        if key != "lab":
            note += f"   ({(s.mean() - base.mean()) * 100:+.1f} points)"
        ax.text(hi + 0.004, yi, note, va="center", fontsize=10, color=TEXT)
        ax.text(0.7785, yi, f"{und}", va="center", ha="right", fontsize=10, color=TEXT)
    ax.text(0.7785, len(NAV) - 0.45, "collisions with\nundetected", ha="right", va="bottom", fontsize=9, color=TEXT2)
    ax.axvline(base.mean(), color=TEXT2, linewidth=1)
    ax.set_yticks(y, [n[1] for n in NAV], color=TEXT)
    ax.set_xlim(0.59, 0.78)
    ax.set_ylim(-0.6, len(NAV) - 0.1)
    ax.set_xlabel("success rate (goal reached without a non-spawn collision)", color=TEXT2, fontsize=10)
    style(ax)
    ax.legend(handles=[plt.Line2D([], [], marker="o", color=BLUE, markersize=8, linewidth=2),
                       plt.Line2D([], [], marker="o", color=ORANGE, markersize=8, linewidth=2)],
              labels=["available to a real robot", "oracle (privileged information)"], loc="lower left",
              bbox_to_anchor=(0.0, -0.36), ncol=2, frameon=False, fontsize=9.5, labelcolor=TEXT2)
    fig.subplots_adjust(left=0.31, right=0.97, top=0.78, bottom=0.24)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="plots/birth/summary")
    p.add_argument("--nav-dir", default="plots/birth/nav_upper_bound")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fig1(os.path.join(args.out, "fig1_belief_by_variant.png"))
    fig2(os.path.join(args.out, "fig2_calibration_by_risk.png"))
    fig3(os.path.join(args.out, "fig3_missed_pedestrians.png"))
    fig4(os.path.join(args.out, "fig4_navigation_upper_bound.png"), args.nav_dir)
    print(f"Saved 4 figures to {args.out}/")


if __name__ == "__main__":
    main()
