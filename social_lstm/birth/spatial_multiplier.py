"""A crowd multiplier that varies over direction or over space, for the lab's PMB tracker.

Background. The tracker's undetected intensity is `lambda * D`, where `D` comes from the
scene prior and `lambda` is ONE number for the whole scene, learned online as

    lambda = a / b,   a += first detections this step,   b += sum over cells of p_D * D

(people found / people the prior expected to find), with both pulled back toward a
prior strength a0 over a memory time tau. This makes the model a Cox process (Poisson
with a random rate) whose random part is a single scale.

This module keeps that global multiplier and adds a LOCAL factor L on top:

    undetected intensity = lambda * L * D

    mode "channel"   L has one value per direction channel (+x, -x, +y, -y, static)
    mode "kernel"    L has one value per grid cell; evidence is shared over space with a
                     Gaussian weight of length `ell` metres

L is estimated the same way as lambda, by a found / expected tally, but (i) relative to
the global multiplier and (ii) with each piece of evidence weighted by how close it is:

    a_L(x) += sum over first detections z of k(x, z)
    b_L(x) += lambda * sum over cells c of k(x, c) * p_D(c) * D(c)
    L(x)    = a_L(x) / b_L(x)

with k(x, y) = exp(-|x - y|^2 / (2 ell^2)) (1 at zero distance), both tallies starting
at and relaxing to `local_strength`. This is a kernel-weighted (local-likelihood) Gamma
estimate. Limits: `local_strength` -> infinity gives L = 1 everywhere, i.e. exactly the
lab's tracker; a larger `ell` shares evidence more widely. For "channel", a first
detection is split over the channels in proportion to the predicted intensity around it
(the same weights the tracker uses for a new track's velocity).

Uncertainty: L is used as a point estimate (a rescaling of D); the Gamma uncertainty of
the global multiplier is kept, so counts stay negative binomial with the tracker's (a, b).

`SpatialRateTracker` subclasses `PMBTracker`; no lab file is modified. The global prior
strength is the lab's own option `PMBConfig.rate_prior_strength`.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage

from robot_nav.pmb import C, PMBConfig, PMBTracker, ScenePrior, channel_mixing, channel_of, ppp_predict

MODES = ("global", "channel", "kernel")


class SpatialRateTracker(PMBTracker):
    """PMB tracker whose crowd multiplier has a local factor (see the module docstring).

    mode            "global" (the lab's tracker), "channel" or "kernel"
    ell             sharing distance in metres (mode "kernel")
    local_strength  prior strength of the local factor (pseudo-counts); large = stay at 1
    """

    def __init__(self, prior: ScenePrior, cam, cfg: PMBConfig = PMBConfig(), mode: str = "global",
                 ell: float = 2.0, local_strength: float = 3.0):
        super().__init__(prior, cam, cfg)
        assert mode in MODES, mode
        assert cfg.relax == 0, "relax > 0 is not supported with a local factor"
        self.mode, self.ell, self.local_strength = mode, float(ell), float(local_strength)
        shape = {"global": (1, 1, 1), "channel": (C, 1, 1), "kernel": (1, self.grid.nx, self.grid.ny)}[mode]
        self.loc_a = np.full(shape, self.local_strength)
        self.loc_b = np.full(shape, self.local_strength)

    # ---------------------------------------------------------------- the local factor
    def local_factor(self) -> np.ndarray:
        """L, broadcastable to (C, nx, ny); all ones for mode "global"."""
        return self.loc_a / self.loc_b

    def _share(self, field: np.ndarray) -> np.ndarray:
        """sum_c k(x, c) field(c) for every cell x, with the Gaussian weight of length ell."""
        s = self.ell / self.grid.res
        return ndimage.gaussian_filter(field, s, mode="constant") * (2.0 * np.pi * s * s)

    def _channel_weights(self, D: np.ndarray, z: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Share of each direction channel in the intensity around a detection at z."""
        d = self.centers - z
        lik = np.exp(-0.5 * np.einsum("xyi,ij,xyj->xy", d, np.linalg.inv(R + 0.25 * np.eye(2)), d))
        w = np.einsum("cxy,xy->c", D, lik)
        return w / w.sum() if w.sum() > 1e-12 else np.full(C, 1.0 / C)

    def _update_local(self, D_pred: np.ndarray, pD: np.ndarray, new: list, frac: float) -> None:
        """Tally first detections `new` = [(z, R), ...] against what lambda * D_pred expected."""
        tau = self.cfg.rate_tau if self.cfg.rate_tau is not None else self.prior.rate_tau
        g, s0, lam = np.exp(-frac / tau), self.local_strength, self.rate_mean
        if self.mode == "channel":
            found = np.zeros(C)
            for z, R in new:
                found += self._channel_weights(D_pred, z, R)
            found = found.reshape(C, 1, 1)
            expected = (pD[None] * D_pred).sum(axis=(1, 2)).reshape(C, 1, 1)
        else:  # kernel
            pts = np.zeros((self.grid.nx, self.grid.ny))
            for z, _ in new:
                ix, iy = int((z[0] - self.grid.x0) / self.grid.res), int((z[1] - self.grid.y0) / self.grid.res)
                if 0 <= ix < self.grid.nx and 0 <= iy < self.grid.ny:
                    pts[ix, iy] += 1.0
            found = self._share(pts)[None] if new else 0.0
            expected = self._share(pD * D_pred.sum(0))[None]
        self.loc_a = g * self.loc_a + (1 - g) * s0 + found
        self.loc_b = g * self.loc_b + (1 - g) * s0 + lam * expected

    # ---------------------------------------------------------------- tracker overrides
    def step(self, detections, x_est, frac: float = 1.0, record: bool = True):
        if self.mode != "global":
            # what the lab's step is about to compute internally: the predicted intensity,
            # the detection probability and which detections are first detections
            mix = self.mix if frac == 1.0 else channel_mixing(self.cfg.channel_switch * frac)
            D_pred = ppp_predict(self.D, self.prior, mix, frac)
            occluders = np.array([z for z, _ in detections.values()]).reshape(-1, 2)
            pD = self.detection_prob(self.centers, x_est, occluders)
            new = [zR for pid, zR in detections.items() if pid not in self.tracks]
        super().step(detections, x_est, frac, record)
        if self.mode != "global":
            self._update_local(D_pred, pD, new, frac)

    def _recycle(self, tr):
        """As the lab's, but the returned mass is also divided by the local factor at the
        track, so that lambda * L * D gains exactly the track's existence mass."""
        ch = int(channel_of(tr.x[2:]))
        S = tr.P[:2, :2] + (0.5 * self.grid.res) ** 2 * np.eye(2)
        d = self.centers - tr.x[:2]
        w = np.exp(-0.5 * np.einsum("xyi,ij,xyj->xy", d, np.linalg.inv(S), d)) * self.prior.walkable
        if w.sum() > 0:
            L = np.broadcast_to(self.local_factor(), self.D.shape)[ch]
            self.D[ch] += tr.r * w / w.sum() / self.rate_mean / np.maximum(L, 1e-6)

    # ---------------------------------------------------------------- readout
    def scaled_D(self) -> np.ndarray:
        """L * D, (C, nx, ny): the base intensity with the local factor applied. Multiply
        by `rate_mean` (or use the negative binomial with rate_a, rate_b) for counts."""
        return self.local_factor() * self.D

    def undetected_density(self) -> np.ndarray:
        return self.rate_mean * self.scaled_D().sum(0)
