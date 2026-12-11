"""Energy-error contrast dE of a machine-learned potential, and the upper end of its rate interval.

    dE      = <dV>_nu - <dV>_basins                                  (an energy, meV)
    ln(k_model / k_ref) = -beta dE                                   (first order)
    second  = [Var_nu(beta dV) - Var_basins(beta dV)] / 2            (second-order term of the upper end)
    upper   = -beta dE + second                                      (ln(k_model / k_ref) <= upper, to second order)

The interval for ln(k_model / k_ref) runs from -beta dE - (sigma_nu^2 + sigma_basins^2)/2 to -beta dE + second.
Only the upper end is free of far-field noise, so an audit from whole-cell energies bounds the rate from above:
an upper end below zero shows that the model runs slow; a negative dE alone does not show that it runs fast.

dV is the energy error of a frame, model minus reference. nu weights the frames of reactive segments by their
committor increments |dq|; each hop (event) carries unit weight. A constant offset in dV cancels from dE.
Energy noise that is distributed alike on paths and in basins, such as the far field of a large cell, also cancels
from dE and from the second-order term. It does not cancel from the spreads sigma_nu and sigma_basins, which are
reported only as a readout of how noisy the frames are: in a supercell they are usually set by the far field.
"""
from dataclasses import dataclass

import numpy as np

KB_EV = 8.617333262e-5  # Boltzmann constant, eV/K


@dataclass
class Audit:
    dE: float            # energy-error contrast, meV
    sd_dE: float         # bootstrap standard error of dE, meV
    ln_k: float          # first-order ln(k_model / k_ref) = -beta*dE
    sd_ln_k: float
    second: float        # second-order term of the upper end, [Var_nu(beta dV) - Var_basins(beta dV)] / 2
    sd_second: float     # its bootstrap standard error
    upper: float         # upper end of ln(k_model / k_ref), -beta*dE + second
    sd_upper: float      # its bootstrap standard error (same resamples as dE and second)
    sigma_nu: float      # spread of beta*dV over the path frames (readout, not a test)
    sigma_basins: float  # spread of beta*dV over the basin frames (readout, not a test)
    T: float
    n_path: int
    n_hops: int
    n_basin: int

    @property
    def slow(self) -> bool:
        """True when the upper end lies below zero by more than two bootstrap standard errors: the model runs slow."""
        return self.upper + 2 * self.sd_upper < 0

    def __str__(self) -> str:
        out = [
            f"dE       = {self.dE:+7.1f} ± {self.sd_dE:.1f} meV   "
            f"(T = {self.T:g} K; {self.n_path} path frames in {self.n_hops} hops, {self.n_basin} basin frames)",
            f"ln(k_model/k_ref) ≈ {self.ln_k:+.2f} ± {self.sd_ln_k:.2f}   "
            f"(rate ratio ≈ {np.exp(self.ln_k):.2f}, first order)",
            f"upper end         ≤ {self.upper:+.2f} ± {self.sd_upper:.2f}   "
            f"(second-order term {self.second:+.2f} ± {self.sd_second:.2f})",
            f"spread of beta dV: {self.sigma_nu:.2f} on paths, {self.sigma_basins:.2f} in basins",
            "verdict: slower than the reference (upper end below zero)" if self.slow else
            "verdict: not established (the upper end does not exclude a rate as fast as the reference)",
        ]
        return "\n".join(out)


def _wvar(x, w):
    m = np.sum(w * x) / w.sum()
    return np.sum(w * (x - m) ** 2) / w.sum()


def audit(dV_path, dV_basin, T, weights=None, hops=None, n_boot=2000, seed=0) -> Audit:
    """Energy-error contrast of a potential from single-point energies.

    dV_path  : energy errors (model - reference, eV) of frames on reactive segments
    dV_basin : energy errors (eV) of frames in the stable states
    T        : temperature, K
    weights  : committor increment |dq| of each path frame (default: equal weights)
    hops     : label of the hop or event each path frame belongs to; each hop gets unit weight and the bootstrap
               resamples whole hops (default: every frame is its own unit, weighted by `weights`)
    """
    x = np.asarray(dV_path, float).ravel()
    xb = np.asarray(dV_basin, float).ravel()
    if x.size == 0 or xb.size == 0:
        raise ValueError("need at least one path frame and one basin frame")
    w = np.ones_like(x) if weights is None else np.abs(np.asarray(weights, float).ravel())
    if w.shape != x.shape:
        raise ValueError("weights must have one entry per path frame")
    beta = 1.0 / (KB_EV * T)

    if hops is None:                                   # unit = frame, frame weight = |dq|
        inv = np.arange(x.size)
        nu = w / w.sum()
    else:                                              # unit = hop with weight 1, frames by |dq| inside the hop
        _, inv = np.unique(np.asarray(hops).ravel(), return_inverse=True)
        if inv.shape != x.shape:
            raise ValueError("hops must have one entry per path frame")
        nu = w / np.bincount(inv, w)[inv]
        nu = nu / nu.sum()
    n_units = int(inv.max()) + 1
    members = [np.flatnonzero(inv == u) for u in range(n_units)]

    def stats(units, basins):
        idx = np.concatenate([members[u] for u in units])
        xp, wp, xbb = x[idx], nu[idx], xb[basins]
        d = np.sum(wp * xp) / wp.sum() - xbb.mean()
        s2 = 0.5 * beta ** 2 * (_wvar(xp, wp) - xbb.var())
        return d, s2

    dE, second = stats(np.arange(n_units), np.arange(xb.size))
    sigma_nu = beta * np.sqrt(_wvar(x, nu))
    sigma_b = beta * xb.std()

    rng = np.random.default_rng(seed)
    bd, bs = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        bd[i], bs[i] = stats(rng.integers(0, n_units, n_units), rng.integers(0, xb.size, xb.size))
    sd, sd2, sdu = bd.std(), bs.std(), (bs - beta * bd).std()

    return Audit(dE=1e3 * dE, sd_dE=1e3 * sd, ln_k=float(-beta * dE), sd_ln_k=float(beta * sd),
                 second=float(second), sd_second=float(sd2), upper=float(second - beta * dE), sd_upper=float(sdu),
                 sigma_nu=float(sigma_nu), sigma_basins=float(sigma_b),
                 T=float(T), n_path=x.size, n_hops=n_units, n_basin=xb.size)
