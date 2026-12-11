"""Energy-error contrast dE and path spread sigma_nu of a machine-learned potential.

    dE       = <dV>_nu - <dV>_basins                  (an energy, meV)
    sigma_nu = sqrt(Var_nu(beta dV))                  (dimensionless)
    ln(k_model / k_ref) = -beta dE  to first order

dV is the energy error of a frame, model minus reference. nu weights the frames of reactive segments by their
committor increments |dq|; each hop (event) carries unit weight. A constant offset in dV cancels.
"""
from dataclasses import dataclass

import numpy as np

KB_EV = 8.617333262e-5  # Boltzmann constant, eV/K


@dataclass
class Audit:
    dE: float          # energy-error contrast, meV
    sd_dE: float       # bootstrap standard error of dE, meV
    sigma_nu: float    # spread of beta*dV over the path frames
    ln_k: float        # first-order ln(k_model / k_ref) = -beta*dE
    sd_ln_k: float
    T: float
    n_path: int
    n_hops: int
    n_basin: int

    @property
    def sign_resolved(self) -> bool:
        """True when the first-order term alone fixes the sign of the rate error: beta|dE| > sigma_nu^2 / 2."""
        return abs(self.ln_k) > self.sigma_nu ** 2 / 2

    def __str__(self) -> str:
        out = [
            f"dE       = {self.dE:+7.1f} ± {self.sd_dE:.1f} meV   "
            f"(T = {self.T:g} K; {self.n_path} path frames in {self.n_hops} hops, {self.n_basin} basin frames)",
            f"sigma_nu = {self.sigma_nu:7.2f}",
            f"ln(k_model/k_ref) ≈ {self.ln_k:+.2f} ± {self.sd_ln_k:.2f}   (rate ratio ≈ {np.exp(self.ln_k):.2f})",
        ]
        if not self.sign_resolved:
            out.append("note: beta|dE| < sigma_nu^2/2, so the first-order term alone does not fix the sign; "
                       "in large cells, far-field energy noise adds to sigma_nu but cancels from dE")
        return "\n".join(out)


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

    if hops is None:                                   # unit = frame, unit weight = |dq|
        xu, Wu = x, w
        nu = w / w.sum()
        n_hops = x.size
    else:                                              # unit = hop, |dq|-weighted mean within the hop, unit weight 1
        _, inv = np.unique(np.asarray(hops).ravel(), return_inverse=True)
        if inv.shape != x.shape:
            raise ValueError("hops must have one entry per path frame")
        n_hops = inv.max() + 1
        wsum = np.bincount(inv, w, n_hops)
        xu = np.bincount(inv, w * x, n_hops) / wsum
        Wu = np.ones(n_hops)
        nu = w / wsum[inv] / n_hops

    path_mean = np.sum(Wu * xu) / Wu.sum()
    dE = path_mean - xb.mean()
    sigma_nu = beta * np.sqrt(np.sum(nu * (x - np.sum(nu * x)) ** 2))

    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for i in range(n_boot):
        a = rng.integers(0, xu.size, xu.size)
        b = rng.integers(0, xb.size, xb.size)
        bs[i] = np.sum(Wu[a] * xu[a]) / Wu[a].sum() - xb[b].mean()
    sd = bs.std()

    return Audit(dE=1e3 * dE, sd_dE=1e3 * sd, sigma_nu=float(sigma_nu), ln_k=float(-beta * dE),
                 sd_ln_k=float(beta * sd), T=float(T), n_path=x.size, n_hops=int(n_hops), n_basin=xb.size)
