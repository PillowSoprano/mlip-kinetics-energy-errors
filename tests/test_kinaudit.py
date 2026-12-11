"""kinaudit reproduces Supplementary Table S11 (data/li3ocl_foundation_contrast.csv) and handles weights and hops."""
import csv
import os

import numpy as np
import pytest

from kinaudit import KB_EV, audit, load_example

HERE = os.path.dirname(__file__)
TABLE = os.path.join(HERE, "..", "data", "li3ocl_foundation_contrast.csv")


def test_reproduces_table_s11():
    E = load_example()
    P, B = E["kind"] == "path", E["kind"] == "eq"
    beta = 1 / (KB_EV * 1000)
    rows = list(csv.DictReader(open(TABLE)))
    assert len(rows) == 11
    for r in rows:
        dV = E[r["model"]] - E["E_dft"]
        a = audit(dV[P], dV[B], T=1000)
        assert a.dE == pytest.approx(float(r["M_meV"]), abs=0.05)
        assert a.sd_dE == pytest.approx(float(r["sd_M_meV"]), rel=0.1)
        assert a.sigma_nu == pytest.approx(beta * 1e-3 * float(r["sd_path_meV"]), rel=1e-3)
        assert a.ln_k == pytest.approx(float(r["first_order"]), abs=1e-3)


def test_offset_cancels_and_sign():
    rng = np.random.default_rng(1)
    xp, xb = rng.normal(0.05, 0.01, 200), rng.normal(0.0, 0.01, 200)
    a, b = audit(xp, xb, T=500), audit(xp + 3.0, xb + 3.0, T=500)
    assert a.dE == pytest.approx(b.dE) and a.dE == pytest.approx(50, abs=3)
    assert a.ln_k < 0 and a.slow and a.upper == pytest.approx(a.ln_k + a.second)


def test_common_noise_cancels_from_second_order_term():
    rng = np.random.default_rng(2)
    loc_p, loc_b = rng.normal(0.02, 0.005, 400), rng.normal(0.0, 0.005, 400)
    far_p, far_b = rng.normal(0.0, 0.2, 400), rng.normal(0.0, 0.2, 400)     # far-field noise, same on both
    a = audit(loc_p + far_p, loc_b + far_b, T=1000)
    assert a.sigma_nu > 2 and a.sigma_basins > 2                             # spreads are set by the far field
    assert abs(a.second) <= 2 * a.sd_second                                  # the second-order term is not


def test_hops_give_each_event_unit_weight():
    x = np.array([0.0, 0.0, 0.0, 0.1])          # hop 0 has three frames, hop 1 one frame
    a = audit(x, [0.0], T=300, hops=[0, 0, 0, 1])
    assert a.dE == pytest.approx(50.0)          # mean of the two hop means, not of the four frames
    assert a.n_hops == 2


def test_weights_within_a_hop():
    a = audit([0.0, 0.1], [0.0], T=300, weights=[1, 3], hops=[0, 0])
    assert a.dE == pytest.approx(75.0)


def test_equal_spread_gives_no_fast_verdict():
    # paths and basins equally noisy: the second-order term vanishes, but a negative dE must not read as "fast"
    rng = np.random.default_rng(3)
    a = audit(rng.normal(-0.05, 0.05, 400), rng.normal(0.0, 0.05, 400), T=1000)
    assert a.ln_k > 0 and abs(a.second) <= 2 * a.sd_second and not a.slow
