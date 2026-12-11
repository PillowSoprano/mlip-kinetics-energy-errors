"""Command line: kinaudit frames.csv --T 1000 [--ref E_dft] [--model NAME ...]

frames.csv has one row per frame: a column 'kind' ('path' or anything else for basin frames), a column with the
reference energy and one column per potential (eV). Optional columns 'weight' (|dq|) and 'hop' (event label).
`kinaudit --example` runs the Li3OCl data shipped with the package.
"""
import argparse
import csv

import numpy as np

from .core import audit
from .example import load_example

SKIP = {"frame", "kind", "weight", "hop"}


def _read(fn):
    with open(fn, newline="") as fh:
        rows = list(csv.DictReader(fh))
    cols = {}
    for k in rows[0]:
        col = [r[k] for r in rows]
        try:
            cols[k] = np.array(col, float)
        except ValueError:
            cols[k] = np.array(col)
    return cols


def main(argv=None):
    p = argparse.ArgumentParser(prog="kinaudit", description="Energy-error contrast dE and the upper end of the rate interval.")
    p.add_argument("csv", nargs="?", help="frames table (see module docstring)")
    p.add_argument("--T", type=float, help="temperature, K")
    p.add_argument("--ref", default="E_dft", help="column with the reference energies (default E_dft)")
    p.add_argument("--model", nargs="*", help="columns to audit (default: every other numeric column)")
    p.add_argument("--example", action="store_true", help="run on the Li3OCl data shipped with the package (1000 K)")
    a = p.parse_args(argv)

    if a.example:
        cols, T = load_example(), 1000.0
    elif a.csv and a.T:
        cols, T = _read(a.csv), a.T
    else:
        p.error("give a CSV and --T, or --example")

    kind = cols["kind"]
    P = kind == "path"
    w = cols["weight"][P] if "weight" in cols else None
    hops = cols["hop"][P] if "hop" in cols else None
    ref = cols[a.ref]
    models = a.model or [k for k, v in cols.items() if k not in SKIP | {a.ref} and v.dtype.kind == "f"]

    res = [(m, audit((cols[m] - ref)[P], (cols[m] - ref)[~P], T, weights=w, hops=hops)) for m in models]
    print(f"{'potential':22s} {'dE (meV)':>16s} {'ln(k/k_ref)':>16s} {'upper end':>15s} {'sigma_nu':>9s}"
          f"   vs {a.ref}, T = {T:g} K")
    for m, r in sorted(res, key=lambda t: t[1].dE):
        flag = "  slow" if r.slow else ""
        print(f"{m:22s} {r.dE:+8.1f} ± {r.sd_dE:5.1f} {r.ln_k:+8.2f} ± {r.sd_ln_k:.2f} "
              f"{r.upper:+6.2f} ± {r.sd_upper:4.2f} {r.sigma_nu:9.2f}{flag}")
    print("ln(k/k_ref): first-order estimate -beta*dE. Upper end: -beta*dE + [Var_nu - Var_basins](beta dV)/2, an upper")
    print("bound on ln(k/k_ref) to second order, free of far-field noise. 'slow': upper end below zero by > 2 s.e.")

if __name__ == "__main__":
    main()
