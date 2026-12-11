import csv
from importlib import resources

import numpy as np


def load_example():
    """Li3OCl with one vacancy, 1000 K: 211 PBE single points (131 hop-path frames, one per teacher hop drawn with
    weight |dq|, and 80 basin frames) and the energies of the teacher and ten universal potentials, eV per cell.

    Returns a dict of arrays: 'frame', 'kind' ('path' or 'eq'), 'E_dft', 'E_teacher' and one column per potential.
    Data: CC BY 4.0, Yu (2026); see the repository's LICENSE-data.
    """
    with resources.files("kinaudit").joinpath("data/li3ocl_211_pbe.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for k in rows[0]:
        col = [r[k] for r in rows]
        out[k] = np.array(col) if k in ("frame", "kind") else np.array(col, float)
    return out
