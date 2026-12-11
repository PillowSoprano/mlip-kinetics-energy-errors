"""kinaudit: the energy-error contrast of a machine-learned potential and an upper bound on its rate error, from single-point energies.

    from kinaudit import audit
    print(audit(dV_path, dV_basin, T=1000))

Yu, "Energy errors on transition paths predict kinetic errors of machine-learned potentials" (2026).
"""
from .core import Audit, audit, KB_EV
from .example import load_example

__version__ = "1.2.0"
__all__ = ["audit", "Audit", "load_example", "KB_EV"]
