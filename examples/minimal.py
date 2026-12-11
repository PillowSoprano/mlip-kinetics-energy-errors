# pip install git+https://github.com/PillowSoprano/mlip-kinetics-energy-errors@v1.2.0
from kinaudit import audit, load_example

E = load_example()                     # Li3OCl, 1000 K: 211 PBE single points, energies of ten universal potentials (eV)
path, basin = E["kind"] == "path", E["kind"] == "eq"

for model in ["MACE-MP-0b3-medium", "MACE-OMAT-0-medium", "CHGNet-MPtrj"]:
    dV = E[model] - E["E_dft"]         # energy error of every frame: model minus reference
    print(model, audit(dV[path], dV[basin], T=1000), sep="\n", end="\n\n")
