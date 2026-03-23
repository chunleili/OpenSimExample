"""Allow running the package as: python -m vbd_muscle"""
from .demo import run_demo

# Run 1: default params with fV
osim = run_demo(label="default")

# Run 2: low SNH stiffness (reuse OpenSim -- same t_end and excitation)
run_demo(label="low_snh", mu=500.0, lmbd=50_000.0, osim_data=osim)

# Run 3: quasi-static (re-run OpenSim -- different t_end and excitation_ramp)
run_demo(label="quasistatic", t_end=2.0, excitation_ramp=1.0)
