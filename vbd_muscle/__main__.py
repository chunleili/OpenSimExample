"""Allow running the package as: python -m vbd_muscle"""
from .demo import run_demo, run_opensim, plot_results

# Run 1: default params with fV
r1 = run_demo(label="default")
osim = run_opensim(r1)
plot_results(r1['vbd_t'], r1['vbd_y'], r1['vbd_fiber_data'], osim, label="default")

# Run 2: low SNH stiffness (reuse OpenSim -- same t_end and excitation)
r2 = run_demo(label="low_snh", mu=500.0, lmbd=50_000.0)
plot_results(r2['vbd_t'], r2['vbd_y'], r2['vbd_fiber_data'], osim, label="low_snh")

# Run 3: quasi-static (re-run OpenSim -- different t_end and excitation_ramp)
r3 = run_demo(label="quasistatic", t_end=2.0, excitation_ramp=1.0)
osim3 = run_opensim(r3)
plot_results(r3['vbd_t'], r3['vbd_y'], r3['vbd_fiber_data'], osim3, label="quasistatic")
