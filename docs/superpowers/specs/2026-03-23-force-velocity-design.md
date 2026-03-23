# Add Force-Velocity to VBD Muscle Kernel

## Goal

Add the DeGroote-Fregly 2016 force-velocity (fV) relationship to the VBD muscle solver, using finite-difference fiber velocity from the previous time step. Increase solver iterations. Run comparison experiments against OpenSim.

## Changes

### vbd_muscle.py

**New Warp function `force_velocity_wp(v_norm)`:**
- `fV(v) = d1 * log(d2*v + d3 + sqrt((d2*v+d3)^2 + 1)) + d4`
- Uses existing constants `d1_fv..d4_fv`
- Clamp input to avoid numerical issues

**New storage — `tet_fiber_length_prev`:**
- `wp.array(dtype=float)` on model, length = number of tets
- Initialized to 1.0 in `ModelBuilder.finalize()`

**New kernel `snapshot_fiber_lengths`:**
- Per-tet kernel: compute fiber stretch `l_tilde = |F * d0|` from current positions
- Write to `tet_fiber_length_prev`
- Called once at the start of each `SolverVBD.step()`, before the forward step

**Modified `evaluate_snh_fiber_force_and_hessian`:**
- New parameters: `fiber_length_prev: wp.array(dtype=float)`, `v_max: float`
- Read `l_prev = fiber_length_prev[tet_id]`
- Compute `v_norm = (l_tilde - l_prev) / (dt * v_max)`
- Compute `fV = force_velocity_wp(v_norm)`
- Force becomes: `f_total = sigma0 * (activation * fL * fV + fPE)`
- Hessian: treat fV as constant (quasi-Newton)

**Modified `solve_elasticity` kernel:**
- Pass through `fiber_length_prev` and `v_max` to the force/hessian function

**Modified `SolverVBD.step()`:**
- Accept `v_max` parameter (default 10.0)
- Launch `snapshot_fiber_lengths` at step start
- Pass new arrays through to `solve_elasticity`

### demo.py

**Solver changes:**
- `n_iterations`: 20 → 50
- `v_max = 10.0` passed to solver

**Fiber data extraction (`compute_vbd_fiber_data`):**
- Add fV computation using NumPy `force_velocity()` and finite-difference velocity
- Return `f_velocity` in output dict

**Plotting and CSV:**
- Add fV to force-vs-time subplot
- Add fV column to CSV output

**Comparison experiments (3 runs in `run_demo`):**
1. Default parameters (baseline with fV)
2. Low SNH stiffness: `mu=500, lmbd=50000` (1/10 of default)
3. Quasi-static: `t_end=2.0`, excitation ramp over 1s

Each run produces its own plot and CSV. OpenSim runs once (it doesn't depend on SNH params).

## Constants

- `v_max = 10.0` optimal fiber lengths/second (matches OpenSim `max_contraction_velocity`)
- DGF fV constants already in code: `d1_fv=-0.3211, d2_fv=-8.149, d3_fv=-0.374, d4_fv=0.8825`

## Hessian Treatment

fV is treated as a constant in the Hessian (quasi-Newton). Full second-order derivative of fV w.r.t. position would require chain rule through `v_norm → l_tilde → F → pos` and couple to the time-stepping scheme. The quasi-Newton approach is standard for this type of rate-dependent constitutive model in VBD.

## Risk

- fV depends on `l_prev` from the previous step, introducing a one-step lag. At `dt=0.001` and `v_max=10`, this is acceptable.
- Increased iterations (50) will ~2.5x the simulation time. Acceptable for validation.
